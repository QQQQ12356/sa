"""Prepare, retrieve, generate and score reproducible fixed-corpus benchmarks."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from functools import lru_cache
from contextlib import ExitStack, closing
from datetime import date, datetime, timezone
import gc
import heapq
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from search_comp.data.qa_registry import ALIAS_JUDGE_DATASETS
from search_comp.evaluation.benchmark_resume import publish_continuation, resume_prefix
from search_comp.evaluation.checkpoints import load_evaluation_model, resolve_checkpoint
from search_comp.offline.assets import (BCP_HIGHLIGHT_JARS, BCP_LUCENE_DIR, DEV_URL, WIKI_URL, benchmark_request, digest, download_assets,
                                        dump, enforce_offline, http_endpoint, verify_official)
from search_comp.offline.browsecomp_plus import extract_exact_answer, system_prompt
from search_comp.offline.data import prepare, records
from search_comp.offline.index import (
    CORPUS_VERSION, LocalIndex, LuceneIndex, ParquetCorpus, build_index, lucene_metadata,
    parquet_corpus_metadata,
)
from search_comp.offline import dpr
from search_comp.offline.qwen_embedding import BACKEND as DENSE_BACKEND, DenseIndex, read_vector_manifest
from search_comp.offline.scoring import LocalJudge, load_predictions, score_browsecomp, score_hotpot
from search_comp.offline.tools import BCP_INSTRUCTION, HOTPOT_INSTRUCTION, LocalTools, OriginalLocalTools, OfficialLocalTools
from search_comp.utils.devices import worker_devices
from search_comp.utils.progress import CompletionProgress, generation_label

ROOT = Path(__file__).resolve().parents[2]


def prepared_questions(root, benchmark, limit=-1):
    from search_comp.data.qa_registry import FORMAT
    identity = Path(root) / 'prepared/manifest.json'
    if identity.is_file() and json.loads(identity.read_text(encoding='utf-8')).get('format') == FORMAT:
        from search_comp.offline.qa import prepared_environment
        rows, manifest = prepared_environment(root, benchmark)
        return rows[:limit] if limit > 0 else rows, manifest
    if benchmark == 'musique':
        from search_comp.offline.musique import prepared_environment
        rows, manifest = prepared_environment(root)
        rows = [r for r in rows if r.get('split') == 'dev' and r.get('answerable') and r.get('answer')]
        return rows[:limit] if limit > 0 else rows, manifest
    verify_official(root, benchmark)
    folder = root / "prepared"
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["benchmark"] != benchmark or digest(folder / "questions.jsonl") != manifest["questions_sha256"]:
        raise ValueError("prepared question checksum/benchmark changed")
    rows = list(records(folder / "questions.jsonl"))
    if len(rows) != manifest["questions"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("prepared question count/IDs invalid")
    return rows[:limit] if limit > 0 else rows, manifest


def prepare_phase(args):
    data = args.data or args.root / ("raw/queries" if args.benchmark == "browsecomp-plus" else "raw/hotpot_dev_fullwiki_v1.json")
    corpus = args.corpus or args.root / ("raw/corpus" if args.benchmark == "browsecomp-plus" else "raw/wiki-abstracts.tar.bz2")
    encrypted = args.benchmark == "browsecomp-plus" and not args.decrypted
    if (args.root / "prepared").exists() and args.action == "all":
        _, manifest = prepared_questions(args.root, args.benchmark)
        if manifest["encrypted"] != encrypted or manifest["corpus_limit"] != args.corpus_limit:
            raise ValueError("preparation options changed; use a new ROOT")
        for name, value in (("data", args.data), ("corpus", args.corpus)):
            if value and str(value) != manifest.get("source_" + name + "_path"):
                raise ValueError(f"{name} source changed; use a new ROOT")
        return manifest
    result = prepare(args.benchmark, args.root, data, corpus, encrypted, args.corpus_limit)
    return result


def verify_sqlite(args, manifest):
    index_path = args.root / "index.sqlite"
    try:
        index = LocalIndex(index_path, args.verify_index)
    except FileNotFoundError as error:
        if args.benchmark != "browsecomp-plus":
            raise
        if index_path.is_file():
            raise FileNotFoundError(
                f"{error}. Restore the matching manifest, or stop any index job and move "
                f"{index_path} aside before rebuilding with 31."
            ) from error
        raise FileNotFoundError(
            f"{error}. Set SA_VERSION={args.root.name} and SA_PHASE=index in "
            "scripts/data/sh/31_prepare_browsecomp_plus.sh, then run it on Linux. "
            "The download stage prepares Lucene/highlighter assets; the index stage publishes the SQLite document store."
        ) from error
    with index:
        if index.manifest["benchmark"] != args.benchmark or index.manifest["corpus_sha256"] != manifest["corpus_sha256"]:
            raise ValueError("index and dataset have different corpus/benchmark provenance")
        if index.manifest.get('reading_context') != manifest.get('reading_context'):
            raise ValueError('index and dataset have different reading context provenance')
        return index.manifest


def verify_index(args, manifest):
    print(f"[offline {args.benchmark}] checking local index; verify_checksum={args.verify_index}", flush=True)
    if (getattr(args, 'prompt_profile', None) == 'official' and args.benchmark == 'browsecomp-plus'
            and not manifest.get('canonical_corpus')):
        raise ValueError('official task profile requires the complete official corpus')
    if getattr(args, "retriever", "bm25") == dpr.BACKEND:
        dpr.resolve_paths(args)
        dense = dpr.read_manifest(args.vector_index_dir, manifest, args.embedding_model_path, args.verify_index)
        metadata = dict(version=dpr.VERSION, retriever=dpr.BACKEND, vector_index=dense,
                        document_dir=str(args.vector_index_dir), ranking="faiss-ivf-pq-ip")
    elif getattr(args, "retriever", "bm25") == DENSE_BACKEND:
        dense = read_vector_manifest(args.vector_index_dir, manifest, args.embedding_model_path, args.verify_index)
        if dense.get("storage") == "parquet-and-pickle":
            metadata = parquet_corpus_metadata(args.root, manifest, args.verify_index)
        else:
            metadata = verify_sqlite(args, manifest)
        metadata = dict(metadata, retriever=DENSE_BACKEND, vector_index=dense, ranking="faiss-index-flat-ip")
    else:
        metadata = verify_sqlite(args, manifest)
        assets = manifest.get("assets", {})
        if args.benchmark == 'browsecomp-plus' and manifest["canonical_corpus"] and assets.get("bm25_files"):
            lucene = lucene_metadata(args.root, assets, args.verify_index)
            metadata = dict(metadata, retriever="bm25", ranking=lucene)
        elif metadata["version"] == CORPUS_VERSION:
            raise ValueError("missing official Lucene BM25 provenance; restore the downloaded snapshot")
        elif metadata["title_weight"] != args.title_weight:
            raise ValueError("TITLE_WEIGHT differs from the built index; rebuild in a new ROOT")
    if getattr(args, 'prompt_profile', None) == 'official':
        from search_comp.data.browsecomp_plus_official import VERSION, SOURCE_URL, task_prompt
        import hashlib

        corpus = (parquet_corpus_metadata(args.root, manifest, args.verify_index)
                  if args.benchmark == 'browsecomp-plus' else {})
        directory = args.snippet_tokenizer_path
        identity = directory / 'download_manifest.json'
        if identity.is_file() and json.loads(identity.read_text(encoding='utf-8')).get('repo_id') != 'Qwen/Qwen3-0.6B':
            raise ValueError('official snippets require the Qwen/Qwen3-0.6B tokenizer')
        metadata = dict(metadata, **corpus, official_task=dict(version=VERSION, source=SOURCE_URL,
            task_sha256=hashlib.sha256(task_prompt('{question}', args.allow_visit).encode()).hexdigest(),
            snippet_tokenizer={name: digest(directory / name) for name in (
                'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json')
                if (directory / name).is_file()}))
    if getattr(args, "prompt_profile", "legacy") == "qwen-native":
        assets = json.loads((args.root / "assets.json").read_text(encoding="utf-8"))
        expected = assets.get("lucene_highlighter_sha256", {})
        for name in BCP_HIGHLIGHT_JARS:
            jar = args.root / "raw/lucene" / name
            if name not in expected or not jar.is_file():
                raise FileNotFoundError("native browser needs Lucene highlighter JARs; rerun 31 download")
            if args.verify_index and digest(jar) != expected[name]:
                raise ValueError(f"Lucene highlighter JAR checksum changed: {jar}")
        metadata = dict(metadata, browser_highlighter_sha256=expected)
    return metadata


def open_documents(stack, root, metadata, *, threaded):
    if metadata.get("version") == dpr.VERSION:
        return stack.enter_context(closing(dpr.Documents(Path(metadata["document_dir"]))))
    if metadata.get("version") == "parquet-corpus-v1":
        return ParquetCorpus(root, metadata, preserve_raw=bool(metadata.get('official_task')))
    return stack.enter_context(LocalIndex(root / "index.sqlite", threaded=threaded))



def open_retrieval(stack, args, documents, metadata):
    """Use the same ranker selection for local models and vLLM clients."""
    if getattr(args, "retriever", "bm25") == dpr.BACKEND:
        return dpr.DPRIndex(documents, args.vector_index_dir, args.embedding_model_path, args.embedding_device)
    if getattr(args, "retriever", "bm25") == DENSE_BACKEND:
        return DenseIndex(documents, args.vector_index_dir, args.embedding_model_path,
                          args.embedding_device, metadata["vector_index"])
    if isinstance(metadata.get("ranking"), dict):
        return stack.enter_context(closing(LuceneIndex(documents, args.root / BCP_LUCENE_DIR)))
    return documents


def agent_prompt(args):
    from search_comp.data.agent_prompt import build_system_prompt, resolve_system_prompt

    profile = getattr(args, "prompt_profile", "legacy")
    if profile == 'official':
        from search_comp.data.browsecomp_plus_official import VERSION, system_prompt as official_system
        return official_system(args.allow_visit), VERSION
    if profile == 'original':
        from search_comp.data.agent_prompt import resolve_original_system_prompt

        return resolve_original_system_prompt(args.prompt_data, args.run_dir)
    if profile == "qwen-native":
        from search_comp.evaluation.qwen_native_browser import system_prompt as native_prompt

        return native_prompt(args.prompt_date), "browsecomp-plus/qwen-native-v1"
    if args.benchmark == "browsecomp-plus" and profile != "legacy":
        return system_prompt(profile, args.prompt_data, args.run_dir, args.allow_visit)
    if args.benchmark == "hotpotqa" and profile == "benchmark":
        original_system, _ = resolve_system_prompt()
        source = "hotpotqa/benchmark-v1"
    else:
        original_system, source = resolve_system_prompt(getattr(args, "prompt_data", None), args.run_dir)
    instruction = HOTPOT_INSTRUCTION if args.benchmark == "hotpotqa" else BCP_INSTRUCTION
    return build_system_prompt(system=original_system, local=True, allow_visit=args.allow_visit,
                               answer_instruction=instruction), source


def evaluation_messages(args, system, question):
    if getattr(args, 'prompt_profile', None) == 'official':
        from search_comp.data.browsecomp_plus_official import task_prompt
        question = task_prompt(question, args.allow_visit)
    return [dict(role='system', content=system), dict(role='user', content=question)]


@lru_cache(maxsize=4)
def load_snippet_tokenizer(directory):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(directory, local_files_only=True)


def make_local_tools(args, retrieval, tokenizer, *, search_lock=None):
    options = (retrieval, tokenizer, args.topk, args.snippet_tokens, args.read_tokens, args.allow_visit, args.tool_count)
    if args.prompt_profile == 'official':
        snippet_tokenizer = load_snippet_tokenizer(args.snippet_tokenizer_path)
        return OfficialLocalTools(*options, snippet_tokenizer=snippet_tokenizer, search_lock=search_lock)
    if args.prompt_profile == 'original':
        return OriginalLocalTools(*options, search_lock=search_lock)
    return LocalTools(*options)


def run_phase(args, output, rows, manifest, index_metadata=None, prompt=None):
    if getattr(args, "vllm_urls", None):
        return run_vllm_phase(args, output, rows, manifest, index_metadata, prompt)
    if args.num_workers > 1:
        return run_parallel(args, output, rows, manifest)
    progress = CompletionProgress((), len(rows), generation_label(args.benchmark))
    with progress.heartbeat():
        return _run_single_phase(args, output, rows, manifest, index_metadata, prompt, progress)


def _run_single_phase(args, output, rows, manifest, index_metadata, prompt, progress):
    progress.set_activity("stage=preparing_model")
    model_path, kind = resolve_checkpoint(args.run_dir, args.model, args.kind)
    from search_comp.evaluation.tool_agent import decoding_options
    generation_options = decoding_options(args)
    system, prompt_source = prompt if prompt is not None else agent_prompt(args)
    native = getattr(args, "prompt_profile", "legacy") == "qwen-native"
    structured_answer = (getattr(args, "prompt_profile", "legacy") == "official" or
                         args.benchmark == "browsecomp-plus" and getattr(args, "prompt_profile", "legacy") != "legacy")
    if index_metadata is None:
        progress.set_activity("stage=checking_index")
        index_metadata = verify_index(args, manifest)
    from search_comp.evaluation.tool_agent import ModelGenerator, run_agent

    print(f"[offline] loading {kind} checkpoint={model_path}; questions={len(rows)}", flush=True)
    origin = getattr(args, 'model_origin', 'checkpoint')
    if origin == 'base-qwen35':
        generation_options['reuse_plain_cache'] = False
    if native:
        from search_comp.evaluation.qwen_native_browser import run_agent as run_native_agent
        from search_comp.offline.native_browser import NativeBrowser, load_highlighter

        highlight = load_highlighter(args.root)
    progress.set_activity("stage=loading_model")
    model, tokenizer = load_evaluation_model(model_path, kind, origin, args.run_dir)
    if native:
        from search_comp.data.qwen_native import verify_evaluation_tokenizer
        verify_evaluation_tokenizer(tokenizer, args.run_dir, index_metadata)
    generate = ModelGenerator(model, tokenizer, kind == "beacon", **generation_options)
    generate.metadata.update(checkpoint=model_path, model_origin=origin)
    if origin == 'base-qwen35':
        generate.metadata['base_model_path'] = model_path
    if native:
        generate.metadata['tool_protocol'] = "qwen-native"
    elif args.prompt_profile in {'original', 'official'}:
        generate.metadata['tool_protocol'] = 'official-task' if args.prompt_profile == 'official' else 'research-original'
    statuses = Counter()
    start = time.monotonic()
    progress.set_activity("stage=opening_retrieval")
    with ExitStack() as stack:
        index = open_documents(stack, args.root, index_metadata, threaded=native)
        retrieval = open_retrieval(stack, args, index, index_metadata)
        target = stack.enter_context((output / "predictions.jsonl").open("x", encoding="utf-8"))
        if native:
            tools = stack.enter_context(closing(NativeBrowser(retrieval, index, highlight, args.topk, args.tool_count)))
        else:
            tools = make_local_tools(args, retrieval, tokenizer)
        for position, row in enumerate(rows):
            def activity(message):
                progress.set_activity(f"question={position + 1}/{len(rows)} {message}")

            activity("stage=running_question")
            tools.reset()
            tick = time.monotonic()
            # Only question text, no reference, qrels, supporting facts or source context.
            messages = evaluation_messages(args, system, row['query'])
            if native:
                result = run_native_agent(messages, tokenizer, generate, tools, max_turns=args.max_turns,
                                          max_context=args.max_context, max_new_tokens=args.max_new_tokens,
                                          observation_window=args.observation_window)
            else:
                result = run_agent(messages, tokenizer, generate, tools, args.max_turns,
                                   args.max_context, args.max_new_tokens, args.max_tool_tokens,
                                   max_call_retries=args.tool_call_retries,
                                   observation_window=getattr(args, "observation_window", 0),
                                   record_turn_stats=args.benchmark == "browsecomp-plus", log=activity,
                                   call_protocol='research-original' if args.prompt_profile in {'original', 'official'} else 'openseeker')
            final_response = result["prediction"]
            if structured_answer:
                exact_answer = extract_exact_answer(final_response)
                result.update(prediction=exact_answer, exact_answer=exact_answer)
                if result["status"] == "completed" and not exact_answer:
                    result["status"] = "empty_answer"
            result.update(id=row["id"], sample_index=args.shard_index + position * args.shard_count,
                          prompt_source=prompt_source,
                          query=row["query"], answer=row["answer"], final_response=final_response,
                          seconds=time.monotonic() - tick, retrieved_docids=sorted(tools.retrieved),
                          visited_docids=sorted(tools.visited), retrieval_trace=tools.trace,
                          tool_call_counts=dict(tools.counts))
            target.write(json.dumps(result, ensure_ascii=False) + "\n")
            target.flush()
            statuses[result["status"]] += 1
            progress.record(result)
    dump(output / "generation.metrics.json", dict(statuses=dict(statuses), count=len(rows),
                                                  seconds=time.monotonic() - start))
    del generate, model, tokenizer
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output / "predictions.jsonl"


def run_vllm_phase(args, output, rows, manifest, index_metadata=None, prompt=None):
    """Reuse the fixed-corpus browser and scoring format with concurrent HTTP inference."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    import httpx
    from transformers import AutoTokenizer

    from search_comp.evaluation.qwen_native_browser import run_agent as run_native_agent
    from search_comp.evaluation.tool_agent import decoding_options, run_agent
    from search_comp.evaluation.vllm_client import VllmClient, endpoint_urls
    from search_comp.experiments.vllm_serve import serving_model
    from search_comp.offline.native_browser import NativeBrowser, load_highlighter

    urls = endpoint_urls(args.vllm_urls)
    native = args.benchmark == "browsecomp-plus" and args.prompt_profile == 'qwen-native'
    original = args.prompt_profile in {'original', 'official'}
    options = decoding_options(args)
    model = serving_model(args.run_dir, args.model, args.kind, args.model_origin)
    system, prompt_source = prompt or agent_prompt(args)
    metadata = index_metadata if index_metadata is not None else verify_index(args, manifest)
    progress = CompletionProgress((), len(rows), generation_label(args.benchmark))
    statuses = Counter()
    start = time.monotonic()
    search_lock = Lock()
    width = len(urls) * args.vllm_concurrency
    with ExitStack() as stack:
        limits = httpx.Limits(max_connections=width, max_keepalive_connections=width)
        http = stack.enter_context(httpx.Client(timeout=args.vllm_timeout, trust_env=False, limits=limits))
        protocol = ('qwen-native' if native else 'official-task' if args.prompt_profile == 'official'
                    else 'research-original' if original else 'openseeker')
        clients = [VllmClient(http, url, model, args.model_origin, options, args.max_context,
                              tool_protocol=protocol) for url in urls]
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        if native:
            from search_comp.data.qwen_native import verify_evaluation_tokenizer
            verify_evaluation_tokenizer(tokenizer, args.run_dir, metadata)
        if native or original:
            documents = open_documents(stack, args.root, metadata, threaded=True)
            retrieval = open_retrieval(stack, args, documents, metadata)
            if native:
                highlight = load_highlighter(args.root)

        def predict(position, row):
            tick = time.monotonic()
            generate = clients[(position + getattr(args, "question_offset", 0)) % len(clients)]
            messages = evaluation_messages(args, system, row['query'])
            if native:
                with closing(NativeBrowser(retrieval, documents, highlight, args.topk, args.tool_count,
                                           search_lock=search_lock)) as tools:
                    result = run_native_agent(messages, tokenizer, generate, tools, max_turns=args.max_turns,
                                              max_context=args.max_context, max_new_tokens=args.max_new_tokens,
                                              observation_window=args.observation_window)
            elif original:
                tools = make_local_tools(args, retrieval, tokenizer, search_lock=search_lock)
                result = run_agent(messages, tokenizer, generate, tools, args.max_turns, args.max_context,
                                   args.max_new_tokens, args.max_tool_tokens, max_call_retries=args.tool_call_retries,
                                   observation_window=args.observation_window,
                                   record_turn_stats=True, call_protocol='research-original')
            else:
                # Each question owns its tools and read-only connection.
                with LocalIndex(args.root / "index.sqlite") as index:
                    tools = LocalTools(index, tokenizer, args.topk, args.snippet_tokens, args.read_tokens,
                                       args.allow_visit, args.tool_count)
                    result = run_agent(messages, tokenizer, generate, tools, args.max_turns, args.max_context,
                                       args.max_new_tokens, args.max_tool_tokens,
                                       max_call_retries=args.tool_call_retries, record_turn_stats=True)
            final_response = result["prediction"]
            if native or original:
                exact = extract_exact_answer(final_response)
                result.update(prediction=exact, exact_answer=exact)
                if result["status"] == "completed" and not exact:
                    result["status"] = "empty_answer"
            result.update(id=row["id"], sample_index=position, prompt_source=prompt_source,
                          query=row["query"], answer=row["answer"], final_response=final_response,
                          seconds=time.monotonic() - tick, retrieved_docids=sorted(tools.retrieved),
                          visited_docids=sorted(tools.visited), retrieval_trace=tools.trace,
                          tool_call_counts=dict(tools.counts))
            return result

        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=args.vllm_concurrency)) for _ in urls]
        target = stack.enter_context((output / "predictions.jsonl").open("x", encoding="utf-8"))
        # Bound the queued questions and publish rows in benchmark order.
        offset = getattr(args, "question_offset", 0)
        work = iter(enumerate(rows))

        def submit(position, row):
            return pools[(position + offset) % len(pools)].submit(predict, position, row)

        futures = deque(submit(*item) for _, item in zip(range(width), work))
        while futures:
            result = futures.popleft().result()
            item = next(work, None)
            if item is not None:
                futures.append(submit(*item))
            target.write(json.dumps(result, ensure_ascii=False) + "\n")
            target.flush()
            statuses[result["status"]] += 1
            progress.record(result)
    dump(output / "generation.metrics.json", dict(statuses=dict(statuses), count=len(rows),
                                                  seconds=time.monotonic() - start))
    return output / "predictions.jsonl"


def worker_command(args, output, rank, count):
    """Children only generate: preparation, merging and scoring belong to the parent."""
    # Each subprocess is restricted to one GPU and therefore only has cuda:0.
    # Do not silently reinterpret a requested shared/dedicated embedding GPU.
    if ((count > 1 or args.num_workers > 1) and getattr(args, "retriever", "bm25") in {DENSE_BACKEND, dpr.BACKEND}
            and args.embedding_device not in {"cpu", "cuda", "cuda:0"}):
        raise ValueError(
            "Multi-worker dense retrieval exposes one GPU per worker. "
            "Set SA_GENERATION__EMBEDDING_DEVICE=cuda:0 (or cpu), "
            "and select physical GPUs with CUDA_VISIBLE_DEVICES."
        )
    model, kind = resolve_checkpoint(args.run_dir, args.model, args.kind)
    command = [sys.executable, "-m", "search_comp.workflows.offline_benchmark", "run"]
    excluded = {"action", "output_dir", "num_workers", "shard_index", "shard_count",
                "model", "kind", "judge_model", "judge_backend", "judge_url", "judge_timeout",
                "predictions", "dry_run", "resume_from",
                "resume_predictions_sha256", "resume_manifest_sha256"}
    for key, value in vars(args).items():
        if key in excluded or value is None or value is False:
            continue
        command.append("--" + key.replace("_", "-"))
        if value is not True:
            command.append(str(value))
    command.extend(["--model", str(model), "--kind", kind, "--output-dir", str(output),
                    "--num-workers", "1", "--shard-index", str(rank), "--shard-count", str(count)])
    return command


def merge_worker_predictions(paths, output, rows, manifest):
    """Validate every shard and atomically publish predictions in original question order."""
    count = len(paths)
    statuses = Counter()

    def checked_rows(path, rank):
        metadata = json.loads((path.parent / "manifest.json").read_text())
        expected = rows[rank::count]
        if (metadata.get("status") != "complete"
                or metadata.get("questions_sha256") != manifest["questions_sha256"]
                or metadata.get("selected_ids") != [row["id"] for row in expected]
                or metadata.get("predictions_sha256") != digest(path)):
            raise ValueError(f"worker provenance/checksum invalid: {path}")
        with path.open(encoding="utf-8") as source:
            for position, row in enumerate(expected):
                line = source.readline()
                if not line:
                    raise ValueError(f"worker missing predictions: {path}")
                prediction = json.loads(line)
                if (prediction.get("id") != row["id"] or prediction.get("query") != row["query"]
                        or prediction.get("sample_index") != rank + position * count):
                    raise ValueError(f"worker prediction order/ID/query invalid: {path}")
                yield prediction
            if source.read().strip():
                raise ValueError(f"worker has extra predictions: {path}")

    target = output / "predictions.jsonl"
    partial = output / "predictions.building.jsonl"
    try:
        with partial.open("x", encoding="utf-8") as stream:
            for prediction in heapq.merge(*(checked_rows(path, rank) for rank, path in enumerate(paths)),
                                          key=lambda row: row["sample_index"]):
                stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                statuses[prediction["status"]] += 1
        if target.exists():
            raise FileExistsError(target)
        partial.rename(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return target, statuses


def forward_worker_status(readers, buffers):
    """Forward worker startup lines; the parent reports completed predictions."""
    for rank, reader in enumerate(readers):
        buffers[rank] += reader.read()
        lines = buffers[rank].split("\n")
        buffers[rank] = lines.pop()
        for line in lines:
            if line.startswith("[offline"):
                print(f"[worker {rank}] {line}", flush=True)


def run_parallel(args, output, rows, manifest):
    devices = worker_devices(args.num_workers, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    # Avoid loading unused replicas when a smoke test has fewer questions than GPUs.
    devices = devices[:len(rows)]
    if not devices:
        raise ValueError("parallel evaluation requires at least one question")
    directory = output / "workers"
    directory.mkdir()
    processes = []
    folders = [directory / f"worker_{rank}" for rank in range(len(devices))]
    paths = [folder / "predictions.jsonl" for folder in folders]
    progress = CompletionProgress(paths, len(rows), generation_label(args.benchmark))
    start = time.monotonic()
    with ExitStack() as stack:
        readers, buffers = [], []
        try:
            for rank, (device, folder) in enumerate(zip(devices, folders)):
                log_path = directory / f"worker_{rank}.log"
                log = stack.enter_context(log_path.open("x", encoding="utf-8"))
                command = worker_command(args, folder, rank, len(devices))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1")
                print(f"[offline worker {rank}] GPU={device}; log={log_path}", flush=True)
                processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                  cwd=ROOT))
                readers.append(stack.enter_context(log_path.open(encoding="utf-8", errors="replace")))
                buffers.append("")
            pending = list(processes)
            last_progress_or_heartbeat = time.monotonic()
            while pending:
                forward_worker_status(readers, buffers)
                if progress.poll():
                    last_progress_or_heartbeat = time.monotonic()
                for process in pending[:]:
                    code = process.poll()
                    if code is None:
                        continue
                    if code:
                        rank = processes.index(process)
                        log_path = directory / f"worker_{rank}.log"
                        with log_path.open("rb") as failed_log:
                            failed_log.seek(max(0, log_path.stat().st_size - 16384))
                            log_tail = "\n".join(failed_log.read().decode("utf-8", errors="replace").splitlines()[-35:])
                        raise RuntimeError(
                            f"offline worker {rank} (GPU={devices[rank]}) exited with code {code}; log: {log_path}\n"
                            f"Worker log tail:\n{log_tail}"
                        )
                    pending.remove(process)
                now = time.monotonic()
                if pending and now - last_progress_or_heartbeat >= 60:
                    print(f"[offline] active workers={len(pending)}/{len(processes)}; "
                          f"elapsed={now - start:.1f}s", flush=True)
                    last_progress_or_heartbeat = now
                if pending:
                    time.sleep(0.1)
            forward_worker_status(readers, buffers)
            progress.poll()
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    predictions, statuses = merge_worker_predictions(paths, output, rows, manifest)
    dump(output / "generation.metrics.json", dict(statuses=dict(statuses), count=len(rows),
         seconds=time.monotonic() - start, num_workers=len(devices), devices=devices))
    return predictions


def continue_run(args, output, rows, manifest, run_manifest):
    from search_comp.data.agent_prompt import prompt_metadata

    previous, count = resume_prefix(args.resume_from, rows, run_manifest,
                                    args.resume_manifest_sha256, args.resume_predictions_sha256,
                                    selection=getattr(args, "question_selection", None))
    remaining = rows[count:]
    prompt = agent_prompt(args)
    prompt_hash = prompt_metadata(prompt[0])["system_prompt_sha256"]
    run_manifest["resume"] = dict(source=str(args.resume_from), reused=count, newly_generated=len(remaining),
                                  predictions_sha256=args.resume_predictions_sha256,
                                  manifest_sha256=args.resume_manifest_sha256)
    print(f"[offline] reuse {count} predictions; generate {len(remaining)} additional questions", flush=True)
    start = time.monotonic()
    predictions = output / "predictions.jsonl"
    extension = output / "extension"

    def generate(new_rows):
        extension.mkdir()
        worker_args = SimpleNamespace(**{**vars(args), "question_offset": count})
        return run_phase(worker_args, extension, new_rows, manifest, run_manifest["index"], prompt)

    statuses = publish_continuation(predictions, previous, rows, count, prompt_hash,
                                    args.resume_predictions_sha256, generate)
    dump(output / "generation.metrics.json", dict(statuses=dict(statuses), count=len(rows),
         reused=count, newly_generated=len(remaining), seconds=time.monotonic() - start))
    return predictions


def score_phase(args, output, rows, manifest, prediction_path, *, recovery=None):
    predictions = load_predictions(prediction_path, rows)
    source_manifest = prediction_path.parent / "manifest.json"
    if source_manifest.is_file():
        source = json.loads(source_manifest.read_text())
        if source.get("questions_sha256") != manifest["questions_sha256"]:
            raise ValueError("prediction provenance differs from prepared questions")
        if source.get("selected_ids") != [row["id"] for row in rows]:
            raise ValueError("prediction selection differs; set the same --limit as the original run")
    judge = None
    judge_backend = getattr(args, "judge_backend", "local")
    needs_judge = (args.benchmark == 'browsecomp-plus' and not args.retrieval_only
                   or args.benchmark == 'hotpotqa' and (getattr(args, 'llm_judge', False) or args.judge_model)
                   or args.benchmark in ALIAS_JUDGE_DATASETS and getattr(args, 'llm_judge', False))
    if needs_judge and judge_backend == "openai":
        from search_comp.evaluation.judging import ChatJudge
        client = ChatJudge(args.judge_url, args.judge_model, os.environ["OPENAI_API_KEY"],
                           max_tokens=args.judge_max_tokens, timeout=args.judge_timeout,
                           openai_api=True)

        def judge(prompt):
            with benchmark_request():
                return client([dict(role="user", content=prompt)])
    elif needs_judge:
        if not args.judge_model or not args.judge_model.is_dir():
            raise ValueError("LLM answer scoring needs --judge-model pointing to a local model directory")
        # Lazy load: failed/empty generation needs no judge invocation.
        loaded = []

        def judge(prompt):
            if not loaded:
                loaded.append(LocalJudge(args.judge_model, args.judge_max_tokens, args.judge_max_context,
                                         args.judge_temperature, args.judge_top_p, args.judge_top_k, args.seed,
                                         args.judge_enable_thinking))
            return loaded[0](prompt)
    from search_comp.data.qa_registry import FORMAT, QA_BENCHMARKS
    if manifest.get('format') == FORMAT or args.benchmark in QA_BENCHMARKS - {'hotpotqa'}:
        from search_comp.experiments.qa_trajectories import score_answers
        if args.benchmark in ALIAS_JUDGE_DATASETS and judge is not None:
            summary = score_answers(rows, predictions, output, benchmark=args.benchmark, judge=judge,
                                    attempts=args.judge_attempts, preflight=not args.skip_judge_preflight)
            summary.update(judge_backend=judge_backend, judge_model=str(args.judge_model))
        else:
            summary = score_answers(rows, predictions, output)
    elif args.benchmark == 'hotpotqa':
        summary = score_hotpot(args.root, rows, predictions, output, judge,
                               args.judge_attempts, not args.skip_judge_preflight)
    else:
        summary = score_browsecomp(args.root, rows, predictions, output, judge, args.retrieval_only,
                                   args.judge_attempts, not args.skip_judge_preflight, judge_backend)
    summary.update(benchmark=args.benchmark, prediction_count=len(predictions),
                   missing_predictions=len(rows) - len(predictions),
                   questions_sha256=manifest["questions_sha256"], corpus_sha256=manifest["corpus_sha256"],
                   subset=args.limit > 0 or len(rows) != manifest["questions"] or not manifest["canonical_corpus"],
                   corpus_scope=manifest["corpus_scope"], offline=judge_backend != "openai")
    if getattr(args, 'overlap_report', None):
        from search_comp.evaluation.group_metrics import add_training_groups
        details = json.loads((output / 'per_question.json').read_text(encoding='utf-8'))
        add_training_groups(summary, details, args.overlap_report, answer_scored=not args.retrieval_only)
    if recovery is not None:
        summary["recovery"] = recovery
    dump(output / "summary.metrics.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not summary["complete"]:
        raise RuntimeError("judge errors/unknown labels remain; inspect judge.jsonl; failed judgements remain in denominator")
    return summary


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "prepare", "index", "run", "score", "all"])
    parser.add_argument("--benchmark", choices=["browsecomp-plus", "hotpotqa", "musique", "nq", "triviaqa", "2wikimultihopqa"], required=True)
    parser.add_argument("--root", type=Path, help="benchmark assets, prepared corpus and persistent index")
    parser.add_argument("--data", type=Path, help="local official question JSON/JSONL/Parquet or directory")
    parser.add_argument("--corpus", type=Path, help="local independent corpus; never dev candidate paragraphs")
    parser.add_argument("--decrypted", action="store_true", help="BrowseComp-Plus questions are already decrypted")
    parser.add_argument("--corpus-limit", type=int, help="SMOKE ONLY: index the first N documents")
    parser.add_argument("--official-only", action="store_true", help="download only evaluator/license/qrels assets")
    parser.add_argument("--corpus-revision", help="Hugging Face corpus revision for explicit download")
    parser.add_argument("--query-revision", help="BrowseComp-Plus question revision for explicit download")
    parser.add_argument("--index-revision", help="BrowseComp-Plus official retrieval index revision for explicit download")
    parser.add_argument("--dev-url", default=DEV_URL)
    parser.add_argument("--wiki-url", default=WIKI_URL, help="Hotpot abstracts mirror; official MD5 is still required")
    parser.add_argument("--title-weight", type=float, default=1.0)
    parser.add_argument("--verify-index", action="store_true", help="SHA256 scan of full index before run")
    parser.add_argument("--retriever", choices=["bm25", DENSE_BACKEND, dpr.BACKEND], default="bm25")
    parser.add_argument("--vector-index-dir", type=Path)
    parser.add_argument("--embedding-model-path", type=Path)
    parser.add_argument("--embedding-device", default="cuda:0")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--prompt-data", type=Path,
                        help="training JSONL providing original system/tools; default: RUN_DIR train_data_path or Polar profile")
    parser.add_argument("--question-selection", type=Path, help="ordered frozen selection; limit counts the combined prefix")
    parser.add_argument("--prompt-profile", choices=["legacy", "benchmark", "training", "qwen-native", "original", "official"], default="legacy")
    parser.add_argument('--snippet-tokenizer-path', type=Path, help='local Qwen/Qwen3-0.6B tokenizer for official snippets')
    parser.add_argument("--prompt-date", help="fixed ISO date in the Qwen-native system prompt")
    parser.add_argument("--vllm-urls", help="comma-separated local vLLM replica URLs ending with /v1")
    parser.add_argument("--vllm-concurrency", type=int, default=32, help="concurrent questions per vLLM replica")
    parser.add_argument("--vllm-timeout", type=float, default=300, help="seconds per HTTP request")
    parser.add_argument("--model")
    parser.add_argument("--model-origin", choices=['checkpoint', 'base-qwen35'], default='checkpoint')
    parser.add_argument("--kind", choices=["plain", "beacon"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--num-workers", type=int, default=1,
                        help="one full model replica per GPU; shard questions across explicit CUDA_VISIBLE_DEVICES")
    parser.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--shard-count", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--question-offset", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--overlap-report", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--snippet-tokens", type=int, default=512)
    parser.add_argument("--allow-visit", action="store_true")
    parser.add_argument("--tool-call-retries", type=int, default=1)
    parser.add_argument("--read-tokens", type=int, default=4096)
    parser.add_argument("--tool-count", type=int, default=200)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--max-context", type=int, default=131072)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-tool-tokens", type=int, default=32768)
    parser.add_argument("--observation-window", type=int, default=0)
    parser.add_argument("--judge-model", type=Path)
    parser.add_argument('--llm-judge', action='store_true', help='Add NQ, TriviaQA or HotpotQA semantic judging alongside EM/F1')
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--judge-max-tokens", type=int, default=4096)
    parser.add_argument("--judge-max-context", type=int, default=32768)
    from search_comp.evaluation.tool_agent import add_decoding_arguments
    add_decoding_arguments(parser)
    parser.add_argument("--judge-temperature", type=float, default=0)
    parser.add_argument("--judge-attempts", type=int, default=3)
    parser.add_argument("--judge-enable-thinking", action="store_true")
    parser.add_argument("--skip-judge-preflight", action="store_true")
    parser.add_argument("--judge-top-p", type=float, default=0.8)
    parser.add_argument("--judge-top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    return run(args)


def run(args):
    from search_comp.experiments.validation import ConfigError
    parser = ConfigError()
    from search_comp.evaluation.tool_agent import decoding_options
    try:
        decoding_options(args)
    except ValueError as error:
        parser.error(str(error))
    args.root = args.root or ROOT / "artifacts/benchmarks" / args.benchmark
    retriever = getattr(args, "retriever", "bm25")
    if retriever not in {"bm25", DENSE_BACKEND, dpr.BACKEND}:
        parser.error("RETRIEVER must be bm25, dpr-nq or qwen3-embedding-8b")
    if retriever == dpr.BACKEND:
        if args.benchmark != "nq" or args.action not in {"run", "all"}:
            parser.error("dpr-nq is supported for NQ generation only")
        dpr.resolve_paths(args)
    if retriever == DENSE_BACKEND:
        if args.benchmark != "browsecomp-plus" or args.action not in {"run", "all"}:
            parser.error("Qwen3-Embedding-8B is supported for BrowseComp-Plus generation only")
        if not args.vector_index_dir or not args.embedding_model_path:
            parser.error("dense retrieval requires --vector-index-dir and --embedding-model-path")
        args.vector_index_dir = Path(args.vector_index_dir)
        args.embedding_model_path = Path(args.embedding_model_path)
    snippet_tokenizer_path = getattr(args, "snippet_tokenizer_path", None)
    if snippet_tokenizer_path:
        args.snippet_tokenizer_path = Path(snippet_tokenizer_path)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    positive = ("topk", "snippet_tokens", "read_tokens", "tool_count", "max_turns", "max_context",
                "max_new_tokens", "max_tool_tokens", "judge_max_tokens", "judge_max_context", "judge_top_k", "judge_attempts")
    if any(getattr(args, name) < 1 for name in positive) or args.limit == 0 or args.limit < -1:
        parser.error("budgets must be positive; limit must be -1 or positive")
    if args.num_workers < 1 or args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("num-workers must be positive; invalid shard index/count")
    if args.shard_count > 1 and (args.num_workers > 1 or args.action != "run"):
        parser.error("worker shards require action=run and num-workers=1")
    if args.num_workers > 1 and args.action in {"run", "all"}:
        try:
            worker_devices(args.num_workers, os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        except ValueError as error:
            parser.error(str(error))
    if args.corpus_limit is not None and args.corpus_limit < 1:
        parser.error("corpus-limit must be positive")
    if (not math.isfinite(args.title_weight) or args.title_weight <= 0 or
            not math.isfinite(args.judge_temperature) or args.judge_temperature < 0 or
            not 0 < args.judge_top_p <= 1):
        parser.error("invalid BM25 weight or judge sampling parameters")
    if args.action == "score" and not args.predictions:
        parser.error("score requires --predictions")
    if args.tool_call_retries < 0:
        parser.error("--tool-call-retries must be nonnegative")
    profile = getattr(args, "prompt_profile", "legacy")
    vllm_urls = getattr(args, "vllm_urls", None)
    if vllm_urls:
        from search_comp.evaluation.vllm_client import endpoint_urls

        try:
            endpoint_urls(vllm_urls)
        except ValueError as error:
            parser.error(str(error))
        from search_comp.data.qa_registry import QA_BENCHMARKS
        vllm_profiles = {**{name: {"official"} for name in QA_BENCHMARKS}, "browsecomp-plus": {'qwen-native', 'original', 'official'}, "hotpotqa": {'benchmark', 'official'}}
        if (args.action != "run" or profile not in vllm_profiles.get(args.benchmark, set()) or args.kind != "plain"
                or args.num_workers != 1 or args.shard_count != 1):
            parser.error("vLLM requires a baseline/plain run with the corresponding benchmark prompt and num-workers=1")
        if (args.vllm_concurrency < 1 or not math.isfinite(args.vllm_timeout) or args.vllm_timeout <= 0):
            parser.error("vLLM concurrency and timeout must be positive")
    from search_comp.data.qa_registry import QA_BENCHMARKS
    profiles = {**{name: {"official"} for name in QA_BENCHMARKS}, "browsecomp-plus": {"legacy", "benchmark", "training", "qwen-native", "original", "official"},
                "hotpotqa": {"legacy", "benchmark", "official"}}
    if profile not in profiles.get(args.benchmark, {"legacy"}):
        parser.error("prompt profile is unsupported for this benchmark")
    if args.run_dir and args.benchmark == 'browsecomp-plus' and args.action != 'score':
        from search_comp.experiments.benchmarks import native_evaluation_options
        spec = json.loads((Path(args.run_dir) / 'experiment.json').read_text(encoding='utf-8'))
        checked = native_evaluation_options(spec.get('dataset_manifest', {}), vars(args), args.benchmark, args.root)
        args.prompt_date = checked.get('prompt_date')
    if profile == 'official':
        if args.prompt_data:
            parser.error('official task profile does not accept PROMPT_DATA')
        if args.topk != 5 or args.snippet_tokens != 512 or args.observation_window:
            parser.error('official task profile requires TOPK=5, SNIPPET_TOKENS=512 and OBSERVATION_WINDOW=0')
        if not args.snippet_tokenizer_path:
            parser.error('official task profile requires a local Qwen3-0.6B SNIPPET_TOKENIZER_PATH')
        if not args.snippet_tokenizer_path.is_dir():
            parser.error('SNIPPET_TOKENIZER_PATH must be an existing local Qwen3-0.6B directory')
    if args.benchmark == "hotpotqa" and profile == "benchmark" and args.prompt_data:
        parser.error("HotpotQA benchmark prompt does not accept a prompt override")
    if profile == "qwen-native":
        if (getattr(args, "model_origin", None) != "base-qwen35"
                and not vllm_urls and args.kind != "beacon") or args.prompt_data:
            parser.error("qwen-native requires baseline, a plain vLLM checkpoint or local Beacon and no prompt override")
        prompt_date = getattr(args, "prompt_date", None)
        resume = getattr(args, "resume_from", None)
        if not prompt_date and resume:
            saved = json.loads((Path(resume) / "results/manifest.json").read_text(encoding="utf-8"))
            prompt_date = saved.get("arguments", {}).get("prompt_date")
        args.prompt_date = date.fromisoformat(prompt_date).isoformat() if prompt_date else date.today().isoformat()
    window = getattr(args, "observation_window", 0)
    if window < 0 or window and args.benchmark != "browsecomp-plus":
        parser.error("observation-window must be nonnegative and is only supported for BrowseComp-Plus")
    judge_backend = getattr(args, "judge_backend", "local")
    if judge_backend == "openai":
        supported = args.benchmark == 'browsecomp-plus' or (args.benchmark in ALIAS_JUDGE_DATASETS and args.llm_judge)
        if not supported or args.action != "score" or not args.judge_model:
            parser.error("OpenAI judging requires a model name and a BrowseComp-Plus, NQ or TriviaQA LLM score action")
        if not os.environ.get("OPENAI_API_KEY"):
            parser.error("OpenAI judging requires OPENAI_API_KEY")
        args.judge_url = http_endpoint(args.judge_url)
    if (args.action in {'all', 'score'} and args.llm_judge and not args.judge_model
            and not args.dry_run):
        parser.error('--llm-judge requires --judge-model (local directory)')
    if args.action in {"all", "score"} and args.benchmark == "browsecomp-plus" and not args.retrieval_only and not args.judge_model and not args.dry_run:
        parser.error("BrowseComp-Plus needs --judge-model; use --retrieval-only only for retrieval diagnostics")
    if args.dry_run:
        print(json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2))
        return
    if args.action in {"run", "all"}:
        resolve_checkpoint(args.run_dir, args.model, args.kind)
    if args.action == "download":
        print(json.dumps(download_assets(args.benchmark, args.root, args.corpus_revision, args.official_only,
                                        args.dev_url, args.wiki_url, query_revision=getattr(args, "query_revision", None),
                                        index_revision=getattr(args, "index_revision", None)), indent=2))
        return
    enforce_offline()
    if args.action in {"prepare", "all"}:
        print(json.dumps(prepare_phase(args), indent=2))
        if args.action == "prepare":
            return
    if args.action == "index" or args.action == "all" and not (args.root / "index.sqlite").exists():
        prepared_questions(args.root, args.benchmark)
        print(json.dumps(build_index(args.root, args.title_weight), indent=2))
        if args.action == "index":
            return
    from search_comp.evaluation.training_overlap import select_questions
    rows, manifest = prepared_questions(args.root, args.benchmark)
    rows = select_questions(rows, args.limit, getattr(args, "overlap_report", None),
                            question_selection=getattr(args, "question_selection", None),
                            benchmark=args.benchmark, questions_sha256=manifest["questions_sha256"])
    offset = getattr(args, "question_offset", 0)
    if offset:
        if args.action != "run" or not 0 < offset < len(rows):
            parser.error("invalid worker question offset")
        rows = rows[offset:]
    rows = rows[args.shard_index::args.shard_count]
    if args.action in {"run", "all"}:
        # Resolve before creating a result directory, and before any large model allocation.
        model, kind = resolve_checkpoint(args.run_dir, args.model, args.kind)
        if vllm_urls:
            from search_comp.experiments.vllm_serve import serving_model

            model = serving_model(args.run_dir, model, kind, args.model_origin)
        print(f"[offline {args.benchmark}] selected questions={len(rows)}", flush=True)
        index_metadata = verify_index(args, manifest)
    else:
        model, kind, index_metadata = None, None, None
    if judge_backend == "local" and args.judge_model and not args.judge_model.is_dir():
        parser.error("judge-model must be a local model directory")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or ((args.run_dir / "evaluation" if args.run_dir else ROOT / "artifacts/unassigned") /
                                 f"offline_{args.benchmark}_{stamp}")
    output.mkdir(parents=True, exist_ok=False)
    run_manifest = dict(benchmark=args.benchmark, offline=judge_backend != "openai" and not vllm_urls,
        model=model, kind=kind,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        created_at=datetime.now(timezone.utc).isoformat(), selected_ids=[row["id"] for row in rows],
        questions_sha256=manifest["questions_sha256"], prepared_manifest=manifest, index=index_metadata,
        judge_model=str(args.judge_model) if args.judge_model else None, judge_backend=judge_backend,
        arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        code_sha256={str(path.relative_to(ROOT)): digest(path) for path in
                     [Path(__file__), ROOT / "search_comp/evaluation/judging.py",
                      ROOT / "search_comp/evaluation/tool_agent.py",
                      ROOT / "search_comp/evaluation/qwen_native_browser.py",
                      ROOT / "search_comp/evaluation/vllm_client.py",
                      ROOT / "search_comp/data/openseeker.py",
                      *sorted((ROOT / "search_comp/offline").glob("*.py"))]}, status="running")
    if getattr(args, "question_selection", None):
        run_manifest["question_selection_sha256"] = digest(args.question_selection)
    dump(output / "manifest.json", run_manifest)
    try:
        if getattr(args, "resume_from", None):
            predictions = continue_run(args, output, rows, manifest, run_manifest)
        else:
            predictions = (run_phase(args, output, rows, manifest, index_metadata)
                           if args.action in {"run", "all"} else args.predictions)
        run_manifest["predictions_sha256"] = digest(predictions)
        source_manifest = predictions.parent / "manifest.json"
        if source_manifest.is_file() and source_manifest.parent != output:
            run_manifest["prediction_source_manifest_sha256"] = digest(source_manifest)
        if args.action in {"all", "score"}:
            score_phase(args, output, rows, manifest, predictions)
        run_manifest["status"] = "complete"
    except BaseException:
        run_manifest["status"] = "failed"
        raise
    finally:
        dump(output / "manifest.json", run_manifest)
    print(f"[offline] artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
