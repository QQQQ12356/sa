"""Mix selected splits from immutable prepared dataset versions."""
from collections import Counter
from contextlib import ExitStack
import json
from math import gcd
import random

from search_comp.data.openseeker import VERSION, question_key
from search_comp.data.browsecomp_sft import SOURCE
from .data import DATASET_SOURCES
from .runtime import ROOT, digest, job, path, read_json, slug, stamp, write_json


SPLITS = ("test", "validation", "train")


def read_rows(stream):
    offset = stream.tell()
    while line := stream.readline():
        if line.strip():
            yield offset, json.loads(line)
        offset = stream.tell()


def mix_datasets(*, openseeker_prepared=None, research_prepared=None, profile, tokenizer,
                 max_length, ratio, seed, browsecomp_sft_prepared=None, datasets=None):
    directories = {"openseeker": openseeker_prepared, "research": research_prepared,
                   SOURCE: browsecomp_sft_prepared}
    if datasets is not None:
        if not isinstance(datasets, dict) or any((openseeker_prepared, research_prepared, browsecomp_sft_prepared)):
            raise ValueError('DATASETS must be a source-to-directory mapping; do not combine with legacy inputs')
        if any(name not in DATASET_SOURCES or not directory for name, directory in datasets.items()):
            raise ValueError('DATASETS contains an unknown source or empty path')
        directories = datasets
    parents = {name: path(directory) for name, directory in directories.items() if directory}
    if len(parents) < 2:
        raise ValueError("混合至少需要两个不同来源")
    if len(set(parents.values())) != len(parents):
        raise ValueError("父版本目录必须互不相同")
    parts = ratio.split(":")
    if len(parts) != len(parents) or any(not part.isascii() or not part.isdecimal() for part in parts):
        raise ValueError(f"RATIO 须为 {len(parents)} 个以冒号分隔的非负整数")
    weights = tuple(map(int, parts))
    if not any(weights):
        raise ValueError("RATIO 至少有一项大于 0")
    if max_length < 1:
        raise ValueError("MAX_LENGTH 必须为正数")
    divisor = gcd(*weights)
    weights = tuple(weight // divisor for weight in weights)
    source_weights = dict(zip(parents, weights))
    output = ROOT / "artifacts/datasets/mixed/prepared" / slug(profile)
    settings = dict(source="mixed", tokenizer=tokenizer, max_length=max_length, ratio=ratio, seed=seed,
                    ratio_order=list(parents))
    with job(output.parent.parent / "jobs" / stamp("mix"), "mix_datasets",
             dict(settings, parents=parents, output=output)):
        if output.exists():
            raise FileExistsError(f"数据版本已存在；修改 PROFILE: {output}")
        provenance, tokenizers, protected, snapshots, prompt_modes, guards = {}, {}, set(), [], Counter(), []
        for name, directory in parents.items():
            manifest_path = directory / "manifest.json"
            manifest = read_json(manifest_path)
            if manifest.get("protocol") != VERSION or manifest["arguments"]["source"] not in DATASET_SOURCES[name]:
                raise ValueError(f"父版本来源或轨迹协议不匹配: {directory}")
            metadata = manifest["tokenizers"].get(tokenizer)
            if not metadata or not metadata.get("backend_sha256"):
                raise ValueError(f"父版本缺少指定 tokenizer 或其指纹: {directory}")
            tokenizers[name] = metadata
            provenance[name] = dict(path=str(directory), manifest_sha256=digest(manifest_path),
                                    splits={split: digest(directory / f"{split}.jsonl") for split in SPLITS})
            isolation = manifest.get('isolation', {})
            protected.update(isolation.get('protected_question_keys', []))
            snapshots.extend(isolation.get('snapshots', []))
            prompt_modes.update(manifest.get('prompt_modes', {}))
            if isolation.get('association_guard'):
                guards.append(isolation['association_guard'])
        from search_comp.data.musique_associations import AssociationMatcher, merge_guards
        guard = merge_guards(guards)
        if {'nq-deepseek-trajectories', 'musique-deepseek-trajectories'} <= parents.keys() and not guard:
            raise ValueError('NQ+MuSiQue mixing requires the official single-hop association guard; '
                             'download-associations and prepare a new SFT profile first (also for zero weights)')
        matcher = AssociationMatcher(guard)
        shared_tokenizer = next(iter(tokenizers.values()))
        if any(metadata != shared_tokenizer for metadata in tokenizers.values()):
            raise ValueError("父版本的 tokenizer 计长身份不一致")

        rows = {split: {name: [] for name in parents} for split in SPLITS}
        assignments, excluded, seen = {}, Counter(), set()
        # Highest priority holds across sources, even if the held-out row is over length.
        for split in SPLITS:
            for name, directory in parents.items():
                if split == 'train' and source_weights[name] == 0:
                    continue
                with (directory / f"{split}.jsonl").open("rb") as stream:
                    for offset, row in read_rows(stream):
                        key = question_key(row["question"])
                        if split == 'train' and matcher.matches(row, 'nq' if name == 'nq-deepseek-trajectories' else None):
                            excluded['musique_singlehop_association'] += 1
                            continue
                        if split == 'train' and key in protected:
                            excluded['protected_benchmark'] += 1
                            continue
                        if assignments.setdefault(key, split) != split:
                            excluded["cross_split"] += 1
                            continue
                        length = row["lengths"][tokenizer]["total"]
                        if type(length) is not int or length < 1:
                            raise ValueError(f"无效的轨迹计长: {directory}, id={row['id']}")
                        if length > max_length:
                            excluded["over_length"] += 1
                            continue
                        if (split, key) in seen:
                            excluded['duplicate_question'] += 1
                            continue
                        seen.add((split, key))
                        rows[split][name].append((offset, length))

        train = rows["train"]
        available = {name: len(pool) for name, pool in train.items()}
        # Zero weights disable training samples only; held-out questions still reserve their split.
        batches = min(available[name] // weight for name, weight in zip(parents, weights) if weight)
        if not batches:
            raise ValueError(f"可用训练样本不足以满足比例 {ratio}: {available}")
        rng = random.Random(seed)
        for name, weight in zip(parents, weights):
            train[name] = rng.sample(train[name], batches * weight)

        output.mkdir(parents=True)
        counts = {}
        for split, pools in rows.items():
            counts[split] = {name: dict(samples=len(pool), tokens=sum(length for _, length in pool))
                             for name, pool in pools.items()}
            combined = [(name, offset) for name, pool in pools.items() for offset, _ in pool]
            if split == "train":
                rng.shuffle(combined)
            with ExitStack() as stack:
                inputs = {name: stack.enter_context((directory / f"{split}.jsonl").open("rb"))
                          for name, directory in parents.items()}
                target = stack.enter_context((output / f"{split}.jsonl").open("wb"))
                for name, offset in combined:
                    stream = inputs[name]
                    stream.seek(offset)
                    target.write(stream.readline().rstrip(b"\r\n") + b"\n")
        actual_ratio = ":".join(str(len(train[name])) for name in parents)
        write_json(output / "manifest.json", dict(
            protocol=VERSION, arguments=settings, tokenizers={tokenizer: shared_tokenizer},
            parents=provenance, counts=counts, available_train=available, excluded=dict(excluded),
            actual_train_ratio=actual_ratio, prompt_modes=dict(prompt_modes),
            isolation=dict(version='qa-isolation-v1', protected_question_keys=sorted(protected),
                           snapshots=snapshots, **({'association_guard': guard} if guard else {}))))
        print(f"DATASET_DIR = {str(output)!r}; train {':'.join(parents)} = {actual_ratio}")
