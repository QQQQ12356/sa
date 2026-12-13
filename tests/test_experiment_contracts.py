"""Public experiment contracts; standard library only, no model or network."""
from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from search_comp.data.openseeker import VERSION
from search_comp.evaluation.checkpoints import load_evaluation_model, resolve_checkpoint
from search_comp.evaluation.tool_agent import Registry, ToolError
from search_comp.experiments.benchmarks import resolve_evaluation, resolve_target
from search_comp.experiments import benchmarks
from search_comp.experiments import data as dataset_jobs
from search_comp.experiments.shell_config import launcher_defaults


def parameters(script):
    namespace = runpy.run_path(str(script), run_name="inspect_parameters")
    launcher = script.parent.parent / "sh" / (script.stem + ".sh")
    return launcher_defaults(launcher, namespace["SCHEMA"])
from search_comp.experiments.runtime import ROOT, configure, digest, job, slug, stamp, write_json
from search_comp.experiments.training import resolve_training
from search_comp.trainer.launch import training_command


class ExperimentContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def dataset(self, source="polar"):
        directory = self.directory / "dataset"
        directory.mkdir()
        write_json(directory / "manifest.json", dict(protocol=VERSION,
                   arguments=dict(source=source, max_length=128), tokenizers={"local-model": {}}))
        for split in ("train", "validation", "test"):
            (directory / f"{split}.jsonl").write_text("{}\n" if split == "train" else "", encoding="utf-8")
        return directory

    def training_spec(self, method="plain", source="polar", dataset_name="openseeker"):
        return resolve_training(method, dataset_name, self.dataset(source), "local-model", "qwen35",
                                dict(max_length=128, per_device_batch_size=1), {})

    def evaluation(self):
        directory = self.directory / "evaluation"
        (directory / "results").mkdir(parents=True)
        predictions = directory / "results/predictions.jsonl"
        predictions.write_text('{"id":"q1","prediction":"Paris"}\n', encoding="utf-8")
        write_json(directory / "results/manifest.json", dict(benchmark="hotpotqa"))
        write_json(directory / "job.json", dict(operation="evaluate", status="complete"))
        write_json(directory / "evaluation.json", dict(method="plain", benchmark="hotpotqa",
                   predictions=str(predictions), predictions_sha256=digest(predictions),
                   engine_manifest_sha256=digest(directory / "results/manifest.json")))
        return directory

    def test_plain_retains_dataset_identity_and_empty_validation_is_disabled(self):
        cfg, manifest, fingerprints = self.training_spec()
        self.assertEqual(cfg["data_mode"], "openseeker")
        self.assertIsNone(cfg["val_data_path"])
        self.assertEqual(manifest["arguments"]["source"], "polar")
        self.assertEqual(fingerprints["train_data_path"], digest(cfg["train_data_path"]))

    def test_research_uses_same_protocol_without_becoming_openseeker_dataset(self):
        cfg, manifest, _ = self.training_spec(source="research", dataset_name="research")
        self.assertEqual(cfg["data_mode"], "openseeker")
        self.assertEqual(manifest["arguments"]["source"], "research")

    def test_baseline_training_is_rejected_before_any_data_is_read(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            resolve_training("baseline", "openseeker", "/missing", "model", "qwen35", {}, {})

    def test_wrong_dataset_identity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dataset_name"):
            self.training_spec(source="research")

    def test_browsecomp_sft_has_its_own_training_and_evaluation_identity(self):
        dataset = self.dataset("browsecomp-sft")
        options = ("local-model", "qwen35", dict(max_length=128), {})
        with self.assertRaisesRegex(ValueError, "dataset_name"):
            resolve_training("plain", "research", dataset, *options)
        config, _, _ = resolve_training("plain", "browsecomp-sft", dataset, *options)
        self.assertEqual(config["train_data_path"], str(dataset / "train.jsonl"))

        write_json(self.directory / "job.json", dict(operation="train", status="complete"))
        write_json(self.directory / "experiment.json", dict(method="plain", dataset_name="browsecomp-sft"))
        self.assertEqual(resolve_target("plain", self.directory, None)[0], "browsecomp-sft")

    def test_wrong_tokenizer_identity_is_rejected(self):
        directory = self.dataset()
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            resolve_training("plain", "openseeker", directory, "different-model", "qwen35", dict(max_length=128), {})

    def test_training_cap_cannot_truncate_prepared_trajectories(self):
        with self.assertRaisesRegex(ValueError, "max_length"):
            resolve_training("plain", "openseeker", self.dataset(), "local-model", "qwen35", dict(max_length=64), {})

    def test_baseline_rejects_a_training_run(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            resolve_target("baseline", "some-run", "local-model")

    def test_training_method_rejects_an_explicit_model_override(self):
        with self.assertRaisesRegex(ValueError, "TRAINING_RUN"):
            resolve_target("plain", "some-run", "local-model")

    def test_planned_training_cannot_supply_a_checkpoint(self):
        write_json(self.directory / "job.json", dict(operation="plan", status="complete"))
        write_json(self.directory / "experiment.json", dict(method="plain", dataset_name="openseeker"))
        with self.assertRaisesRegex(ValueError, "正式训练实验"):
            resolve_target("plain", self.directory, None)

    def test_completed_research_run_resolves_to_its_own_method(self):
        write_json(self.directory / "job.json", dict(operation="train", status="complete"))
        write_json(self.directory / "experiment.json", dict(method="beacon", dataset_name="research"))
        result = resolve_target("beacon", self.directory, None)
        self.assertEqual(result, ("research", self.directory.resolve(), None, "beacon", "checkpoint"))
        with self.assertRaisesRegex(ValueError, "方法"):
            resolve_target("plain", self.directory, None)

    def test_explicit_checkpoint_requires_matching_run_and_complete_shards(self):
        run = self.directory / "run"
        checkpoint = run / "models/model/checkpoint-200"
        checkpoint.mkdir(parents=True)
        write_json(run / "job.json", dict(operation="train", status="failed"))
        write_json(run / "experiment.json", dict(method="plain", dataset_name="research"))
        write_json(checkpoint / "config.json", {})
        write_json(checkpoint / "model.safetensors.index.json",
                   dict(weight_map={"layer": "model-00001-of-00001.safetensors"}))
        with self.assertRaisesRegex(ValueError, "完整权重"):
            resolve_target("plain", run, None, checkpoint.name)
        (checkpoint / "model-00001-of-00001.safetensors").touch()
        self.assertEqual(resolve_target("plain", run, None, checkpoint)[2], str(checkpoint.resolve()))
        with self.assertRaisesRegex(ValueError, "SA_CHECKPOINT"):
            resolve_target("plain", run, None, self.directory / "checkpoint-200")
        with self.assertRaisesRegex(ValueError, "最终模型"):
            resolve_target("plain", run, None)
        write_json(run / "job.json", dict(operation="plan", status="complete"))
        with self.assertRaisesRegex(ValueError, "正式训练实验"):
            resolve_target("plain", run, None, checkpoint.name)

    def test_beacon_adapter_uses_resolved_training_config_and_checkpoint_tokenizer(self):
        run = self.directory
        checkpoint = run / "models/model/checkpoint-200"
        checkpoint.mkdir(parents=True)
        write_json(run / "job.json", dict(operation="train", status="failed"))
        write_json(run / "experiment.json", dict(method="beacon", dataset_name="research"))
        config = dict(beacon_ratio=[8])
        write_json(checkpoint.parent / "resolved_config.json", dict(model_name_or_path="/base", beacon=config))
        write_json(checkpoint / "adapter_config.json", {})
        (checkpoint / "adapter_model.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "beacon_state.pt"):
            resolve_target("beacon", run, None, checkpoint.name)
        (checkpoint / "beacon_state.pt").touch()
        (checkpoint / "tokenizer.json").touch()
        selected = resolve_target("beacon", run, None, checkpoint.name)[2]
        model = Mock()
        loader = SimpleNamespace(load_beacon_model=Mock(), load_beacon_adapter=Mock(return_value=model),
                                 load_tokenizer=Mock(return_value="tokenizer"))
        with patch.dict(sys.modules, {"search_comp.models.model_loader": loader}):
            self.assertEqual(load_evaluation_model(selected, "beacon", "checkpoint", run), (model, "tokenizer"))
        loader.load_beacon_adapter.assert_called_once_with("/base", selected, config, device_map="auto")
        loader.load_tokenizer.assert_called_once_with(selected)
        loader.load_beacon_model.assert_not_called()
        model.eval.assert_called_once()

    def test_final_model_and_full_beacon_checkpoint_resolve_separately(self):
        run = self.directory
        final = run / "models/model/final"
        periodic = final.with_name("checkpoint-200")
        final.mkdir(parents=True)
        periodic.mkdir()
        write_json(run / "job.json", dict(operation="train", status="complete"))
        write_json(run / "experiment.json", dict(method="beacon", dataset_name="research"))
        config = dict(architectures=["BeaconQwen3_5ForCausalLM"])
        write_json(final / "config.json", config)
        write_json(periodic / "config.json", config)
        write_json(final.parent / "train_summary.json", dict(final_model_path=str(final)))
        (periodic / "model.safetensors").touch()
        self.assertEqual(resolve_checkpoint(run, None, None), (str(final.resolve()), "beacon"))
        self.assertEqual(resolve_target("beacon", run, None, periodic.name)[2], str(periodic.resolve()))

    def test_plain_adapter_uses_the_original_base_and_tokenizer_plan(self):
        checkpoint = self.directory / "models/model/checkpoint-200"
        checkpoint.mkdir(parents=True)
        write_json(self.directory / "experiment.json", dict(training_config=dict(model_name_or_path="/base")))
        write_json(checkpoint / "adapter_config.json", {})
        (checkpoint / "adapter_model.safetensors").touch()
        model = Mock()
        plan = dict(tokenizer="/base")
        plain = SimpleNamespace(resolve_plain_evaluation=Mock(return_value=plan),
                                load_plain_evaluation_model=Mock(return_value=model))
        loader = SimpleNamespace(load_beacon_model=Mock(), load_tokenizer=Mock(return_value="tokenizer"))
        with patch.dict(sys.modules, {"search_comp.models.model_loader": loader, "search_comp.models.plain_qwen3": plain}):
            self.assertEqual(load_evaluation_model(str(checkpoint), "plain", "checkpoint", self.directory), (model, "tokenizer"))
        plain.resolve_plain_evaluation.assert_called_once_with(str(checkpoint), base_model_path="/base")
        plain.load_plain_evaluation_model.assert_called_once_with(plan)
        loader.load_tokenizer.assert_called_once_with("/base")

    def test_score_requires_matching_method_and_benchmark(self):
        directory = self.evaluation()
        resolve_evaluation("plain", "hotpotqa", directory)
        for method, benchmark in (("beacon", "hotpotqa"), ("plain", "browsecomp-plus")):
            with self.assertRaisesRegex(ValueError, "不一致"):
                resolve_evaluation(method, benchmark, directory)

    def test_modified_predictions_are_rejected(self):
        directory = self.evaluation()
        (directory / "results/predictions.jsonl").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "预测文件"):
            resolve_evaluation("plain", "hotpotqa", directory)

    def test_modified_evaluation_manifest_is_rejected(self):
        directory = self.evaluation()
        write_json(directory / "results/manifest.json", dict(benchmark="wrong"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            resolve_evaluation("plain", "hotpotqa", directory)

    def test_job_preserves_terminal_detection(self):
        with patch("sys.stdout") as stdout, patch("sys.stderr") as stderr:
            stdout.isatty.return_value = True
            stderr.isatty.return_value = False
            with job(self.directory / "tty", "test", {}):
                self.assertTrue(sys.stdout.isatty())
                self.assertFalse(sys.stderr.isatty())

    def test_job_records_complete_status_and_refuses_to_overwrite(self):
        directory = self.directory / "job"
        with job(directory, "test", dict(method="plain")):
            print("captured-output")
        self.assertEqual(json.loads((directory / "job.json").read_text())["status"], "complete")
        self.assertIn("captured-output", (directory / "console.log").read_text())
        with self.assertRaises(FileExistsError):
            with job(directory, "test", {}):
                pass

    def test_job_archives_the_actual_shell_configuration(self):
        launcher = self.directory / "entry.sh"
        launcher.write_text("export SA_PLAN_ONLY=true\n", encoding="utf-8")
        directory = self.directory / "archived"
        with patch.dict(os.environ, {"SA_LAUNCHER": str(launcher)}):
            with job(directory, "test", {}):
                pass
        self.assertEqual((directory / "source_launcher.sh").read_bytes(), launcher.read_bytes())

    def test_job_records_failure_and_reraises_the_original_error(self):
        directory = self.directory / "failed"
        with self.assertRaisesRegex(RuntimeError, "expected failure"):
            with job(directory, "test", {}):
                raise RuntimeError("expected failure")
        self.assertEqual(json.loads((directory / "job.json").read_text())["status"], "failed")

    def test_artifact_names_cannot_escape_their_method_directory(self):
        for label in ("../beacon", "a/b", "a\\b", "", "two words"):
            with self.assertRaises(ValueError):
                slug(label)
        self.assertNotEqual(stamp("repeat"), stamp("repeat"))

    def test_windows_guard_prevents_real_jobs(self):
        with patch("platform.system", return_value="Windows"):
            with self.assertRaisesRegex(RuntimeError, "Linux"):
                configure({})

    def test_multi_gpu_training_uses_the_explicit_inline_zero_config(self):
        with patch.dict(os.environ, dict(CUDA_VISIBLE_DEVICES="2,3", NPROC_PER_NODE="2", DISTRIBUTED_BACKEND="zero2")):
            command = training_command("search_comp.trainer.plain_sft_trainer", ["--config", "run/train.yaml"],
                       deepspeed_configs={"zero2": {"zero_optimization": {"stage": 2}}})
        self.assertIn("--nproc_per_node=2", command)
        self.assertEqual(command[-2], "--set")
        self.assertEqual(json.loads(command[-1].split("=", 1)[1])["zero_optimization"]["stage"], 2)

    def test_beacon_zero3_is_rejected(self):
        with patch.dict(os.environ, dict(NPROC_PER_NODE="2", DISTRIBUTED_BACKEND="zero3")):
            with self.assertRaisesRegex(ValueError, "zero3"):
                training_command("search_comp.trainer.beacon_trainer", [])

    def test_online_tool_call_budget_blocks_the_whole_excess_batch(self):
        calls = []
        registry = Registry({"search": lambda **kwargs: calls.append(kwargs) or "ok"}, max_calls=1)
        action = dict(name="search", arguments=dict(query=["q"]))
        registry.execute([action])
        with self.assertRaisesRegex(ToolError, "budget"):
            registry.execute([action])
        self.assertEqual(calls, [dict(query=["q"])])

    def test_research_reselection_preserves_published_validation_membership(self):
        from search_comp.data.research import normalize_research
        raw = dict(messages=[dict(role="system", content='Research. <tools>{"name":"search"}</tools>'),
            dict(role="user", content="Where?"), dict(role="reasoning", content="Look up."),
            dict(role="tool_call", content='<tool_call>{"name":"search","arguments":{"query":["city"]}}</tool_call>'),
            dict(role="tool_output", content="Paris."), dict(role="answer", content="Paris")])
        original = self.directory / "validation.jsonl"
        labels = ("Correct", "Incorrect", None)
        samples = []
        for index, label in enumerate(labels):
            sample = json.loads(json.dumps(raw))
            sample["messages"][1]["content"] = f"Where {index}?"
            sample["trajectory correctness"] = label
            samples.append(sample)
        original.write_text("".join(json.dumps(sample) + "\n" for sample in samples), encoding="utf-8")
        prepared = self.directory / "prepared"
        prepared.mkdir()
        rows = [normalize_research(sample, index=index) for index, sample in enumerate(samples)]
        for row in rows:
            row["lengths"] = {"local-model": dict(total=100)}
        (prepared / "normalized.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        write_json(prepared / "manifest.json", dict(protocol=VERSION, tokenizers={"local-model": {}},
            arguments=dict(source="research", input=[str(original)], seed=42, val_fraction=0, test_fraction=0)))
        for mode in ("Correct", "Incorrect", "any"):
            profile = f"derived_{mode}"
            with self.subTest(mode=mode), patch.object(dataset_jobs, "configure"), \
                    patch.object(dataset_jobs, "ROOT", self.directory):
                dataset_jobs.select_dataset(dataset_name="research", prepared=prepared, profile=profile,
                    tokenizer="local-model", min_length=1, max_length=128, exact_length=None,
                    correctness=mode, observations="any", environment={})
            selected = self.directory / "artifacts/datasets/research/prepared" / profile
            self.assertEqual((selected / "train.jsonl").read_text(), "")
            self.assertEqual((selected / "test.jsonl").read_text(), "")
            kept = [json.loads(line) for line in (selected / "validation.jsonl").read_text().splitlines()]
            self.assertEqual([row["correctness"] for row in kept],
                             [label for label in labels if mode == "any" or label == mode])

    def test_every_method_entry_imports_without_running_or_loading_models(self):
        for method, count in (("plain", 6), ("beacon", 12), ("baseline", 7)):
            scripts = list((ROOT / "scripts" / method / "py").glob("*.py"))
            self.assertEqual(len(scripts), count)
            for script in scripts:
                namespace = parameters(script)
                self.assertIn("TEST_PATTERNS" if script.stem.startswith("90_") else "ENVIRONMENT", namespace)

    def test_experiment_benchmark_pairs_archive_and_score_at_their_owner(self):
        """Exercise the public orchestration with a tiny in-memory engine adapter."""
        from search_comp.workflows import benchmark_openseeker, offline_benchmark
        targets = [("plain", "openseeker", None), ("plain", "research", None),
                   ("beacon", "openseeker", None), ("beacon", "research", None),
                   ("plain", "research", "checkpoint-200"), ("beacon", "research", "checkpoint-200"),
                   ("baseline", "untrained", None)]
        for method, dataset, checkpoint in targets:
            entries = (("browsecomp", "40_test_browsecomp"), ("browsecomp-plus", "42_test_browsecomp_plus"),
                       ("hotpotqa", "44_test_hotpotqa")) if method == "beacon" else (
                           ("browsecomp-plus", "46_run_browsecomp_plus"), ("hotpotqa", "47_run_hotpotqa"))
            for benchmark, entry in entries:
                with self.subTest(method=method, dataset=dataset, benchmark=benchmark, checkpoint=checkpoint):
                    filename = ROOT / "scripts" / method / "py" / f"{entry}.py"
                    settings = parameters(filename)
                    generation = settings["GENERATION"]
                    if method != "beacon":
                        generation["prompt_profile"] = "qwen-native" if benchmark == "browsecomp-plus" else "benchmark"
                    if method != "baseline":
                        self.assertIn(settings["CHECKPOINT"], (None, ""))
                    assets = self.directory / "benchmarks" / benchmark
                    assets.mkdir(parents=True, exist_ok=True)
                    (assets / "questions.jsonl").write_text('{"query":"q","answer":"Paris"}\n', encoding="utf-8")
                    (assets / 'prepared').mkdir(exist_ok=True)
                    (assets / 'prepared/questions.jsonl').write_bytes((assets / 'questions.jsonl').read_bytes())
                    training_run = selected = None
                    if method != "baseline":
                        training_run = self.directory / method / dataset
                        training_run.mkdir(parents=True, exist_ok=True)
                        write_json(training_run / "job.json",
                                   dict(operation="train", status="running" if checkpoint else "complete"))
                        train = training_run / 'train.jsonl'
                        train.write_text(json.dumps(dict(id='t1', question='q')) + '\n', encoding='utf-8')
                        write_json(training_run / "experiment.json", dict(method=method, dataset_name=dataset,
                                   training_config=dict(train_data_path=str(train)),
                                   data_fingerprints=dict(train_data_path=digest(train))))
                        if checkpoint:
                            selected = training_run / "models/model" / checkpoint
                            selected.mkdir(parents=True, exist_ok=True)
                            write_json(selected / "adapter_config.json", {})
                            (selected / "adapter_model.safetensors").touch()
                            if method == "beacon":
                                (selected / "beacon_state.pt").touch()
                    observed = []

                    def engine(args):
                        observed.append(args)
                        args.output_dir.mkdir(parents=True, exist_ok=False)
                        metadata = dict(benchmark=benchmark, data_sha256=digest(assets / "questions.jsonl"))
                        write_json(args.output_dir / "manifest.json", metadata)
                        if args.predictions is None:
                            name = f"result_tool{args.tool_count}.jsonl" if benchmark == "browsecomp" else "predictions.jsonl"
                            (args.output_dir / name).write_text('{"prediction":"Paris"}\n', encoding="utf-8")
                        else:
                            write_json(args.output_dir / "summary.metrics.json", dict(complete=True, em=1.0))

                    adapter = benchmark_openseeker if benchmark == "browsecomp" else offline_benchmark
                    with patch.object(benchmarks, "configure"), patch.object(benchmarks, "ROOT", self.directory), patch.object(adapter, "run", engine):
                        evaluation = benchmarks.evaluate(method=method, benchmark=benchmark, benchmark_dir=assets,
                            training_run=training_run, model_path="/local/base" if method == "baseline" else None,
                            prompt_data=None, run_name="smoke", generation=generation, environment={}, checkpoint=checkpoint)
                        scoring = benchmarks.score(method=method, benchmark=benchmark, evaluation_dir=evaluation,
                            run_name="judge", judge=dict(judge_model=None, llm_judge=False), environment={})
                    owner = training_run or self.directory / "artifacts/experiments/baseline/untrained"
                    self.assertTrue(evaluation.is_relative_to(owner / "evaluation" / benchmark))
                    self.assertTrue(scoring.is_relative_to(evaluation / "scores"))
                    self.assertEqual(observed[0].kind, "beacon" if method == "beacon" else "plain")
                    self.assertEqual(observed[0].model_origin, "base-qwen35" if method == "baseline" else "checkpoint")
                    if method != "beacon":
                        self.assertEqual(observed[0].prompt_profile, generation["prompt_profile"])
                        self.assertTrue(observed[0].vllm_urls)
                    if selected:
                        source = json.loads((evaluation / "evaluation.json").read_text(encoding="utf-8"))
                        self.assertEqual(source["checkpoint"], checkpoint)
                        self.assertEqual(source["model_path"], str(selected.resolve()))
                        self.assertEqual(observed[0].model, str(selected.resolve()))
                        if method == "beacon" and benchmark != "browsecomp":
                            command = offline_benchmark.worker_command(observed[0], evaluation / "worker", 0, 2)
                            self.assertEqual(command[command.index("--model") + 1], str(selected.resolve()))
                            self.assertEqual(command[command.index("--run-dir") + 1], str(training_run.resolve()))
                    self.assertEqual(observed[1].limit, generation["limit"])
                    self.assertIsNone(observed[1].model)
                    self.assertEqual(json.loads((scoring / "job.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
