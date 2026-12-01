"""Validate embedding placement without CUDA or model dependencies."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from search_comp.offline.qwen_embedding import Encoder, validate_embedding_device
from search_comp.workflows.offline_benchmark import make_parser, worker_command


class EmbeddingDeviceTests(unittest.TestCase):
    def torch(self, kind="cuda", index=0, count=1):
        return SimpleNamespace(device=Mock(return_value=SimpleNamespace(type=kind, index=index)),
                               cuda=SimpleNamespace(device_count=Mock(return_value=count)))

    def test_single_visible_physical_gpu_uses_logical_zero(self):
        fake = self.torch()
        with patch.dict(sys.modules, {"torch": fake}), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3"):
            self.assertEqual(validate_embedding_device("cuda:0").index, 0)

    def test_out_of_range_fails_before_loading_transformers_or_weights(self):
        fake = self.torch(index=3)
        with patch.dict(sys.modules, {"torch": fake, "transformers": None}), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3"):
            with self.assertRaisesRegex(ValueError, "sees 1 CUDA devices") as error:
                Encoder("unused-model-path", "cuda:3")
        self.assertIn("CUDA_VISIBLE_DEVICES='3'", str(error.exception))
        self.assertIn("cuda:0", str(error.exception))

    def test_no_visible_gpu_reports_scheduler_allocation(self):
        fake = self.torch(index=None, count=0)
        with patch.dict(sys.modules, {"torch": fake}):
            with self.assertRaisesRegex(ValueError, "scheduler GPU allocation"):
                validate_embedding_device("cuda")

    def test_cpu_does_not_query_cuda(self):
        fake = self.torch(kind="cpu", index=None, count=0)
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertEqual(validate_embedding_device("cpu").type, "cpu")
        fake.cuda.device_count.assert_not_called()

    def test_two_visible_gpus_allow_logical_one(self):
        fake = self.torch(index=1, count=2)
        with patch.dict(sys.modules, {"torch": fake}), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,5"):
            self.assertEqual(validate_embedding_device("cuda:1").index, 1)

    def test_invalid_device_type_or_syntax_has_a_configuration_error(self):
        fake = self.torch(kind="mps")
        with patch.dict(sys.modules, {"torch": fake}):
            with self.assertRaisesRegex(ValueError, "cpu or cuda"):
                validate_embedding_device("mps")
            fake.device.side_effect = RuntimeError("invalid device")
            with self.assertRaisesRegex(ValueError, "cpu or cuda"):
                validate_embedding_device("cuda:wrong")

    def test_multi_worker_rejects_nonzero_embedding_ordinal_before_loading_model(self):
        # A one-question smoke test can trim a multi-worker launch to one child;
        # that child is still restricted to one visible GPU.
        for workers, count in ((2, 2), (2, 1)):
            with self.subTest(workers=workers, active_children=count):
                args = make_parser().parse_args([
                    "run", "--benchmark", "browsecomp-plus", "--retriever", "qwen3-embedding-8b",
                    "--embedding-device", "cuda:1", "--num-workers", str(workers)])
                with patch("search_comp.workflows.offline_benchmark.resolve_checkpoint") as resolve:
                    with self.assertRaisesRegex(ValueError, "one GPU per worker"):
                        worker_command(args, Path("worker"), 0, count)
                resolve.assert_not_called()

    def test_worker_preserves_cpu_and_logical_zero_and_single_worker_dedicated_gpu(self):
        for device, count in (("cpu", 2), ("cuda", 2), ("cuda:0", 2), ("cuda:1", 1)):
            with self.subTest(device=device, count=count):
                args = make_parser().parse_args(["run", "--benchmark", "browsecomp-plus", "--retriever", "qwen3-embedding-8b",
                                                "--embedding-device", device])
                with patch("search_comp.workflows.offline_benchmark.resolve_checkpoint",
                           return_value=("model", "beacon")):
                    command = worker_command(args, Path("worker"), 0, count)
                self.assertEqual(command[command.index("--embedding-device") + 1], device)


if __name__ == "__main__":
    unittest.main()
