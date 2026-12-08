"""Check compatibility-library scoping without a GPU or a Conda installation."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SETUP = Path(__file__).resolve().parents[1] / "scripts/tools/py/01_setup_vllm_conda.py"
spec = importlib.util.spec_from_file_location("vllm_conda_setup", SETUP)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class VllmRuntimeEnvTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.prefix = Path(self.temporary.name)
        compat = self.prefix / "cuda-compat-13-0/usr/local/cuda-13.0/compat"
        compat.mkdir(parents=True)
        (compat / "libcuda.so.1").touch()
        self.python_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"

    def assembler(self, python_dir, package="cu13"):
        binary = self.prefix / "lib" / python_dir / "site-packages/nvidia" / package / "bin/ptxas"
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.touch()
        return binary

    def test_ignores_other_python_versions(self):
        expected = self.assembler(self.python_dir)
        self.assembler("python3.1")
        with patch.object(setup, "driver_branch", return_value=570):
            env = setup.runtime_env(self.prefix)
        self.assertEqual(env["TRITON_PTXAS_PATH"], str(expected))

    def test_does_not_use_another_python_when_current_assembler_is_missing(self):
        self.assembler("python3.1")
        with patch.object(setup, "driver_branch", return_value=570):
            with self.assertRaisesRegex(RuntimeError, "ptxas"):
                setup.runtime_env(self.prefix)

    def test_rejects_multiple_assemblers_in_current_python(self):
        self.assembler(self.python_dir)
        self.assembler(self.python_dir, "cuda_nvcc")
        with patch.object(setup, "driver_branch", return_value=570):
            with self.assertRaisesRegex(RuntimeError, "ptxas"):
                setup.runtime_env(self.prefix)


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires native Bash")
class VllmCondaLaunchersTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="sa vllm ")
        self.addCleanup(self.temporary.cleanup)
        self.prefix = Path(self.temporary.name)
        (self.prefix / "bin").mkdir()
        self.fake_bin = self.prefix / "fake-bin"
        self.fake_bin.mkdir()
        self.driver = self.fake_bin / "nvidia-smi"
        self.driver.write_text("#!/bin/sh\nprintf '570.86.10\\n'\n")
        self.driver.chmod(0o755)
        self.compat = str(self.prefix / "cuda-compat-13-0/usr/local/cuda-13.0/compat")
        self.ptxas = str(self.prefix / "assembler with spaces/ptxas")
        setup.write_launchers(self.prefix, {"TRITON_PTXAS_PATH": self.ptxas})
        self.env = os.environ.copy()
        self.env["PATH"] = str(self.fake_bin) + os.pathsep + self.env["PATH"]
        for name in ("LD_LIBRARY_PATH", "TRITON_PTXAS_PATH", "SA_VLLM_BIN"):
            self.env.pop(name, None)

    def shell(self, script, *args, check=True):
        return subprocess.run(
            ["bash", "-c", script, "test", *map(str, args)], env=self.env,
            check=check, text=True, capture_output=True,
        )

    def test_activation_restores_set_and_unset_variables(self):
        activate = self.prefix / "etc/conda/activate.d/sa-vllm.sh"
        deactivate = self.prefix / "etc/conda/deactivate.d/sa-vllm.sh"
        self.shell('''set -euo pipefail
export LD_LIBRARY_PATH='/original library'
export SA_VLLM_BIN=''
source "$1"
[[ "$LD_LIBRARY_PATH" == "$3:/original library" ]]
[[ "$TRITON_PTXAS_PATH" == "$4" ]]
source "$2"
[[ "$LD_LIBRARY_PATH" == '/original library' ]]
[[ "${TRITON_PTXAS_PATH+x}" == '' ]]
[[ "${SA_VLLM_BIN+x}" == x && "$SA_VLLM_BIN" == '' ]]
''', activate, deactivate, self.compat, self.ptxas)

    def test_wrapper_scopes_libraries_and_preserves_arguments(self):
        target = self.prefix / "bin/vllm"
        target.write_text('''#!/usr/bin/env bash
set -euo pipefail
[[ "$LD_LIBRARY_PATH" == "$EXPECTED_COMPAT:/training/lib" ]]
[[ "$TRITON_PTXAS_PATH" == "$EXPECTED_PTXAS" ]]
[[ "$#" == 2 && "$1" == serve && "$2" == '/model with spaces' ]]
''')
        target.chmod(0o755)
        self.env.update(LD_LIBRARY_PATH="/training/lib", EXPECTED_COMPAT=self.compat,
                        EXPECTED_PTXAS=self.ptxas)
        run = subprocess.run([str(self.prefix / "bin/sa-vllm"), "serve", "/model with spaces"],
                             env=self.env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_wrapper_rejects_changed_driver(self):
        self.driver.write_text("#!/bin/sh\nprintf '580.95.05\\n'\n")
        run = self.shell('exec "$1" --version', self.prefix / "bin/sa-vllm", check=False)
        self.assertEqual(run.returncode, 2)
        self.assertIn("R570", run.stderr)


if __name__ == "__main__":
    unittest.main()
