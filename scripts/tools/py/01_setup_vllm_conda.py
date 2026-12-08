#!/usr/bin/env python3
"""A800/R570 vLLM installer; settings are supplied by the matching shell entry."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[3]
COMPAT_URL = (
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/"
    "cuda-compat-13-0_580.65.06-0ubuntu1_amd64.deb"
)
COMPAT_SHA256 = "11a067e09aeb3d16b025c77225d26493857926edc17104dc1bdcfa63f9293e48"


def run(args, **kwargs):
    print("+ " + shlex.join(map(str, args)), flush=True)
    return subprocess.run(list(map(str, args)), check=True, **kwargs)


def driver_branch():
    versions = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip().splitlines()
    branches = {int(version.strip().split(".")[0]) for version in versions}
    if branches != {570}:
        raise RuntimeError(
            f"此安装方案专用于 R570，当前驱动为 {versions}。升级驱动后请重新选择兼容库。"
        )
    return 570


def runtime_env(prefix):
    env = os.environ.copy()
    # Select this compatibility driver only on the explicitly supported R570 host.
    driver_branch()
    compat = prefix / "cuda-compat-13-0/usr/local/cuda-13.0/compat"
    if not (compat / "libcuda.so.1").exists():
        raise RuntimeError(f"缺少兼容驱动库：{compat / 'libcuda.so.1'}")
    env["LD_LIBRARY_PATH"] = str(compat) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    # Use the pinned CUDA 13.0 assembler rather than a newer bundled assembler.
    # Other Python-version directories may remain in an existing Conda prefix.
    python_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"
    packages = prefix / "lib" / python_dir / "site-packages"
    ptxas = sorted(packages.glob("nvidia/**/ptxas"))
    if len(ptxas) != 1:
        raise RuntimeError(f"无法唯一定位 CUDA 13.0 ptxas：{ptxas}")
    env["TRITON_PTXAS_PATH"] = str(ptxas[0])
    return env


def write_launchers(prefix, env):
    compat = str(prefix / "cuda-compat-13-0/usr/local/cuda-13.0/compat")
    ptxas = env["TRITON_PTXAS_PATH"]
    # The wrapper works even when project launchers run in the training environment.
    for name, target in (("sa-vllm", "vllm"), ("sa-vllm-python", "python")):
        launcher = prefix / "bin" / name
        launcher.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'branch=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)\n'
            '[[ "$branch" == 570.* ]] || { echo "此 wrapper 专用于 R570；驱动变化后请重新配置。" >&2; exit 2; }\n'
            f'export LD_LIBRARY_PATH={shlex.quote(compat)}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\n'
            f'export TRITON_PTXAS_PATH={shlex.quote(ptxas)}\n'
            f'exec {shlex.quote(str(prefix / "bin" / target))} "$@"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)
    # Activation saves and restores the user's original variables, including unset values.
    names = ("LD_LIBRARY_PATH", "TRITON_PTXAS_PATH", "SA_VLLM_BIN")
    activate = ["# Generated for the sa-vllm A800/R570 environment."]
    deactivate = []
    for name in names:
        activate += [
            f'export _SA_VLLM_HAD_{name}="${{{name}+yes}}"',
            f'export _SA_VLLM_OLD_{name}="${{{name}-}}"',
        ]
        deactivate += [
            f'if [ "${{_SA_VLLM_HAD_{name}-}}" = yes ]; then',
            f'  export {name}="${{_SA_VLLM_OLD_{name}-}}"',
            f'else unset {name}; fi',
            f'unset _SA_VLLM_HAD_{name} _SA_VLLM_OLD_{name}',
        ]
    activate += [
        '# Do not inject the old compatibility driver after a host driver upgrade.',
        'if nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | grep -q "^570\\."; then',
        f'  export LD_LIBRARY_PATH={shlex.quote(compat)}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}',
        'else echo "sa-vllm: 驱动已变化，请重新配置兼容库和 wrapper。" >&2; fi',
        f'export TRITON_PTXAS_PATH={shlex.quote(ptxas)}',
        f'export SA_VLLM_BIN={shlex.quote(str(prefix / "bin/sa-vllm"))}',
    ]
    for folder, lines in (("activate.d", activate), ("deactivate.d", deactivate)):
        path = prefix / "etc/conda" / folder / "sa-vllm.sh"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def install():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("需要 Linux x86_64")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("需要独立 Conda Python 3.12 环境")
    prefix = Path(sys.prefix).resolve()
    if Path(os.environ.get("CONDA_PREFIX", "")).resolve() != prefix:
        raise RuntimeError("请通过匹配的 Conda shell 入口运行")
    libc_version = tuple(map(int, platform.libc_ver()[1].split(".")[:2]))
    if libc_version < (2, 28):
        raise RuntimeError("vLLM wheel 要求 glibc >= 2.28")
    driver_branch()
    gpu_names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip().splitlines()
    if not gpu_names or any("A800" not in name for name in gpu_names):
        raise RuntimeError(f"本方案按用户的 A800 服务器配置，检测到：{gpu_names}")

    manifest_path = prefix / "sa-vllm-install.json"
    manifest_path.write_text(json.dumps({"status": "installing", "model_verified": False}),
                             encoding="utf-8")

    cache = prefix / "sa-vllm-downloads"
    cache.mkdir(exist_ok=True)
    package = cache / COMPAT_URL.rsplit("/", 1)[-1]
    if not package.exists() or hashlib.sha256(package.read_bytes()).hexdigest() != COMPAT_SHA256:
        temporary = package.with_suffix(".partial")
        print(f"下载 NVIDIA 官方兼容包：{COMPAT_URL}", flush=True)
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(COMPAT_URL, timeout=120) as response, temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if hashlib.sha256(temporary.read_bytes()).hexdigest() != COMPAT_SHA256:
                    raise RuntimeError("兼容包 SHA256 不匹配")
                break
            except (OSError, urllib.error.URLError, RuntimeError) as error:
                print(f"兼容包下载/校验失败（{attempt}/3）：{error}", flush=True)
                if attempt == 3:
                    raise
        temporary.replace(package)
    destination = prefix / "cuda-compat-13-0"
    run(["dpkg-deb", "--extract", package, destination])
    run([sys.executable, "-m", "pip", "install", "uv==0.9.18"])
    run([
        sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable,
        "--torch-backend=cu130", "-r", ROOT / "requirements.vllm-cu130.txt",
    ])
    run([sys.executable, "-m", "pip", "check"])
    env = runtime_env(prefix)
    write_launchers(prefix, env)
    run([sys.executable, __file__, "verify"], env=env)
    manifest = {
        "driver": "570", "gpu_names": gpu_names, "compat_url": COMPAT_URL,
        "compat_sha256": COMPAT_SHA256, "python": sys.executable,
        "vllm": "0.31.0", "torch": "2.13.0+cu130",
        "model": os.environ.get("SA_VLLM_SMOKE_MODEL", ""),
        "model_verified": False,
    }
    # Reset status before every model test, including when rerunning an existing environment.
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    model = manifest["model"]
    if model:
        run([sys.executable, __file__, "smoke"], env=env)
        manifest["model_verified"] = True
    manifest["status"] = "model_verified" if model else "environment_verified"
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (prefix / "sa-vllm-installed.txt").write_text(freeze, encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n环境和 GPU 检查已通过；模型生成验证：{'通过' if model else '未执行'}")
    print(f"conda activate {os.environ['SA_VLLM_CONDA_ENV']}")
    print(f"export SA_VLLM_BIN={shlex.quote(str(prefix / 'bin/sa-vllm'))}")
    print(f"冻结依赖：{prefix / 'sa-vllm-installed.txt'}")
    print("当前终端如已激活同名环境，请先 conda deactivate，再 conda activate 使新 hook 生效。")


def verify():
    import torch
    import triton
    import triton.language as tl
    import vllm
    from vllm.model_executor.models import ModelRegistry

    cuda = ctypes.CDLL("libcuda.so.1")
    code = cuda.cuInit(0)
    if code:
        raise RuntimeError(f"cuInit 错误码 {code}；803=驱动库不匹配，804=前向兼容不受支持")
    version = ctypes.c_int()
    if cuda.cuDriverGetVersion(ctypes.byref(version)) or version.value < 13000:
        raise RuntimeError(f"没有加载 CUDA 13.0 兼容库：{version.value}")
    if vllm.__version__ != "0.31.0" or torch.__version__ != "2.13.0+cu130":
        raise RuntimeError(f"依赖版本不匹配：vllm={vllm.__version__}, torch={torch.__version__}")
    if torch.version.cuda != "13.0" or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA 构建或 GPU 初始化异常：{torch.version.cuda}")
    gpu_name = torch.cuda.get_device_name(0)
    if "A800" not in gpu_name:
        raise RuntimeError(f"当前可见 GPU 不是 A800：{gpu_name}")
    a = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(a @ a, torch.full_like(a, 128))

    @triton.jit
    def add_one(x, y, count: tl.constexpr, block: tl.constexpr):
        indices = tl.program_id(0) * block + tl.arange(0, block)
        value = tl.load(x + indices, indices < count, other=0)
        tl.store(y + indices, value + 1, indices < count)

    x = torch.arange(256, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    add_one[(1,)](x, y, 256, 256)
    torch.testing.assert_close(y, x + 1)
    architectures = ModelRegistry.get_supported_archs()
    required = {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}
    if not required.issubset(architectures):
        raise RuntimeError(f"缺少模型架构：{required - set(architectures)}")
    torch.cuda.synchronize()
    print(json.dumps({
        "GPU": gpu_name, "vllm": vllm.__version__, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "cuda_driver_api": version.value,
        "triton": triton.__version__, "architectures": sorted(required),
        "matmul_and_triton": "passed",
    }, ensure_ascii=False, indent=2))


def smoke():
    from vllm import LLM, SamplingParams
    model = os.environ["SA_VLLM_SMOKE_MODEL"]
    max_len = int(os.environ["SA_VLLM_SMOKE_MAX_LEN"])
    utilization = float(os.environ["SA_VLLM_SMOKE_GPU_UTIL"])
    if max_len < 256 or not 0 < utilization < 1:
        raise ValueError("SMOKE_MAX_LEN 必须 >=256，SMOKE_GPU_UTIL 必须在 (0,1) 内")
    # Exercise the default graph/JIT path instead of hiding failures behind enforce_eager.
    llm = LLM(model=model, dtype="bfloat16", tensor_parallel_size=1,
              max_model_len=max_len, gpu_memory_utilization=utilization,
              max_num_seqs=1, seed=0)
    results = llm.generate(["The capital of France is"],
                           SamplingParams(temperature=0, max_tokens=32))
    if not results or not results[0].outputs or not results[0].outputs[0].token_ids:
        raise RuntimeError("模型没有生成 token")
    print("Qwen3.5 模型加载及生成验证通过：", repr(results[0].outputs[0].text))


if __name__ == "__main__":
    actions = {"install": install, "verify": verify, "smoke": smoke}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        raise SystemExit("Usage: 01_setup_vllm_conda.py install|verify|smoke")
    actions[sys.argv[1]]()
