"""Resolve the service environment without requiring Conda or a GPU."""

import pytest

from search_comp.experiments import vllm_serve


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("SA_VLLM_BIN", "CONDA_PREFIX", "CONDA_DEFAULT_ENV"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(vllm_serve.shutil, "which", lambda name: None)


@pytest.mark.parametrize("wrapper", [False, True])
def test_active_sa_vllm_environment(tmp_path, monkeypatch, wrapper):
    prefix = tmp_path / "envs" / "sa-vllm"
    (prefix / "bin").mkdir(parents=True)
    binary = prefix / "bin" / "vllm"
    binary.touch()
    if wrapper:
        binary = prefix / "bin" / "sa-vllm"
        binary.touch()
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    assert vllm_serve.resolve_vllm_binary() == binary.resolve()


def test_wrapper_on_path(tmp_path, monkeypatch):
    binary = tmp_path / "sa-vllm"
    binary.touch()
    monkeypatch.setattr(vllm_serve.shutil, "which", lambda name: str(binary) if name == "sa-vllm" else None)
    assert vllm_serve.resolve_vllm_binary() == binary.resolve()


def test_explicit_override_takes_priority(tmp_path, monkeypatch):
    binary = tmp_path / "custom-vllm"
    binary.touch()
    monkeypatch.setenv("SA_VLLM_BIN", str(binary))
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "sa-vllm"))
    assert vllm_serve.resolve_vllm_binary() == binary.resolve()


def test_missing_override_does_not_fall_back(tmp_path, monkeypatch):
    wrapper = tmp_path / "sa-vllm"
    wrapper.touch()
    monkeypatch.setattr(vllm_serve.shutil, "which", lambda name: str(wrapper))
    monkeypatch.setenv("SA_VLLM_BIN", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="missing"):
        vllm_serve.resolve_vllm_binary()


def test_other_environment_and_legacy_venv_are_not_selected(tmp_path, monkeypatch):
    prefix = tmp_path / "training"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "vllm").touch()
    legacy = tmp_path / ".venv-vllm" / "bin"
    legacy.mkdir(parents=True)
    (legacy / "vllm").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    with pytest.raises(FileNotFoundError, match="activate the sa-vllm"):
        vllm_serve.resolve_vllm_binary()
