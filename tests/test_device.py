"""`modules/device.py`：cuda → mps → cpu，指定的後端不存在就報錯；`modules/train.py` 只經它選 device。"""
import re
from pathlib import Path

import pytest
import torch

from modules import device as dev
from tools.device_bench import runner

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def backends(monkeypatch):
    def set_available(cuda: bool, mps: bool) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    return set_available


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda"),    # CUDA wins over MPS
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_auto_order(backends, cuda, mps, expected):
    backends(cuda, mps)
    assert dev.select_device() == torch.device(expected)
    assert dev.select_device("auto") == torch.device(expected)


@pytest.mark.parametrize("name", ["cuda", "mps", "cpu"])
def test_explicit_choice_is_honoured(backends, name):
    backends(True, True)
    assert dev.select_device(name) == torch.device(name)


def test_cpu_is_always_available(backends):
    backends(False, False)
    assert dev.select_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize("name", ["cuda", "mps"])
def test_unavailable_explicit_choice_raises(backends, name):
    backends(False, False)
    with pytest.raises(RuntimeError, match=f"run.device={name}"):
        dev.select_device(name)


def test_unknown_choice_raises():
    with pytest.raises(ValueError, match="run.device"):
        dev.select_device("tpu")


def test_missing_mps_backend_attribute(monkeypatch):
    """舊版 torch 沒有 torch.backends.mps：當成不可用，不炸。"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delattr(torch.backends, "mps")
    assert dev.select_device() == torch.device("cpu")


def test_train_has_no_other_device_rule():
    """train.py 的兩處（建模型、載入模型）都經 select_device，不再各自判 cuda／cpu。"""
    src = (REPO / "modules" / "train.py").read_text(encoding="utf-8")
    assert "torch.cuda.is_available" not in src
    assert len(re.findall(r"select_device\((self\.)?hp\.device\)", src)) == 2


def test_device_bench_cpu_cells_force_cpu_device():
    """CUDA_VISIBLE_DEVICES 關不掉 MPS：CPU 對照組要明寫 --run.device cpu。"""
    assert runner.device_args(True) == ["--run.device", "cpu"]
    assert runner.device_args(False) == []
