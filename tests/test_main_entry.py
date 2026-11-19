"""`main.py` 進入點：`--help` 不載入訓練依賴、設定檔路徑不依賴目前工作目錄。

鎖住 README「Running the platform」的用法：`python main.py --help` 在只有參數解析器的
環境就能跑；從任何目錄執行都找得到 `modules/Fit_Model.yaml`。
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import main

REPO_ROOT = Path(__file__).resolve().parents[1]
HEAVY_MODULES = ("torch", "stable_baselines3", "sb3_contrib", "sqlalchemy", "dotenv", "pandas")

_PROBE = (
    "import runpy, sys\n"
    "sys.argv = ['main.py', '--help']\n"
    "try:\n"
    "    runpy.run_path(sys.argv_path, run_name='__main__')\n"
    "except SystemExit as e:\n"
    "    assert e.code in (0, None), e.code\n"
    "print('HEAVY=' + ','.join(m for m in {mods!r} if m in sys.modules))\n"
)


def test_help_does_not_import_training_stack(tmp_path):
    """--help 從別的目錄執行也成功，且不 import torch／SB3／DB 驅動／dotenv。"""
    code = _PROBE.format(mods=HEAVY_MODULES).replace(
        "sys.argv_path", repr(str(REPO_ROOT / "main.py")))
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "usage: main.py" in proc.stdout
    assert proc.stdout.strip().splitlines()[-1] == "HEAVY="  # no heavy module imported


def test_fit_model_config_resolves_from_any_cwd(tmp_path, monkeypatch):
    """Fit_Model.yaml 以 main.py 所在目錄定位，不受 cwd 影響。"""
    monkeypatch.chdir(tmp_path)
    assert main._load_config(SimpleNamespace(fit_model="BTCUSDT"))["Design_for"] == "BTCUSDT"
    with pytest.raises(ValueError, match="找不到"):
        main._load_config(SimpleNamespace(fit_model="NO_SUCH_MODEL"))


def test_unknown_mode_rejected_before_loading_stack():
    """未知模式在載入訓練依賴與資料之前就 raise。"""
    with pytest.raises(ValueError, match="不支援的模式"):
        main._resolve_runner("deploy")


@pytest.mark.parametrize("mode", main.MODES)
def test_each_mode_resolves_to_runner(mode):
    """四個模式各自對應 modules.train.run_<mode>。"""
    from modules import train
    assert main._resolve_runner(mode) is getattr(train, f"run_{mode}")
