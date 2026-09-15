"""well_sat1 smoke — synthetic-path checks of the overlay state machines, legs and the FFT shift null."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.well_gen.wsat1_common import overlay_pb, overlay_bo, legs, shift_gross_all   # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def main():
    # path: 0,1,2,3,2,1,0,1,2,3,4,5 (thr = 1.5)  -> PB: dd episode starts at j=3 (new high 3), dd hits 2 at j=5 -> on j=5,6,7,8; new high at j=9 (y=3>3? equal -> dd=0) -> off from j=9
    y = np.array([0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 4, 5], dtype=float)[None, :]
    thr = np.array([1.5])
    A = overlay_pb(y, thr)[0]
    check("PB on only after dd>=thr and until new high", A.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    # BO: run-up from ref_min(0) >= 1.5 at j=2 -> on; trailing max 3 at j=3; stop when 3 - y >= 1.5 -> j=5 (y=1) -> off, ref=1;
    # run-up from 1: y=0 lowers ref to 0; y=2 at j=8 -> 2-0>=1.5 -> on; stays on (no 1.5 drawdown); last bar forced 0
    B = overlay_bo(y, thr)[0]
    check("BO trigger/trailing-stop/re-trigger", B.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0])
    check("legs counts entries + exits", legs(A[None, :])[0] == 2 and legs(B[None, :])[0] == 4)
    # FFT shift null equals direct circular dot for random data
    rng = np.random.default_rng(0)
    R = rng.normal(size=(3, 17)); Am = (rng.random(size=(3, 17)) > 0.6).astype(float)
    G = shift_gross_all(Am, R)
    direct = np.array([[np.dot(R[i], np.roll(Am[i], s)) for s in range(17)] for i in range(3)])
    check("FFT circular cross-correlation == direct roll", np.allclose(G, direct))
    check("shift 0 == actual overlay P&L", np.allclose(G[:, 0], (Am * R).sum(axis=1)))
    print("all smoke checks passed")


if __name__ == "__main__":
    main()
