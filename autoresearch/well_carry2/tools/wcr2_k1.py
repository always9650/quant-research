"""well_carry2 K1 — exchange-credit haircut veto, computed first (design.md 6.3).

The cheapest possible one-vote veto: it needs no new backtest at all, only the parent's Stage 0 cells.
Model an exchange credit / withdrawal-freeze event as "once a year, the whole deployed inventory takes
an h haircut" and report the break-even h*, i.e. the haircut that zeroes the annualised carry:

    h* = annualised / mean occupancy          (spot-notional basis)
    h*/2                                      (fully collateralised: capital is 2x notional)

Kill if h* falls below the frozen reference h_ref = 6.25%/yr (p = 1/8 per year x LGD 50%).

Writes reports/wcr2_k1_haircut.{md,tsv}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wcr2_common import H_REF, REP, ROOT, breakeven_haircut, md  # noqa: E402

PARENT_CELLS = ROOT / "autoresearch" / "well_carry1" / "reports" / "wcr1_p2_cells.tsv"
ARMS = ["B1_tau1.5", "B1_tau3", "B1_tau5", "B0"]


def main() -> int:
    REP.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(PARENT_CELLS, sep="\t").set_index("arm")
    rows = []
    for arm in ARMS:
        r = cells.loc[arm]
        h_not, h_cap = breakeven_haircut(float(r.ann_pct), float(r.inpos))
        rows.append(dict(arm=arm, ann_pct=float(r.ann_pct), inpos=float(r.inpos),
                         h_star_notional_pct=h_not * 100, h_star_capital_pct=h_cap * 100,
                         h_ref_pct=H_REF * 100, margin_x=h_cap / H_REF,
                         kill=bool(h_cap < H_REF)))
        print(f"{arm:12s} ann {r.ann_pct:+6.2f}% inpos {r.inpos:.4f} -> h* {h_not*100:5.1f}% (notional) "
              f"{h_cap*100:5.1f}% (capital x2) vs h_ref {H_REF*100:.2f}% => {'KILL' if rows[-1]['kill'] else 'survives'} "
              f"({h_cap/H_REF:.1f}x)", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(REP / "wcr2_k1_haircut.tsv", sep="\t", index=False, float_format="%.4f")
    # K1 is a veto on the CANDIDATE (the parent's selective arm the card builds on). B0 is a reference
    # arm and is reported, not voted on -- its failure is a reading in its own right, not a kill.
    main_row = D[D.arm == "B1_tau1.5"].iloc[0]
    fired = bool(main_row.kill)
    b0 = D[D.arm == "B0"].iloc[0]
    lines = [
        "# well_carry2 K1 — 交易所信用／提領凍結 haircut（一票否決，先算）",
        "",
        "模型（`design.md` §6.3 凍結）：每年一次、**全部在倉庫存**被 haircut h。break-even "
        "`h* = 年化 ÷ 平均在倉比`（現貨名目基底）；滿額抵押時資本 ×2、同一筆 haircut 打在兩倍資本上，故 `h*/2`。",
        f"參照 **h_ref = {H_REF*100:.2f}%/yr**（p = 1/8 年一次 FTX 級事件 × LGD 50%）。",
        "",
        "> **比較基底 = 資本（`h*/2`），不是名目。** `design.md` §6.3 同時給出兩個基底但只寫「`h* < h_ref` ⇒ kill」，"
        "未指明拿哪一個比。這裡一律用**資本基底**，因為它較嚴（滿額抵押時同一筆 haircut 打在兩倍資本上）。"
        "本表的 `margin_x` 與 kill 判定皆以此為準；兩個基底下結論相同（B1 系列皆不開火、B0 皆判死），"
        "所以這個選擇不影響裁決，只影響倍數怎麼讀。",
        "",
        "讀數取自 Stage 0 重測後的 parent cells（`well_carry1/reports/wcr1_p2_cells.tsv`，與 closure 逐位相同），"
        "**不需要新回測**——這是本卡最省算力的一步。",
        "",
        md(D[["arm", "ann_pct", "inpos", "h_star_notional_pct", "h_star_capital_pct", "h_ref_pct", "margin_x", "kill"]], nd=2),
        "",
        f"## 裁決：K1 對候選臂（B1 τ=1.5）**{'開火（kill）' if fired else '不開火'}**",
        "",
        f"候選臂 B1 τ=1.5 的 break-even haircut 是 **{main_row.h_star_notional_pct:.1f}%/yr 名目**／"
        f"**{main_row.h_star_capital_pct:.1f}%/yr 資本**，是參照 h_ref 的 **{main_row.margin_x:.1f} 倍**。"
        f"要讓它的年度期望歸零，得每年吃一次「在倉資本被砍 {main_row.h_star_capital_pct:.0f}%」級別的交易所事件。",
        "",
        f"**B0（恆在 carry）反而過不了：h\\* 只有 {b0.h_star_notional_pct:.1f}% 名目／"
        f"{b0.h_star_capital_pct:.1f}% 資本，是 h_ref 的 {b0.margin_x:.1f} 倍——不到 1 就是被吃光。** "
        "B0 是參照臂不是候選，所以不投票，但這個對比本身是本 Phase 最有資訊的一行："
        f"B0 與 B1 τ=1.5 的年化差不多（{b0.ann_pct:+.1f}% vs {main_row.ann_pct:+.1f}%），"
        f"差別全在在倉比（{b0.inpos:.2f} vs {main_row.inpos:.2f}）。"
        "haircut 打在**在倉庫存**上，所以恆在持倉的版本用三倍的信用曝險換同一份收入。"
        "**選擇性在這條 carry 腿上不是為了提高報酬，是為了縮小交易所曝險的分母**——"
        "這也預告了本卡的風險：把絕對門檻換成固定 k 個槽位，等於把「不值得收租時就空手」這個能力交出去。",
        "",
        "**K1 過關不代表 carry 便宜**：h\\* 只說「信用風險吃不掉年化」，沒說年化本身夠大；"
        "而 h\\* 與年化成正比、與在倉比成反比——年化掉一半、在倉比不變，h\\* 也就掉一半。"
        "所以 P1 之後必須用 X1_3 自己的年化與在倉比重算這張表（見 P2）。",
    ]
    if fired:
        lines.append("\n候選臂的年化在單次年度 haircut 之下歸零，整張卡當場結案，不必碰橫斷面。")
    (REP / "wcr2_k1_haircut.md").write_text("\n".join(lines) + "\n")
    print(f"K1 {'FIRED' if fired else 'clear'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
