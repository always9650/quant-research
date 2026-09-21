"""跨機結果的可比性把關。

為什麼需要這一層
----------------
``SPEC_VERSION`` 只保證「規格檔沒被改過」，**不保證量到的是同一件事**。合成資料集的
欄位是向 processor 動態索取的，因此同一版規格在不同分支上會產生不同寬度的 observation
——實測 ``main`` 與 ``tooling/device-bench`` 的特徵數為 v1: 60 vs 55、v2: 74 vs 78、
v3: 103 vs 94，**連 V1 都不一致**（V1 檔案本身相同，但它依賴的 core 特徵模組被改過）。

observation 寬度會改變網路輸入維度，進而改變 fps。若這種結果被靜默併入對照表，會產生
看似合理、實則不可比的數字——而這張表的用途是**數年後的採購決策**，那時已經沒有人記得
哪份結果是在哪個特徵集下量的。

因此本模組把「決定量測對象」的欄位抽成一把鑰匙，任一不符即拒絕彙整並指名差異來源。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

SHAPE_FIELDS: Tuple[str, ...] = (
    "spec_version",
    "synth_seed",
    "processor_version",
    "n_bars",
    "n_features",
    "n_columns",
)
"""決定「量到的是不是同一件事」的欄位。任一不同即不可比。"""

_L3_MODE_FULL = "full"
_L3_MODE_QUICK = "quick"
_L3_MODE_SKIPPED = "skipped"


def _tag_of(payload: Dict[str, object]) -> str:
    fingerprint = payload.get("fingerprint", {})
    if isinstance(fingerprint, dict):
        return str(fingerprint.get("tag") or "<unknown>")
    return "<unknown>"


def shape_key(payload: Dict[str, object]) -> Dict[str, object]:
    """抽出決定量測對象的欄位。

    優先取 ``dataset``（合成資料集實際落盤時記下的 manifest），因為那才是真正塑造
    observation 的來源；``spec`` 僅作為缺欄時的後備。
    """
    dataset = payload.get("dataset", {})
    spec_block = payload.get("spec", {})
    dataset = dataset if isinstance(dataset, dict) else {}
    spec_block = spec_block if isinstance(spec_block, dict) else {}

    return {
        field: dataset.get(field, spec_block.get(field))
        for field in SHAPE_FIELDS
    }


def l3_mode(payload: Dict[str, object]) -> str:
    """回傳 L3/L4 的量測模式：``full`` / ``quick`` / ``skipped``。

    ``skipped``（只跑 L1+L2）與任何模式相容——它不貢獻 L3/L4 欄位，不會造成誤比。
    但 ``quick`` 與 ``full`` 不可混用：實測同一台機器兩種長度會給出不同的並行峰值
    （短跑高估），混在同一張表會讓派工決策建立在錯誤的 N 上。
    """
    l3 = payload.get("l3_train")
    if not isinstance(l3, dict) or not l3.get("cells"):
        return _L3_MODE_SKIPPED
    return _L3_MODE_QUICK if l3.get("quick") else _L3_MODE_FULL


def _format_mismatch(
    field: str, values_by_tag: Dict[str, object],
) -> str:
    grouped: Dict[str, List[str]] = {}
    for tag, value in sorted(values_by_tag.items()):
        grouped.setdefault(repr(value), []).append(tag)
    parts = [f"{value} ← {', '.join(tags)}" for value, tags in sorted(grouped.items())]
    return f"  {field}: " + " / ".join(parts)


def assert_comparable(payloads: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """確認所有結果量的是同一件事，回傳共用的 shape key。

    Raises
    ------
    ValueError
        任一 shape 欄位或 L3 模式不一致時，訊息會逐欄列出差異與對應的機器 tag，
        讓使用者能直接判斷是哪一台需要重跑。
    """
    if not payloads:
        raise ValueError("沒有可彙整的結果。")

    keys = {_tag_of(payload): shape_key(payload) for payload in payloads}
    mismatches: List[str] = []
    for field in SHAPE_FIELDS:
        values_by_tag = {tag: key[field] for tag, key in keys.items()}
        if len(set(map(repr, values_by_tag.values()))) > 1:
            mismatches.append(_format_mismatch(field, values_by_tag))

    if mismatches:
        raise ValueError(
            "結果不可比——以下欄位在各機之間不一致：\n"
            + "\n".join(mismatches)
            + "\n\n這些欄位決定 observation 寬度與網路輸入維度，不同即代表量到的不是"
            "同一件事。常見原因：某台機器在特徵集不同的分支上執行（實測 main 與 "
            "tooling/device-bench 的 processor 特徵數全數不同）。請讓所有機器在同一條"
            "分支、同一版規格下重跑。"
        )

    modes = {
        tag: l3_mode(payload)
        for tag, payload in ((_tag_of(p), p) for p in payloads)
    }
    measured = {tag: mode for tag, mode in modes.items() if mode != _L3_MODE_SKIPPED}
    if len(set(measured.values())) > 1:
        raise ValueError(
            "結果不可比——L3/L4 量測模式不一致：\n"
            + _format_mismatch("l3_mode", dict(measured))
            + "\n\n--quick 會高估並行度上限（資源競爭要跑一陣子才浮現），"
            "與完整模式混在同一張表會讓派工決策建立在錯誤的 N 上。"
            "請以同一種模式重跑，決策用途一律使用完整模式。"
        )

    shared = dict(next(iter(keys.values())))
    shared["l3_mode"] = next(iter(measured.values()), _L3_MODE_SKIPPED)
    return shared


def format_shape_key(shared: Dict[str, object]) -> str:
    """把共用 shape key 排成報告開頭的一行行說明。

    寫進對照表是刻意的：數年後回看時，這張表本身就要能自證它比較的是什麼。
    """
    labels = {
        "spec_version": "規格版本",
        "synth_seed": "合成資料 seed",
        "processor_version": "processor 版本",
        "n_bars": "資料列數",
        "n_features": "特徵數",
        "n_columns": "總欄位數",
        "l3_mode": "L3/L4 模式",
    }
    lines = [
        f"- {labels.get(field, field)}：`{shared.get(field)}`"
        for field in (*SHAPE_FIELDS, "l3_mode")
        if shared.get(field) is not None
    ]
    return "\n".join(lines)
