# principles/ — 研究組織的共同事實（角色無關）

> 2026-09-21 組織改版。`_common.md` 仍是**研究執行者**（RLHF_Quant agent）的完整操作規範；
> `principles/` 是所有角色都得遵守、但**不含 gate/kill 操作細節**的事實層——HypothesisLead 與 Librarian 只讀這裡，不讀 `_common.md`。
> 兩者衝突時以 `principles/` 為準，並開 issue 修 `_common.md`。

## 誰讀什麼

| 角色（編排平台 agent / role 檔） | 必讀 | 不讀 |
|---|---|---|
| HypothesisLead | `principles/*`、`lessons.yaml`、`observations/`、`GLOSSARY.md` | `_common.md`、`program.md`、任何 playbook |
| RLHF_Quant（執行者） | `principles/*` + `_common.md` + 對應 playbook + 一個 `roles/<role>.md` | 其他 role 檔 |
| ResearchReviewer | `principles/evidence_rules.md`、`platform_version.md`、被審 campaign 的四層文件 | playbook |
| Librarian | `principles/*`、`schemas/*`、全部 `campaign.yaml` | playbook |

## 檔案

| 檔案 | 內容 |
|---|---|
| [evidence_rules.md](evidence_rules.md) | 什麼算證據：預註冊、null 類型、noise floor、探索／確認兩道、**GateFail 修理必要性硬規則** |
| [cost_model.md](cost_model.md) | 成本模型與 break-even 篩子 W* = 2c/(μ−h)；BTC 與台股的成本檔；**P-ECON-01** 預註冊條款（新提案先報 (μ, c, h, W) 過不等式） |
| [data_contracts.md](data_contracts.md) | dev / frozen 邊界、fold 定義、快取正本與 MANIFEST、單一寫入者 |
| [platform_version.md](platform_version.md) | `PLATFORM_VERSION` / CHANGELOG / `instrument_fixes.yaml`；lesson 與儀器的對應 |
| [../schemas/](../schemas/) | `campaign.yaml`、T0 紀錄、`lessons.yaml` 的欄位定義 |
| [../GLOSSARY.md](../GLOSSARY.md) | 代號字典；T1 簡報裡任何代號首次出現必須連到這裡 |
| [../roles/](../roles/) | 執行者的四個 role 檔（研究工程師 / 微觀結構 / Regime / 組合） |
| [../observations/](../observations/) | 使用者觀察卡（HypothesisLead 通道 A 的來源） |

## 三個不變式

1. **角色 = 成功定義 × 允許讀的檔案。** 換人格不是換一句話，是換讀取範圍。
2. **對話不是狀態。** issue 留言、`campaign.yaml`、job card、`lessons.yaml` 才是。
3. **判準凍結後只有儀器可以改。** 改判準讓結果 PASS 一律 Reject（[evidence_rules.md](evidence_rules.md) §4）。
