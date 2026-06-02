# Vendored Kronos model package

Source: https://github.com/shiyu-coder/Kronos (MIT License)
Vendored files: `model/{__init__.py,kronos.py,module.py}` — only the inference
stack (KronosTokenizer / Kronos / KronosPredictor). No finetune/webui code.

Used by `tools/feature_diagnostics/kronos_forecast_ic.py` for the offline
forecast-as-feature IC/MI gate (campaign exp/btc1m-kronos_forecast).

Weights pulled from HuggingFace at runtime (NeoQuasar/Kronos-*).
