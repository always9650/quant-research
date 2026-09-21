"""tw_stock_tristate campaign tools (design.md §6).

Phase 0 data-layer verification (d00x_*.py) and, later, the M0 / A1–A4 arms.
Every tool here inherits the tw_xsec / tw_strong_move plumbing: 1min-track
pre-close from `Datas/tw_min_close_panel.pkl`, `ts::time` windows, same-track
ratios, aprime pool = `pool_mask(p, ex, "aprime")`.
"""
