"""TW daily "strong move" tail selector over a multi-day holding window.

Campaign: autoresearch/tw_stock_strong_move/. All offline, no RL, no GPU.
Reuses the tw_xsec instruments (dual-track panels, exec cache, aprime pool,
folds protocol); adds the holding-period axis the closed campaign never had.
"""
