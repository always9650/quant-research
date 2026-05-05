"""Layer 1 diagnostic tools for DataProcessor V2 sub-project.

Modules:
  - ic_analyzer:  IC / IR per feature × horizon × split
  - regime_split: IC stratified by per-window MA × ATR regime quadrant
  - info_loss:    clip ratio + raw-vs-normalized mutual information
  - _lib:         shared helpers (data loading, MI, report writers)
"""
