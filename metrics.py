"""Deprecated shim: use `from hicode import theme_precision, ...` or `hicode.evaluate`."""
from hicode.metrics import *  # noqa: F401,F403
from hicode.metrics import (get_sim_theme, theme_precision, theme_recall, get_matched_pairs,  # noqa: F401
                            match_pred_to_gold, match_gold_to_pred, get_precision_by_theme,
                            segment_precision, get_recall_by_theme, segment_recall, create_mapping)
