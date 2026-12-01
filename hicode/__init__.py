"""HICode: Hierarchical Inductive Coding with LLMs.

    from hicode import LLM, generate_labels, cluster_labels_gpt, make_generation_prompt, make_clustering_prompt
"""
from .llm import LLM, as_llm, parse_json
from .prompts import make_generation_prompt, make_clustering_prompt, DATASET_GOALS
from .label_generation import (generate_labels, generate_labels_gpt, save_generation_output,
                               load_generation_output, clean_label)
from .label_clustering import cluster_labels_gpt, save_iteration, load_clusters, process_labels
from .evaluate import build_label_to_theme, final_themes, attach_themes, attach_gold, evaluate
from .metrics import (theme_precision, theme_recall, get_precision_by_theme, get_recall_by_theme,
                      segment_precision, segment_recall, create_mapping)

__version__ = "0.1.0"
__all__ = [n for n in dir() if not n.startswith("_")]
