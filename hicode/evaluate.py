"""Notebook-friendly evaluation glue: attach themes/gold labels to segments and score."""
from __future__ import annotations

import copy

from . import metrics


def _lower_unique(items):
    return list(dict.fromkeys(str(i).lower() for i in items))


def build_label_to_theme(clusters, verbose=True) -> dict:
    """``{generated label (lower): final theme (lower)}`` from ``cluster_labels_gpt`` output or a directory."""
    return metrics.create_mapping(clusters, verbose=verbose)


def final_themes(clusters) -> list:
    """Lowercased, de-duplicated themes of the last clustering iteration."""
    return _lower_unique(clusters[-1].keys())


def attach_themes(gen_result, label_to_theme, inplace=False) -> dict:
    """Add ``segment["theme"]`` (list of final themes; unmapped labels -> "irrelevant")."""
    out = gen_result if inplace else copy.deepcopy(gen_result)
    for doc in out.values():
        for segment in doc["LLM_Annotation"]:
            themes = {label_to_theme.get(l.lower(), "irrelevant") for l in segment["label"]}
            segment["theme"] = sorted(themes)
    return out


def attach_gold(gen_result, label_gold, inplace=False) -> dict:
    """Add ``segment["gold_label"]`` (lowercased list) from ``label_gold[f"{doc_id}_{segment index}"]``.

    Segments are indexed by their position in the doc's ``LLM_Annotation`` list, which matches the
    original segment index only if no segment of that document was dropped as irrelevant (always true
    for one-segment-per-document data, or when generating with ``keep_irrelevant=True``).
    """
    out = gen_result if inplace else copy.deepcopy(gen_result)
    for doc_id, doc in out.items():
        for i, segment in enumerate(doc["LLM_Annotation"]):
            key = f"{doc_id}_{i}"
            if key not in label_gold:
                raise KeyError(f"No gold label for segment '{key}'")
            gold = label_gold[key]
            segment["gold_label"] = _lower_unique([gold] if isinstance(gold, str) else gold)
    return out


def evaluate(gen_result, gold_themes, clusters, label_gold, threshold=0.4, verbose=False) -> dict:
    """Theme- and segment-level precision/recall in one call.

    Args:
        gen_result: output of ``generate_labels``.
        gold_themes: gold theme names (any case).
        clusters: output of ``cluster_labels_gpt`` (list) or a clustering directory.
        label_gold: ``{"<doc_id>_<segment index>": gold label(s)}``.
        threshold: cosine-similarity threshold for matching a predicted to a gold theme.

    Returns:
        dict with ``theme_precision``, ``theme_recall``, ``segment_precision``, ``segment_recall`` and
        ``details`` (per-theme counts, gold/pred theme lists).
    """
    if not isinstance(clusters, (list, tuple)):
        from .label_clustering import load_clusters
        clusters = load_clusters(clusters)
    gold = _lower_unique(gold_themes)
    pred = final_themes(clusters)
    mapping = build_label_to_theme(clusters, verbose=verbose)
    segments = attach_gold(attach_themes(gen_result, mapping), label_gold, inplace=True)
    prec_by_theme = metrics.get_precision_by_theme(gold, pred, segments, threshold)
    recall_by_theme = metrics.get_recall_by_theme(gold, pred, segments, threshold)
    return {
        "theme_precision": metrics.theme_precision(gold, pred, threshold),
        "theme_recall": metrics.theme_recall(gold, pred, threshold),
        "segment_precision": metrics.segment_precision(prec_by_theme),
        "segment_recall": metrics.segment_recall(recall_by_theme),
        "details": {"gold_themes": gold, "pred_themes": pred,
                    "precision_by_theme": prec_by_theme, "recall_by_theme": recall_by_theme},
    }
