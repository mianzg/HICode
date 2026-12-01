"""Theme- and segment-level evaluation metrics.

Requires ``sentence-transformers`` (imported lazily, only when a metric is computed).
Themes are compared by embedding cosine similarity; pass lowercase themes (see ``hicode.evaluate``).
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache

import numpy as np

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def _embedder(name):
    from sentence_transformers import SentenceTransformer  # noqa: lazy import
    return SentenceTransformer(name)


def get_sim_theme(gold_themes, pred_themes, embedding_model=DEFAULT_EMBEDDING_MODEL):
    """Cosine-similarity matrix of shape (len(gold_themes), len(pred_themes))."""
    if len(gold_themes) == 0 or len(pred_themes) == 0:
        return np.zeros((len(gold_themes), len(pred_themes)))
    model = _embedder(embedding_model)
    gold = model.encode(list(gold_themes), normalize_embeddings=True, convert_to_numpy=True)
    pred = model.encode(list(pred_themes), normalize_embeddings=True, convert_to_numpy=True)
    return gold @ pred.T


def theme_precision(gold_themes, pred_themes, cos_sim_thresh=0.5):
    """Fraction of predicted themes that match at least one gold theme."""
    if len(pred_themes) == 0:
        return 0.0
    sim = get_sim_theme(gold_themes, pred_themes)
    return float((sim >= cos_sim_thresh).any(axis=0).sum()) / len(pred_themes)


def theme_recall(gold_themes, pred_themes, cos_sim_thresh=0.5):
    """Fraction of gold themes that match at least one predicted theme."""
    if len(gold_themes) == 0:
        return 0.0
    sim = get_sim_theme(gold_themes, pred_themes)
    return float((sim >= cos_sim_thresh).any(axis=1).sum()) / len(gold_themes)


def get_matched_pairs(gold_themes, pred_themes, cos_sim_thresh=0.5):
    """List of ``(gold_theme, pred_theme)`` with similarity >= threshold."""
    sim = get_sim_theme(gold_themes, pred_themes)
    return [(gold_themes[g], pred_themes[p]) for g, p in np.argwhere(sim >= cos_sim_thresh)]


def match_pred_to_gold(matched_pairs):
    pred_to_gold = {}
    for gold, pred in matched_pairs:
        pred_to_gold.setdefault(pred, []).append(gold)
    return pred_to_gold


def match_gold_to_pred(matched_pairs):
    gold_to_pred = {}
    for gold, pred in matched_pairs:
        gold_to_pred.setdefault(gold, []).append(pred)
    return gold_to_pred


def get_precision_by_theme(gold_themes, pred_themes, labeled_segments, similarity_threshold=0.5):
    """Per predicted theme: ``{theme: {"tp": int, "total": int}}``.

    ``labeled_segments`` is a generation result whose segments carry ``theme`` (final predicted
    themes) and ``gold_label`` lists, e.g.
    ``{"doc1": {"LLM_Annotation": [{"sentence": "...", "theme": ["a"], "gold_label": ["a"]}]}}``;
    see ``hicode.attach_themes`` / ``hicode.attach_gold``. Only themes matched to some gold theme
    are counted.
    """
    pred_to_gold = match_pred_to_gold(get_matched_pairs(gold_themes, pred_themes, similarity_threshold))
    prec_by_theme = {}
    for doc in labeled_segments.values():
        for segment in doc["LLM_Annotation"]:
            for pred_theme in segment["theme"]:
                if pred_theme in pred_to_gold:
                    stats = prec_by_theme.setdefault(pred_theme, {"tp": 0, "total": 0})
                    stats["total"] += 1
                    if any(g in pred_to_gold[pred_theme] for g in segment["gold_label"]):
                        stats["tp"] += 1
    return prec_by_theme


def segment_precision(prec_by_theme):
    """Segment-count-weighted precision over themes (input is not modified)."""
    total = sum(v["total"] for v in prec_by_theme.values())
    if total == 0:
        return 0.0
    return sum(v["tp"] / v["total"] * (v["total"] / total) for v in prec_by_theme.values())


def get_recall_by_theme(gold_themes, pred_themes, labeled_segments, similarity_threshold=0.5):
    """Per gold theme: ``{theme: {"tp": int, "total": int}}``; see ``get_precision_by_theme``."""
    gold_to_pred = match_gold_to_pred(get_matched_pairs(gold_themes, pred_themes, similarity_threshold))
    recall_by_theme = {}
    for doc in labeled_segments.values():
        for segment in doc["LLM_Annotation"]:
            for gold in segment["gold_label"]:
                if gold in gold_to_pred:
                    stats = recall_by_theme.setdefault(gold, {"tp": 0, "total": 0})
                    stats["total"] += 1
                    if any(p in gold_to_pred[gold] for p in segment["theme"]):
                        stats["tp"] += 1
    return recall_by_theme


def segment_recall(recall_by_theme):
    """Segment-count-weighted recall over gold themes (input is not modified)."""
    total = sum(v["total"] for v in recall_by_theme.values())
    if total == 0:
        return 0.0
    return sum(v["tp"] / v["total"] * (v["total"] / total) for v in recall_by_theme.values())


def create_mapping(clustering_dir, verbose=True):
    """Map every generated label to its final theme (both lowercased).

    Args:
        clustering_dir: a directory of ``cluster_iter_<i>.json``, or the list returned by ``cluster_labels_gpt``.
    Labels that drop out of a later clustering iteration are abandoned (absent from the mapping).
    """
    clusters = clustering_dir
    if isinstance(clusters, (str, os.PathLike)):
        from .label_clustering import load_clusters
        clusters = load_clusters(clusters)
    if not clusters:
        raise ValueError("No clustering iterations found.")
    reverse = [{v.lower(): k.lower() for k, members in c.items() for v in members} for c in clusters]
    label_map = dict(reverse[0])
    if verbose:
        print(f"Number of generated labels: {len(label_map)}")
    abandoned = {}
    for i in range(1, len(reverse)):
        for label in list(label_map):
            theme = label_map[label]
            if theme in reverse[i]:
                label_map[label] = reverse[i][theme]
            else:
                abandoned.setdefault(i, []).append(theme)
                del label_map[label]
        if verbose:
            print(f"Iteration {i}: {len(label_map)} labels left")
    if verbose and abandoned:
        print(f"Abandoned labels during clustering: {abandoned}")
    return label_map
