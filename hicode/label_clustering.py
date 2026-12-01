"""Step 2: hierarchical clustering of generated labels into themes."""
from __future__ import annotations

import json
import os
import re
import uuid
import warnings

from tqdm.auto import tqdm

from .label_generation import load_generation_output
from .llm import as_llm, parse_json
from .prompts import make_clustering_prompt  # noqa: F401  (originally defined in this module)


# Clustering returns a JSON object covering up to ~100 labels; explicit LLM/config max_tokens overrides this.
CLUSTERING_MAX_TOKENS = 8192


def process_labels(data) -> list:
    """Unique labels of a generation result, in a deterministic order."""
    labels = set()
    for doc in data.values():
        for seg in doc["LLM_Annotation"]:
            labels.update(seg["label"])
    return sorted(labels)


def _run_batch(llm, system_prompt, user_input, temperature=0, retries=1):
    """Cluster one batch of labels; returns ``{}`` (with a warning) if the output is never valid JSON."""
    for _ in range(retries + 1):
        out = parse_json(llm.chat(system_prompt, user_input, json_mode=True, temperature=temperature,
                                max_tokens=CLUSTERING_MAX_TOKENS))
        if out:
            return {k: (v if isinstance(v, list) else [v]) for k, v in out.items()}
    warnings.warn("Could not parse clustering output for a batch; its labels are dropped from this iteration.")
    return {}


def cluster_labels_gpt(generation_result, system_prompt, config, save_intermediate=True,
                       gen_result_id=None, max_n_iter=3, *, batch_size=100, retries=1, progress=True):
    """Iteratively cluster generated labels into themes (works with any provider).

    Args:
        generation_result: output of ``generate_labels`` or a path to its JSON file.
        system_prompt: see ``make_clustering_prompt``.
        config: the config dict (``cluster_model_name``, ``cluster_output_dir``, optional ``max_n_iter``,
            ``provider``/``backend``, ``base_url``, ``api_key``, ``max_tokens``), or an ``LLM`` / model name
            (then nothing is saved unless ``config`` is a dict with ``cluster_output_dir``).
        save_intermediate: write ``<cluster_output_dir>/clustering_<id>/cluster_iter_<i>.json`` per iteration.
        gen_result_id: id used in the output folder name (a new uuid if omitted).

    Returns:
        One ``{theme: [member labels]}`` dict per iteration; ``result[-1]`` holds the final themes.
    """
    if isinstance(generation_result, (str, os.PathLike)):
        generation_result = load_generation_output(generation_result)
    llm = as_llm(config, "clustering")
    cfg = config if isinstance(config, dict) else {}
    max_n_iter = cfg.get("max_n_iter", max_n_iter)
    save_dir = cfg.get("cluster_output_dir") if save_intermediate else None
    temperature = llm.temperature if llm.temperature is not None else 0
    if gen_result_id is None:
        if save_dir:
            print("The output id of label generation is not provided. The clustering output will use a new uuid.")
        output_id = uuid.uuid1()
    else:
        output_id = gen_result_id

    labels_to_cluster = process_labels(generation_result)
    cluster_list = []
    for i in range(max_n_iter):
        n_batch = -(-len(labels_to_cluster) // batch_size)
        cluster = {}
        for b in tqdm(range(n_batch), disable=not progress, desc=f"Clustering iteration {i} ({n_batch} batches)"):
            user_input = str(labels_to_cluster[b * batch_size:(b + 1) * batch_size])
            for theme, members in _run_batch(llm, system_prompt, user_input, temperature, retries).items():
                cluster.setdefault(theme, []).extend(members)
        labels_to_cluster = list(cluster.keys())
        cluster_list.append(cluster)
        if save_dir:
            save_iteration(cluster_result=cluster, n_iter=i, config=cfg, output_id=output_id)
        if n_batch <= 1:
            break
    return cluster_list


def save_iteration(cluster_result, n_iter, config, output_id):
    """Write one iteration to ``<cluster_output_dir>/clustering_<output_id>/cluster_iter_<n_iter>.json``."""
    result_dir = os.path.join(config["cluster_output_dir"], f"clustering_{output_id}")
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, f"cluster_iter_{n_iter}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cluster_result, f, indent=4)
    return path


def load_clusters(clustering_dir) -> list:
    """Load all ``cluster_iter_<i>.json`` in a directory, ordered by iteration."""
    files = []
    for name in os.listdir(clustering_dir):
        m = re.fullmatch(r"cluster_iter_(\d+)\.json", name)
        if m:
            files.append((int(m.group(1)), name))
    out = []
    for _, name in sorted(files):
        with open(os.path.join(clustering_dir, name), "r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out
