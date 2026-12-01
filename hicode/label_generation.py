"""Step 1: inductive label generation."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
import warnings

from tqdm.auto import tqdm

from .llm import as_llm

# Labels are short; an explicit LLM(max_tokens=...) / config["max_tokens"] overrides this.
# Keep headroom for reasoning models (o-series, gpt-5, Gemini thinking) that spend output tokens thinking.
GENERATION_MAX_TOKENS = 1024


def clean_label(raw_label: str) -> list:
    labels = raw_label.split("\n")
    labels = [i.replace("LABEL: ", "").replace("[", "").replace("]", "").strip() for i in labels]
    return [l for l in labels if l]


def _doc_id(segment_id: str) -> str:
    # "<doc>_<segment index>" -> "<doc>"; ids without an underscore are their own document
    return "_".join(segment_id.split("_")[:-1]) if "_" in segment_id else segment_id


def _load_checkpoint(path, header):
    done = {}
    if not (path and os.path.exists(path)):
        return done
    with open(path, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    if lines:
        if lines[0].get("model") != header["model"] or lines[0].get("prompt_hash") != header["prompt_hash"]:
            raise ValueError(f"Checkpoint {path} was created with a different model or prompt. "
                             "Delete it or use another checkpoint_path.")
        done = {l["segment_id"]: l["raw"] for l in lines[1:]}
    return done


def generate_labels(data_processed, system_prompt, config, *, keep_irrelevant=False, retries=2,
                    on_error="raise", checkpoint_path=None, progress=True):
    """Generate open-coding labels for each text.

    Args:
        data_processed: ``{segment_id: text}``; ``segment_id`` is ``"<doc_id>_<segment index>"``.
        system_prompt: see ``make_generation_prompt``.
        config: the config dict (``model_name`` plus optional ``provider``/``backend``, ``base_url``,
            ``api_key``, ``temperature``, ``max_tokens``), or an ``LLM``, or a model-name string.
        keep_irrelevant: keep segments the model labelled "Irrelevant" (dropped by default).
        retries: extra attempts per segment after an API error (exponential backoff).
        on_error: "raise" or "skip" a segment that still fails after retries.
        checkpoint_path: JSONL file; finished segments are appended and skipped on re-run,
            so an interrupted run can be resumed.

    Returns:
        ``{doc_id: {"LLM_Annotation": [{"sentence": text, "label": [str, ...]}, ...]}}``
    """
    llm = as_llm(config, "generation")
    header = {"model": llm.model,
              "prompt_hash": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]}
    done = _load_checkpoint(checkpoint_path, header)
    ckpt = None
    if checkpoint_path:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
        new = not os.path.exists(checkpoint_path) or os.path.getsize(checkpoint_path) == 0
        ckpt = open(checkpoint_path, "a", encoding="utf-8")
        if new:
            ckpt.write(json.dumps(header) + "\n")

    output, skipped = {}, []
    try:
        for k, text in tqdm(data_processed.items(), total=len(data_processed), disable=not progress, desc="Generating labels"):
            if k in done:
                raw = done[k]
            else:
                raw = None
                for attempt in range(retries + 1):
                    try:
                        raw = llm.chat(system_prompt, text, max_tokens=GENERATION_MAX_TOKENS)
                        break
                    except Exception as e:
                        if attempt == retries:
                            if on_error == "skip":
                                warnings.warn(f"Skipping segment {k}: {e}")
                                skipped.append(k)
                            else:
                                raise
                        else:
                            time.sleep(2 ** attempt)
                if raw is None:
                    continue
                if ckpt:
                    ckpt.write(json.dumps({"segment_id": k, "raw": raw}) + "\n")
                    ckpt.flush()
            if "irrelevant" in raw.lower() and not keep_irrelevant:
                continue
            doc = output.setdefault(_doc_id(k), {})
            doc.setdefault("LLM_Annotation", []).append({"sentence": text, "label": clean_label(raw)})
    finally:
        if ckpt:
            ckpt.close()
    if skipped:
        warnings.warn(f"{len(skipped)} segments were skipped after errors.")
    return output


def save_generation_output(output, output_fpath_dir, output_id=None):
    """Write ``generation_<id>.json`` into ``output_fpath_dir`` and return the id."""
    if output_id is None:
        output_id = uuid.uuid1()
    os.makedirs(output_fpath_dir, exist_ok=True)
    output_fpath = os.path.join(output_fpath_dir, f"generation_{output_id}.json")
    print(f"Saving generation output to {output_fpath}")
    with open(output_fpath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)
    return output_id


def load_generation_output(path_or_dir, output_id=None):
    """Load a generation JSON by file path, or by ``(dir, output_id)``."""
    path = os.path.join(path_or_dir, f"generation_{output_id}.json") if output_id is not None else path_or_dir
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Original name of the OpenAI-only implementation; now works for every provider.
generate_labels_gpt = generate_labels
