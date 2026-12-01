"""Prompt builders."""

DATASET_GOALS = {
    "mediacorpus": "understanding if there exists a generalizable framing dimension to influence us with decisions on policy issues.",
    "astrobot": "understanding the query type to the literature search bot from the astronomy scientists.",
    "emotions": "understanding the specific research motivations of the given paper about emotion recognition.",
    "values": "identifying the values of this machine learning research.",
    "salescontest": "identify what specific types of sales strategies or techniques used to drive Opioid sales.",
}


def make_generation_prompt(background: str, coding_goal: str) -> str:
    """System prompt for label generation (inductive coding of each segment)."""
    return f"""
{background}

We are using the queries to this bot to conduct INDUCTIVE Coding. The labeling aims to {coding_goal}

Instruction:
- Label the input only when it is HIGHLY RELEVANT and USEFUL for {coding_goal}.
- Then, define the phrase of the label. The label description should be observational, concise and clear.
- ONLY output the label and DO NOT output any explanation.

Format:
- Define the label using the format "LABEL: [The phrase of the label]".
- If there are multiple labels, each label is a new line.
- If the input is irrelevant, use "LABEL: [Irrelevant]".
"""


def make_clustering_prompt(goal=None, dataset=None) -> str:
    """System prompt for label clustering. An explicit ``goal`` wins over ``dataset``."""
    if goal is None:
        if dataset is None:
            raise ValueError("Provide `goal` (the goal of inductive coding) or a known `dataset`.")
        if dataset not in DATASET_GOALS:
            raise ValueError(f"Unknown dataset: {dataset}. Known: {sorted(DATASET_GOALS)}; or pass goal=.")
        goal = DATASET_GOALS[dataset]
    return f"""
    Synthesize the entire list of labels by clustering similar labels that are inductively labeled.
    The clustering is to finalize MEANINGFUL and INSIGHTFUL THEMES for {goal}
    Output in json format where the key is the cluster, and the value is the list of input labels in that cluster.
    For each cluster, the value should only take labels from the user input.
    ONLY output the JSON object, and do not add any other text.
    """
