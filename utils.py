"""
utils.py
--------
Common helpers used by training and testing scripts.
"""

import json
import os
import time
from typing import List, Dict, Iterable

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend - works on headless servers
import matplotlib.pyplot as plt

from config import cfg


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
class JsonlLogger:
    """Append-only JSON-lines logger."""
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Truncate previous runs to avoid mixing
        open(path, "w").close()

    def log(self, row: Dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def read(self) -> List[Dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------------
# Training-curve plot (paper Fig.7)
# ---------------------------------------------------------------------
def plot_training_curves(jsonl_paths: Dict[str, str],
                         save_path: str,
                         window: int = cfg.SCORE_WINDOW) -> None:
    """
    Overlay running-mean reward curves for several runs.

    `jsonl_paths` :   {"DQN+CNN":  "logs/dqn.jsonl",
                       "DQN+CNN+Trans": "logs/dtqn.jsonl"}
    """
    plt.figure(figsize=(8, 5))
    for label, path in jsonl_paths.items():
        rows = JsonlLogger(path).read() if os.path.exists(path) else []
        if not rows:
            continue
        rewards = np.array([r["reward"] for r in rows], dtype=np.float32)
        # Running mean
        if len(rewards) >= window:
            kernel  = np.ones(window) / window
            running = np.convolve(rewards, kernel, mode="valid")
            xs = np.arange(window - 1, len(rewards))
        else:
            running = rewards
            xs      = np.arange(len(rewards))
        plt.plot(xs, running, label=label, linewidth=2)

    plt.title(f"Running average of previous {window} scores")
    plt.xlabel("Episode")
    plt.ylabel("Average reward")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------
# Travel-delay / collision bar-plot (paper Fig.9)
# ---------------------------------------------------------------------
def plot_metric_comparison(densities: List[str],
                            results_per_model: Dict[str, Dict[str, List[float]]],
                            metric_name: str,
                            intersection_id: int,
                            save_path: str,
                            ylabel: str) -> None:
    """
    Plot mean+/-std for a metric across density levels.

    results_per_model[model_name] = {"mean": [...], "std": [...]}
    """
    plt.figure(figsize=(6, 4.5))
    colors = {"DQN": "tab:green", "DTQN": "tab:red", "DQN+Trans": "tab:red"}
    for name, d in results_per_model.items():
        c = colors.get(name, None)
        plt.errorbar(
            range(len(densities)), d["mean"], yerr=d["std"],
            label=name, color=c,
            marker="o", linestyle="--", capsize=4,
        )
    plt.title(f"{metric_name} (Intersection_{intersection_id})")
    plt.xlabel("Number of Test")
    plt.ylabel(ylabel)
    plt.xticks(range(len(densities)), densities, rotation=0)
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------
# Pretty-printing helper
# ---------------------------------------------------------------------
def pretty_seconds(s: float) -> str:
    s = int(s)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def running_mean(arr: Iterable[float], window: int) -> float:
    arr = list(arr)
    if not arr:
        return 0.0
    arr = arr[-window:]
    return float(np.mean(arr))
