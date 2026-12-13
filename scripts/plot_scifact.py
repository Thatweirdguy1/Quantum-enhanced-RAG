"""Plot measured SciFact retrieval and paired fidelity effects from a run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "bm25": "BM25",
    "dense-cosine": "BGE-M3 cosine",
    "hybrid-rrf": "Hybrid RRF",
    "weighted-classical": "Weighted BM25 + cosine",
    "global-zero": "Global zero phase",
    "block-zero": "Block zero phase",
    "block-phase": "Trained block phases",
    "cross-encoder": "MiniLM cross-encoder",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    run = json.loads(args.summary.read_text(encoding="utf8"))

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (scores, effects) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    fig.suptitle(f"SciFact retrieval | {run['n_queries']} held-out queries",
                 x=0.5, fontweight="bold", fontsize=15)
    ranked = sorted(run["results"].items(), key=lambda pair: pair[1]["ndcg@10"])
    names = [LABELS[name] for name, _ in ranked]
    values = [row["ndcg@10"] for _, row in ranked]
    bars = scores.barh(names, values, color="#315c86")
    scores.bar_label(bars, fmt="%.3f", padding=3)
    scores.set(xlim=(0, 1), xlabel="Mean nDCG@10", title="Retrieval effectiveness")

    effects.axvline(0, color="#667085", linewidth=1, linestyle="--")
    for label, metrics in run["paired_vs_weighted_classical"].items():
        row = metrics["ndcg@10"]
        delta = row["delta"]
        lower, upper = row["ci95"]
        name = LABELS[label]
        effects.plot([lower, upper], [name, name], color="#964521", linewidth=1.8)
        effects.scatter(delta, name, color="#964521", zorder=3)
    effects.set(xlabel="Mean nDCG@10 difference", title="Compared with weighted BM25 + cosine")
    effects.set_title("Compared with weighted BM25 + cosine\n95% paired bootstrap intervals",
                      fontsize=10)
    effects.invert_yaxis()
    for suffix in ("pdf", "png"):
        fig.savefig(args.summary.with_name(f"scifact-retrieval.{suffix}"), dpi=180)


if __name__ == "__main__":
    main()
