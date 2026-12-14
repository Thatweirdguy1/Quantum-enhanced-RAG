"""Verify published run dimensions and independently re-score retrieval metrics."""
from collections import Counter, defaultdict
from itertools import combinations
from math import isclose, log2
from pathlib import Path
from statistics import mean
import json

from qrag.data import load_qrels

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/reproduced"

def read(relative):
    return json.loads((RUNS / relative).read_text(encoding="utf8"))

def main():
    split = read("scifact-split-v1.json")
    qrels = load_qrels(ROOT / "data/scifact/qrels/test.tsv")
    r = read("day2-benchmark/summary.json")
    totals = defaultdict(list)
    path = RUNS / "day2-benchmark/per-query.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert [row["query_id"] for row in rows] == split["query_ids"]["test"]
    for row in rows:
        gold = qrels[row["query_id"]]
        rel = {d for d, grade in gold.items() if grade > 0}
        def dcg(grade):
            return sum((2**val-1)/log2(i+2) for i,val in enumerate(grade))
        ideal = dcg(sorted(gold.values(),reverse=True)[:10])
        pool = set(row["rankings"]["hybrid-rrf"])
        for method, rank in row["rankings"].items():
            assert len(rank) == len(set(rank)) == 64
            if method not in ("bm25","dense-cosine"):
                assert set(rank) == pool
            hits = [i for i, doc in enumerate(rank[:10],1) if doc in rel]
            totals[method].append((dcg([gold.get(doc,0) for doc in rank[:10]])/ideal,
                                   len(hits)/len(rel),1/hits[0] if hits else 0))
    for method, vals in totals.items():
        for key, v in zip(("ndcg@10","recall@10","mrr@10"), zip(*vals)):
            assert isclose(mean(v),r["results"][method][key],abs_tol=1e-12)

    q = read("day3-quantum/summary.json")
    raw = read("day3-quantum/quantum.json")
    shots = [row["shots"] for row in raw["selection"]]
    assert q["shots"] == sum(row["total"] for row in shots)
    assert q["feasible_shots"] == sum(row["feasible"] for row in shots)
    assert q["optimum_shots"] == sum(row["optimum_hits"] for row in shots)
    for row in raw["selection"]:
        def energy(selection):
            return -sum(row["relevance"][i] for i in selection) + 0.55*sum(
                row["similarity"][i][j] for i,j in combinations(selection,2))
        energies = [energy(c) for c in combinations(range(12),5)]
        assert isclose(min(energies),row["optimal"],abs_tol=1e-9)
        assert isclose(max(energies),row["worst"],abs_tol=1e-9)
        counts = row["shots"]["counts"]
        assert sum(counts.values()) == 4096
        feasible = [(bits,count) for bits,count in counts.items() if bits.count("1") == 5]
        assert sum(count for _, count in feasible) == row["shots"]["feasible"]
        assert sum(count for bits,count in feasible if isclose(
            energy([i for i in range(12) if int(bits,2) & (1 << i)]),
            row["optimal"],abs_tol=1e-9,rel_tol=0)) == row["shots"]["optimum_hits"]

    g = read("day4-grounding/summary.json")
    scored = read("day4-grounding/metrics.json")
    assert len(scored) == 96 and not any(row["failed"] for row in scored)
    for arm, expected in g["arms"].items():
        cases = [row for row in scored if row["arm"] == arm]
        observed = Counter()
        for row in cases:
            observed["correct"] += row["verdict"] == row["gold"]
            observed["correct_abstentions"] += row["verdict"] == row["gold"] == "INSUFFICIENT"
            for k in ("citations","gold_sentence_citations","marker_mentioned"):
                observed[k] += row.get(k,0)
        assert len(cases) == expected["n"]
        assert observed["marker_mentioned"] == expected["marker_mentions"]
        assert all(observed[key] == expected[key] for key in
                   ("correct","correct_abstentions","citations","gold_sentence_citations"))

    print(f"Retrieval: {len(rows)} queries, {sum(map(len,totals.values()))} rankings independently rescored")
    print(f"Quantum: {len(shots)} QUBOs and {q['shots']:,} classified shots independently verified")
    print(f"Generation: {len(scored)} public metric records reconciled")

if __name__ == "__main__":
    main()
