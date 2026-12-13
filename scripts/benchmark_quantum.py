"""Matched Day 3 quantum simulation, with finite-shot Aer context selection."""
from __future__ import annotations

import argparse
import json
import math
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

from qrag.config import DEFAULT
from qrag.data import load_beir
from qrag.embed import build_embedder
from qrag.fusion import fuse, minmax
from qrag.grover import GroverShortlister, aer_grover_circuit, optimal_iterations
from qrag.index import BM25Index
from qrag.kernel import BlockFidelityKernel
from qrag.metrics import recall_at_k
from qrag.provenance import snapshot
from qrag.qaoa import (QUBO, aer_qaoa_circuit, compare_rerankers, selection_redundancy,
                       solution_quality, validate_against_aer)
from qrag.qsim import Statevector

SEED = 165
SHOTS = 4096
SIM = AerSimulator(method="statevector", max_parallel_threads=1)


def timed(call):
    start = time.perf_counter()
    value = call()
    return value, (time.perf_counter() - start) * 1000


def grover(n, marks, seed, score_ms=0.0, threshold_ms=0.0, direct_scan_ms=None):
    marks = np.asarray(marks, dtype=int)
    size = 2**n
    steps = optimal_iterations(size, len(marks))
    qc, stages = aer_grover_circuit(n, marks, steps)
    qc.save_statevector()
    compiled, stages["transpile_ms"] = timed(lambda: transpile(qc, SIM, seed_transpiler=seed))
    result, stages["aer_execute_ms"] = timed(lambda: SIM.run(compiled).result())
    p, stages["probability_readout_ms"] = timed(lambda: np.abs(np.asarray(result.get_statevector()))**2)
    state, stages["numpy_prepare_ms"] = timed(lambda: Statevector.uniform(n))
    def iterate():
        for _ in range(steps):
            state.flip_phase(marks)
            state.grover_diffuser()
    _, stages["numpy_iterations_ms"] = timed(iterate)
    other = state.probabilities()
    difference = float(np.max(np.abs(p - other)))
    if difference > 1e-9:
        raise AssertionError(f"Grover Aer mismatch: {difference}")
    rng = np.random.default_rng(seed)
    sample, stages["sample_ms"] = timed(lambda: int(rng.choice(size, p=p / p.sum())))
    ok, stages["verify_ms"] = timed(lambda: sample in marks)
    successes = float(p[marks].sum())
    return {"n": size, "marked": len(marks), "oracle_calls_per_attempt": steps,
            "verification_calls_per_attempt": 1, "aer_success_probability": successes,
            "expected_calls_with_verification_and_retries": (steps + 1) / successes if successes > 0 else None,
            "classical_random_probe_expectation": (size + 1) / (len(marks) + 1) if len(marks) else None,
            "max_abs_probability_delta": difference, "observed_success": bool(ok),
            "score_ms": score_ms, "threshold_ms": threshold_ms,
            "direct_argmax_ms": direct_scan_ms, **stages}


def unknown_count(n, m):
    """Capped BBHT-style trials with analytic sampling of total marked mass."""
    rng = np.random.default_rng(SEED + m)
    size = 2**n
    theta = math.asin(math.sqrt(m / size))
    trials = []
    for _ in range(1000):
        window, calls = 1.0, 0
        for attempt in range(1, 33):
            j = int(rng.integers(math.ceil(window)))
            calls += j + 1  # one verification in each attempt
            if rng.random() < math.sin((2*j+1)*theta)**2:
                break
            window = min(window * 1.2, math.sqrt(size))
        else:
            attempt = None
        trials.append((attempt, calls))
    return {"marked": m, "repetitions": len(trials), "attempt_cap": 32,
            "successes": sum(attempt is not None for attempt, _ in trials),
            "mean_calls_including_verification": float(np.mean([calls for _, calls in trials]))}


def selection(qubo, docs, relevant, seed):
    methods = compare_rerankers(qubo, seed=seed)
    fit = methods[-1]
    extra = fit.extras
    optimum = extra["optimal_objective"]
    worst = extra["worst_feasible_objective"]
    circuit = aer_qaoa_circuit(qubo, extra["energy_scale"], extra["gammas"], extra["betas"])
    circuit.measure_all()
    compiled, compile_ms = timed(lambda: transpile(circuit, SIM, seed_transpiler=seed))
    counts, run_ms = timed(lambda: SIM.run(compiled, shots=SHOTS, seed_simulator=seed).result().get_counts())
    energies = qubo.energies()
    def postselect():
        feasible = {int(bits, 2): count for bits, count in counts.items() if bits.count("1") == qubo.k}
        hits = sum(count for i, count in feasible.items() if abs(energies[i] - optimum) <= 1e-9)
        if not feasible:
            return 0, hits, None
        modal = min(feasible, key=lambda i: (-feasible[i], i))
        return sum(feasible.values()), hits, [i for i in range(qubo.n) if modal & (1 << i)]
    (feasible, hits, chosen), post_ms = timed(postselect)
    if sum(counts.values()) != SHOTS:
        raise AssertionError("Aer returned unexpected shot count")
    def metrics(indices):
        energy = qubo.objective(indices)
        return {"selected": [docs[i] for i in indices], "objective": energy,
                "quality": solution_quality(energy, optimum, worst),
                "optimal": abs(energy - optimum) <= 1e-9,
                "relevant_recall": recall_at_k([docs[i] for i in indices], relevant, qubo.k),
                "redundancy": selection_redundancy(qubo, indices)}
    return {
        "optimal": optimum, "worst": worst,
        "methods": {m.method: {**metrics(m.selected), "ms": m.wall_clock_s*1000} for m in methods},
        "shots": {"total": SHOTS, "feasible": feasible, "optimum_hits": hits, "counts": counts,
                  "modal_feasible": metrics(chosen) if chosen is not None else None,
                  "compile_ms": compile_ms, "aer_ms": run_ms, "postselect_ms": post_ms,
                  "ideal_feasible_probability": fit.feasible_probability,
                  "depth": compiled.depth(), "width": compiled.num_qubits,
                  "evaluations": fit.optimiser_iters, "restarts": 3},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    root = args.output.parent
    args.output.mkdir(parents=True, exist_ok=False)
    split = json.loads((root/"scifact-split-v1.json").read_text())
    day2 = root/"day2-benchmark"
    inputs = day2/"per-query.jsonl"
    picked = set(split["query_ids"]["generation_pilot"])
    rows = {row["query_id"]: row for line in inputs.open(encoding="utf8")
            if (row := json.loads(line))["query_id"] in picked}
    ds = load_beir("scifact", "test")
    ids = {did: i for i, did in enumerate(ds.doc_ids)}
    embeds = build_embedder(DEFAULT.embed)
    doc = embeds.encode_cached([d.content for d in ds.documents], "scifact-corpus")
    query = embeds.encode_cached([q.text for q in ds.queries], "scifact-queries-test")
    queries = {q.query_id: (q.text, vector) for q, vector in zip(ds.queries, query, strict=True)}
    lex = BM25Index([d.content for d in ds.documents], ds.doc_ids)
    checkpoint = root/"day2-training/phase_kernel.npz"
    kernel = BlockFidelityKernel.load(checkpoint)
    sha = lambda path: sha256(path.read_bytes()).hexdigest()
    report = {"provenance": snapshot(), "qiskit": version("qiskit"), "aer": version("qiskit-aer"),
              "source_sha256": {p.name: sha(p) for p in (inputs, checkpoint, root/"scifact-split-v1.json")},
              "shots_per_query": SHOTS, "seed": SEED, "selection": [],
              "grover_checks": [grover(n, marks, SEED) for n, marks in
                                [(4, []), (4, [3]), (4, [3, 9]), (2, list(range(4))),
                                 (6, list(range(13)))]],
              "unknown_count_analytic": [unknown_count(6, m) for m in (0, 1, 4, 13)],
              "qaoa_aer_validation": [validate_against_aer(n=n, k=k, seed=SEED)
                                      for n, k in ((6, 2), (8, 3), (12, 5))]}
    if not all(row["agrees"] for row in report["qaoa_aer_validation"]):
        raise AssertionError("QAOA Aer distribution comparison failed")
    short = GroverShortlister()
    params = DEFAULT.quantum
    for i, qid in enumerate(split["query_ids"]["generation_pilot"]):
        text, vec = queries[qid]
        pool = rows[qid]["rankings"]["hybrid-rrf"]
        idx = [ids[d] for d in pool]
        vectors = doc[idx]
        scores, score_ms = timed(lambda: fuse(
            {"bm25": lex.scores(text)[idx], "cosine": vectors @ vec, "kernel": kernel.score(vec, vectors)},
            {"bm25": 0.30, "cosine": 0.45, "kernel": 0.25}))
        order = np.lexsort((pool, -scores))
        if [pool[j] for j in order] != rows[qid]["rankings"]["block-phase"]:
            raise AssertionError(f"Candidate order does not reproduce Day 2 for {qid}")
        (marks, _), threshold_ms = timed(lambda: short._marked_set(scores, len(pool)))
        _, direct_ms = timed(lambda: int(np.argmax(scores)))
        g = grover(6, marks, SEED+i, score_ms, threshold_ms, direct_ms)
        head = order[:params.qaoa_candidates]
        hv = vectors[head].astype(np.float64)
        sim = np.clip(hv @ hv.T, 0, 1)
        np.fill_diagonal(sim, 0)
        qubo = QUBO(minmax(scores[head]), sim, params.qaoa_k,
                    params.qaoa_redundancy_lambda, params.qaoa_cardinality_mu)
        row = {"query_id": qid, "grover": g, "candidates": [pool[j] for j in head],
               "relevance": qubo.relevance.tolist(), "similarity": sim.tolist(),
               **selection(qubo, [pool[j] for j in head], ds.relevant(qid), SEED+i)}
        report["selection"].append(row)
        (args.output/"quantum.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(f"{i+1}/{len(picked)} completed", flush=True)


if __name__ == "__main__":
    main()
