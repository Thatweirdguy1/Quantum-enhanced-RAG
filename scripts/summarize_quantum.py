"""Independently verify Day 3 objective bounds and summarize its Aer counts."""
import argparse
from pathlib import Path
import json
from itertools import combinations
from statistics import mean, median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, nargs="?", default=Path("results/reproduced/day3-quantum"))
root = parser.parse_args().directory
x = json.loads((root/"quantum.json").read_text())
rows = x["selection"]
assert len(rows) == len({r["query_id"] for r in rows}) == 30
check = x["grover_checks"] + [r["grover"] for r in rows]
assert max(r["max_abs_probability_delta"] for r in check) < 1e-9
assert all(r["agrees"] for r in x["qaoa_aer_validation"])
lowest_sampled = []
for r in rows:
    def objective(pick):
        return -sum(r["relevance"][i] for i in pick) + .55*sum(
            r["similarity"][i][j] for i,j in combinations(pick,2))
    bounds = [objective(pick) for pick in combinations(range(12),5)]
    assert abs(min(bounds)-r["optimal"]) < 1e-9 and abs(max(bounds)-r["worst"]) < 1e-9
    s = r["shots"]
    assert sum(s["counts"].values()) == s["total"] == 4096
    assert sum(n for b,n in s["counts"].items() if b.count("1")==5) == s["feasible"]
    def indices(bits):
        return [i for i in range(12) if int(bits,2) & (1<<i)]
    feasible_energies = {bits: objective(indices(bits)) for bits in s["counts"] if bits.count("1")==5}
    assert sum(s["counts"][bits] for bits, energy in feasible_energies.items()
               if abs(energy-min(bounds)) < 1e-9) == s["optimum_hits"]
    if feasible_energies:
        lowest_sampled.append((min(feasible_energies.values()), min(bounds), max(bounds)))

methods = {}
for name in rows[0]["methods"]:
    m=[r["methods"][name] for r in rows]
    methods[name] = {"quality":mean(row["quality"] for row in m),
                     "minimum_quality":min(row["quality"] for row in m),
                     "optimum_rate":mean(row["optimal"] for row in m),
                     "objective":mean(row["objective"] for row in m),
                     "recall":mean(row["relevant_recall"] for row in m),
                     "redundancy":mean(row["redundancy"] for row in m),
                     "median_ms":median(row["ms"] for row in m)}
shot=[r["shots"] for r in rows]
modal=[s["modal_feasible"] for s in shot if s["modal_feasible"] is not None]
methods["QAOA / Aer sampled feasible mode"]={
    "quality":mean(r["quality"] for r in modal), "minimum_quality":min(r["quality"] for r in modal),
    "optimum_rate":sum(r["optimal"] for r in modal)/len(rows),
    "objective":mean(r["objective"] for r in modal), "recall":mean(r["relevant_recall"] for r in modal),
    "redundancy":mean(r["redundancy"] for r in modal)}
g=[r["grover"] for r in rows]
stage_names=[k for k in g[0] if k.endswith("_ms")]
total=sum(r["total"] for r in shot)
feasible=sum(r["feasible"] for r in shot)
hits=sum(r["optimum_hits"] for r in shot)
out={
    "queries":len(rows), "shots":total, "methods":methods, "feasible_shots":feasible,
    "optimum_shots":hits, "feasible_fraction":feasible/total, "optimum_unconditional":hits/total,
    "optimum_conditional":hits/feasible, "shots_per_feasible":total/feasible,
    "shots_per_optimum":total/hits if hits else None,
    "exact_ideal_feasible_mass":mean(r["ideal_feasible_probability"] for r in shot),
    "qaoa_median":{k:median(s[k] for s in shot) for k in
                  ("compile_ms","aer_ms","postselect_ms","depth","width","evaluations","restarts")},
    "exploratory_lowest_cost_feasible_shot":{
        "queries_with_feasible_draw":len(lowest_sampled),
        "quality":mean((worst-energy)/(worst-best) for energy,best,worst in lowest_sampled),
        "optimum_rate":sum(abs(energy-best) < 1e-9 for energy,best,_ in lowest_sampled)/len(rows)},
    "grover":{k:mean(s[k] for s in g) for k in ("marked","oracle_calls_per_attempt",
              "aer_success_probability","expected_calls_with_verification_and_retries",
              "classical_random_probe_expectation")},
    "grover_aer_timings_ms_median":{k:median(s[k] for s in g) for k in stage_names},
    "grover_measured_path_ms_median":median(sum(s[k] for k in stage_names
        if k not in {"numpy_prepare_ms","numpy_iterations_ms","direct_argmax_ms"}) for s in g),
    "grover_max_aer_error":max(r["max_abs_probability_delta"] for r in check),
    "qaoa_max_aer_error":max(r["max_abs_prob_diff"] for r in x["qaoa_aer_validation"]),
    "unknown_count":x["unknown_count_analytic"],
}
(root/"summary.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
