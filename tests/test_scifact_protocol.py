import numpy as np

from qrag.config import KernelConfig
from qrag.kernel import BlockFidelityKernel
from qrag.metrics import EvalReport
from scripts.benchmark_scifact import FIDELITY, comparisons


def test_frozen_validation_rows_do_not_supply_gradient_updates(monkeypatch):
    cfg = KernelConfig(epochs=1, batch_size=8, n_negatives=2, n_phase_groups=2)
    kernel = BlockFidelityKernel(4, cfg)
    rows = np.random.default_rng(165).normal(size=(8, 4))
    val_rows = np.array([1, 6])
    gradient_queries = []
    original_forward = kernel._forward
    original_backward = kernel._backward

    def forward(queries, candidates):
        scores, cache = original_forward(queries, candidates)
        return scores, (queries, cache)

    def backward(state, gradient):
        queries, cache = state
        gradient_queries.extend(tuple(query) for query in queries)
        return original_backward(cache, gradient)

    monkeypatch.setattr(kernel, "_forward", forward)
    monkeypatch.setattr(kernel, "_backward", backward)
    kernel.fit(rows, rows, corpus_vecs=rows, validation_rows=val_rows, verbose=False)
    assert set(gradient_queries) == {tuple(rows[i]) for i in (0, 2, 3, 4, 5, 7)}


def test_identical_paired_rankings_have_no_effect():
    report = EvalReport("same", (10,))
    report.add("q1", ["good"], {"good": 1})
    report.add("q2", ["other"], {"good": 1})
    reports = {name: report for name in ("weighted-classical", *FIDELITY)}
    for result in comparisons(reports).values():
        primary = result["ndcg@10"]
        assert primary["delta"] == 0
        assert primary["ci95"] == [0, 0]
        assert primary["p_holm"] == 1
