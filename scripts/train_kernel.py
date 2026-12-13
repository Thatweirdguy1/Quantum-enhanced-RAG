"""Fit fidelity kernels on frozen SciFact fit and validation query IDs."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from qrag.config import DATA_DIR, DEFAULT, RESULTS_DIR
from qrag.data import load_beir
from qrag.embed import build_embedder
from qrag.fusion import minmax
from qrag.kernel import (BlockFidelityKernel, GlobalFidelityKernel,
                         mine_hard_negatives)
from qrag.provenance import snapshot

TAU_CEILING = 0.995  # tau above this means the kernel is not reordering
N_DIAG_QUERIES = 60
N_DIAG_DOCS = 200


def _divergence_line(name: str, d: dict) -> str:
    return (f"    {name:<28} tau={d['kendall_tau_mean']:.5f} "
            f"[{d['kendall_tau_min']:.3f}, {d['kendall_tau_max']:.3f}]  "
            f"top10_overlap={d['top10_overlap_mean']:.3f}")


def _top1_mrr(scores: np.ndarray) -> tuple[float, float]:
    """Positive is column 0. Returns (top-1 accuracy, MRR)."""
    top1 = float((scores.argmax(axis=1) == 0).mean())
    order = np.argsort(-scores, axis=1)
    rank = np.argmax(order == 0, axis=1) + 1
    return top1, float(np.mean(1.0 / rank))


def held_out_quality(kernels: dict, Q: np.ndarray, P: np.ndarray,
                     doc_vecs: np.ndarray, hard: np.ndarray,
                     n_neg: int) -> dict:
    """Compare each validation positive with mined negatives."""
    cand = np.concatenate([P[:, None, :], doc_vecs[hard[:, :n_neg]]], axis=1)
    Qv = Q

    cos = np.einsum("bd,bmd->bm", Qv, cand)
    out: dict = {"n_val_pairs": len(Q), "n_negatives": int(n_neg),
                 "scorers": {}}

    def record(name: str, scores: np.ndarray) -> tuple[float, float]:
        t, m = _top1_mrr(scores)
        out["scorers"][name] = {"top1": t, "mrr": m}
        return t, m

    base_top1, base_mrr = record("cosine", cos)
    record("cosine^2", cos**2)
    for name, kern in kernels.items():
        K, _ = kern._forward(Qv, cand)
        record(name, K)
        # Fusion is how the kernel is actually consumed, so it is what the utility
        # gate is applied to.
        fused = np.stack([(1.0 - FUSE_W) * minmax(c) + FUSE_W * minmax(k)
                          for c, k in zip(cos, K)])
        record(f"cosine + {FUSE_W:.2f}*{name}", fused)

    out["baseline"] = {"top1": base_top1, "mrr": base_mrr}
    return out


FUSE_W = 0.25  # matches FusionConfig.w_kernel, the weight the pipeline uses



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path,
                        default=RESULTS_DIR / "reproduced/scifact-split-v1.json")
    parser.add_argument("--out", type=Path,
                        default=RESULTS_DIR / "reproduced/day2-training")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()

    manifest_bytes = args.split.read_bytes()
    manifest = json.loads(manifest_bytes)
    dataset = DATA_DIR / DEFAULT.eval.dataset
    for relative in ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv"):
        digest = sha256((dataset / relative).read_bytes()).hexdigest()
        if digest != manifest["source_sha256"][relative]:
            raise ValueError(f"Frozen source hash mismatch: {relative}")

    ds = load_beir(DEFAULT.eval.dataset, "train")
    queries = {q.query_id: q.text for q in ds.queries}
    train = manifest["query_ids"]["train"]
    validation = manifest["query_ids"]["validation"]
    if len(set(train + validation)) != len(train) + len(validation) or set(train + validation) != queries.keys():
        raise ValueError("Frozen fit and validation IDs must partition official training queries")

    embedder = build_embedder(DEFAULT.embed)
    doc_vecs = embedder.encode_cached([d.content for d in ds.documents], "scifact-corpus")
    train_texts = sorted(set(queries.values()))
    encoded = embedder.encode_cached(train_texts, "scifact-queries-train")
    text_rows = {text: i for i, text in enumerate(train_texts)}
    query_rows = {qid: text_rows[text] for qid, text in queries.items()}
    validation_texts = {queries[qid] for qid in validation}
    duplicate_fit_ids = [qid for qid in train if queries[qid] in validation_texts]
    fit_ids = [qid for qid in train if queries[qid] not in validation_texts]
    doc_rows = {doc_id: i for i, doc_id in enumerate(ds.doc_ids)}

    ordered_ids = fit_ids + validation
    positives = {qid: np.array([doc_rows[did] for did, grade in ds.qrels[qid].items()
                                if grade > 0], dtype=np.int64) for qid in ordered_ids}
    pairs = [(qid, did) for qid in ordered_ids for did in positives[qid]]
    Q = encoded[[query_rows[qid] for qid, _ in pairs]]
    P = doc_vecs[[did for _, did in pairs]]
    hard = mine_hard_negatives(Q, doc_vecs, [positives[qid] for qid, _ in pairs],
                               pool_size=64, skip_top=1)
    validation_rows = np.flatnonzero(np.isin([qid for qid, _ in pairs], validation))
    diag_q = encoded[[query_rows[qid] for qid in validation[:N_DIAG_QUERIES]]]
    cfg = replace(DEFAULT.kernel, seed=165)
    report = {
        "provenance": snapshot(),
        "protocol": manifest["protocol"],
        "split_sha256": sha256(manifest_bytes).hexdigest(),
        "corpus_vectors_sha256": sha256(doc_vecs.tobytes()).hexdigest(),
        "train_vectors_sha256": sha256(encoded.tobytes()).hexdigest(),
        "embed_config": DEFAULT.to_dict()["embed"],
        "kernel_config": vars(cfg),
        "fit_queries": len(fit_ids),
        "fit_ids_excluded_for_exact_validation_text_overlap": duplicate_fit_ids,
        "validation_queries": len(validation),
        "fit_pairs": len(pairs) - len(validation_rows),
        "validation_pairs": len(validation_rows),
        "diagnostic_query_ids": validation[:N_DIAG_QUERIES],
        "kernels": {},
    }
    global_zero = GlobalFidelityKernel(doc_vecs.shape[1], cfg)
    global_zero.theta.fill(0)
    block_zero = BlockFidelityKernel(doc_vecs.shape[1], cfg)
    block_zero.theta.fill(0)
    block = BlockFidelityKernel(doc_vecs.shape[1], cfg)
    report["fit"] = block.fit(Q, P, corpus_vecs=doc_vecs, hard_negatives=hard,
                              validation_rows=validation_rows)
    kernels = {"global_zero": global_zero, "block_zero": block_zero, "block_phase": block}
    for name, kernel in kernels.items():
        diagnostic = kernel.rank_divergence(diag_q, doc_vecs, n_docs=N_DIAG_DOCS)
        report["kernels"][name] = diagnostic
        print(_divergence_line(name, diagnostic))
    report["validation_quality"] = held_out_quality(
        kernels, Q[validation_rows], P[validation_rows], doc_vecs, hard[validation_rows],
        cfg.n_negatives,
    )
    path = args.out / "phase_kernel.npz"
    block.save(path)
    report["checkpoint_sha256"] = sha256(path.read_bytes()).hexdigest()
    report["history"] = block.history
    report["seconds"] = time.perf_counter() - start
    (args.out / "training.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"Saved fresh checkpoint to {path} in {report['seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
