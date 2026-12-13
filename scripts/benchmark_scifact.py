"""Run the protocol-v1 matched SciFact retrieval comparison."""

import argparse
import json
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from qrag.config import DATA_DIR, DEFAULT, RESULTS_DIR
from qrag.data import load_beir
from qrag.embed import build_embedder
from qrag.fusion import fuse, reciprocal_rank_fusion
from qrag.index import BM25Index
from qrag.kernel import BlockFidelityKernel
from qrag.metrics import EvalReport, paired_bootstrap
from qrag.provenance import snapshot


POOL_SIZE = 64
SEED = 165
RESAMPLES = 10_000
METRICS = ("ndcg@10", "recall@10", "mrr@10")
FIDELITY = ("global-zero", "block-zero", "block-phase")


def order(scores, ids):
    """Sort descending by score, then ascending lexicographically by document ID."""
    return np.lexsort((ids, -scores))


def matched_rankings(ids, vectors, query, bm25, kernel, zero_block):
    cosine = vectors @ query
    sparse_top = order(bm25, ids)[:POOL_SIZE]
    dense_top = order(cosine, ids)[:POOL_SIZE]
    rrf = reciprocal_rank_fusion([ids[sparse_top].tolist(), ids[dense_top].tolist()])
    positions = {ids[i]: i for i in np.union1d(sparse_top, dense_top)}
    pool = np.array([positions[doc] for doc in sorted(rrf, key=lambda d: (-rrf[d], d))[:POOL_SIZE]])
    pool_ids = ids[pool]
    cos = cosine[pool]
    scores = {
        "global-zero": cos**2,
        "block-zero": zero_block.score(query, vectors[pool]),
        "block-phase": kernel.score(query, vectors[pool]),
    }
    common = {"bm25": bm25[pool], "cosine": cos}
    weighted = {"bm25": 0.30, "cosine": 0.70}
    quantum = {"bm25": 0.30, "cosine": 0.45, "kernel": 0.25}
    classical_order = order(fuse(common, weighted), pool_ids)
    rankings = {
        "bm25": ids[sparse_top].tolist(),
        "dense-cosine": ids[dense_top].tolist(),
        "hybrid-rrf": pool_ids.tolist(),
        "weighted-classical": pool_ids[classical_order].tolist(),
    }
    diagnostics = {"negative_cosine_count": int((cosine < 0).sum()),
                   "pool_negative_cosine_count": int((cos < 0).sum())}
    for label, fidelity in scores.items():
        raw_order = order(fidelity, pool_ids)
        fused_order = order(fuse({**common, "kernel": fidelity}, quantum), pool_ids)
        rankings[label] = pool_ids[fused_order].tolist()
        tau = float(kendalltau(cos, fidelity, variant="b").statistic)
        diagnostics[label] = {
            "tau_b": tau if np.isfinite(tau) else None,
            "changed_top10_positions": int((order(cos, pool_ids)[:10] != raw_order[:10]).sum()),
            "changed_fused_top10_positions": int((classical_order[:10] != fused_order[:10]).sum()),
            "tied_candidate_count": int(len(fidelity) - len(np.unique(fidelity))),
        }
    return rankings, diagnostics


def comparisons(reports):
    base = reports["weighted-classical"]
    result = {}
    for method in FIDELITY:
        candidate = reports[method]
        if list(base.per_query) != list(candidate.per_query):
            raise ValueError("Paired comparison requires the same ordered query IDs")
        result[method] = {}
        for metric in METRICS:
            a, b = base.vector(metric), candidate.vector(metric)
            ci = paired_bootstrap(a, b, RESAMPLES, SEED)
            delta = b - a
            signs = np.random.default_rng(SEED).choice([-1, 1], (RESAMPLES, len(delta)))
            null = (signs * delta).mean(axis=1)
            p = (1 + np.count_nonzero(np.abs(null) >= abs(delta.mean()) - 1e-15)) / (RESAMPLES + 1)
            result[method][metric] = {
                "delta": float(delta.mean()),
                "ci95": [ci["ci95_low"], ci["ci95_high"]],
                "paired_effect_dz": float(delta.mean() / delta.std(ddof=1)) if delta.std(ddof=1) else None,
                "p_sign_flip": float(p),
            }
    family = sorted((result[label]["ndcg@10"] for label in FIDELITY),
                    key=lambda row: row["p_sign_flip"])
    adjusted = 0.0
    for rank, row in enumerate(family):
        adjusted = min(1.0, max(adjusted, (len(family) - rank) * row["p_sign_flip"]))
        row["p_holm"] = adjusted
    return result


class CrossEncoder:
    """Score query-document pairs locally with a pinned MiniLM ONNX export."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = [item.name for item in self.session.get_inputs()]
        self.provenance = json.loads((model_dir / "source.json").read_text(encoding="utf8"))
        for fname in ("model.onnx", "tokenizer.json"):
            if sha256((model_dir / fname).read_bytes()).hexdigest() != self.provenance["sha256"][fname]:
                raise ValueError(f"Cross-encoder file hash mismatch: {fname}")
        self.provenance.update({"onnxruntime": version("onnxruntime"), "max_tokens": 256,
                                "threads": 4, "provider": "CPUExecutionProvider"})

    def score(self, query, texts):
        scores = []
        for i in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch([(query, text) for text in texts[i:i + 16]])
            values = {
                "input_ids": [item.ids for item in batch],
                "attention_mask": [item.attention_mask for item in batch],
                "token_type_ids": [item.type_ids for item in batch],
            }
            feed = {name: np.asarray(values[name], dtype=np.int64) for name in self.inputs}
            scores.extend(self.session.run(None, feed)[0].reshape(-1).tolist())
        scores = np.asarray(scores)
        if scores.shape != (len(texts),) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite cross-encoder score per candidate")
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = RESULTS_DIR / "reproduced"
    parser.add_argument("--split", type=Path, default=root / "scifact-split-v1.json")
    parser.add_argument("--training", type=Path, default=root / "day2-training")
    parser.add_argument("--cross-encoder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()

    split_bytes = args.split.read_bytes()
    manifest = json.loads(split_bytes)
    partitions = manifest["query_ids"]
    training = json.loads((args.training / "training.json").read_text(encoding="utf8"))
    checkpoint = args.training / "phase_kernel.npz"
    checkpoint_sha = sha256(checkpoint.read_bytes()).hexdigest()
    if (training["split_sha256"] != sha256(split_bytes).hexdigest()
            or training["checkpoint_sha256"] != checkpoint_sha
            or training["embed_config"] != DEFAULT.to_dict()["embed"]):
        raise ValueError("The checkpoint, embedding configuration and split must match training")
    for name, digest in manifest["source_sha256"].items():
        if sha256((DATA_DIR / "scifact" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen source hash mismatch: {name}")

    reranker = CrossEncoder(args.cross_encoder) if args.cross_encoder else None
    if reranker is not None:
        scores = reranker.score("Which planet is red?", ["Mars is the red planet.", "A coat is clothing."])
        if scores[0] <= scores[1]:
            raise ValueError("Cross-encoder failed its synthetic ranking check")

    ds = load_beir("scifact", "test")
    queries = {q.query_id: q.text for q in ds.queries}
    if (set(partitions["test"]) != queries.keys()
            or set(partitions["test"]) & set(partitions["train"] + partitions["validation"])):
        raise ValueError("Frozen test partition does not match official test query IDs")
    official_train = load_beir("scifact", "train")
    excluded = set(training["fit_ids_excluded_for_exact_validation_text_overlap"])
    fit_ids = set(partitions["train"]) - excluded
    fit_texts = {q.text for q in official_train.queries if q.query_id in fit_ids}
    matching_test = [qid for qid, text in queries.items() if text in fit_texts]
    embedder = build_embedder(DEFAULT.embed)
    doc_vecs = embedder.encode_cached([d.content for d in ds.documents], "scifact-corpus")
    if sha256(doc_vecs.tobytes()).hexdigest() != training["corpus_vectors_sha256"]:
        raise ValueError("Corpus embeddings differ from training")
    query_vecs = embedder.encode_cached([q.text for q in ds.queries], "scifact-queries-test")
    by_id = {q.query_id: vector for q, vector in zip(ds.queries, query_vecs, strict=True)}
    if not np.allclose(np.linalg.norm(query_vecs, axis=1), 1, atol=1e-5):
        raise ValueError("Expected finite, L2-normalized test embeddings")

    doc_ids = np.array(ds.doc_ids)
    lex = BM25Index([d.content for d in ds.documents], ds.doc_ids)
    kernel = BlockFidelityKernel.load(checkpoint)
    if not kernel.trained:
        raise ValueError("A trained checkpoint is required")
    zero_block = BlockFidelityKernel(kernel.dim, kernel.cfg)
    zero_block.theta.fill(0)
    reports = {}
    with (args.out / "per-query.jsonl").open("x", encoding="utf8") as raw:
        for i, qid in enumerate(partitions["test"], start=1):
            text = queries[qid]
            scores_bm25 = lex.scores(text)
            rankings, diagnostics = matched_rankings(doc_ids, doc_vecs, by_id[qid],
                                                     scores_bm25, kernel, zero_block)
            cross_seconds = None
            if reranker is not None:
                pool = np.array(rankings["hybrid-rrf"])
                mark = time.perf_counter()
                cross_scores = reranker.score(text, [ds.doc(did).content for did in pool])
                cross_seconds = time.perf_counter() - mark
                rankings["cross-encoder"] = pool[order(cross_scores, pool)].tolist()
            metrics = {}
            for method, ranking in rankings.items():
                report = reports.setdefault(method, EvalReport(method, (1, 3, 5, 10, 20)))
                report.add(qid, ranking, ds.qrels[qid])
                metrics[method] = report.per_query[qid]
            raw.write(json.dumps({"query_id": qid, "rankings": rankings, "metrics": metrics,
                                  "diagnostics": diagnostics, "cross_seconds": cross_seconds}) + "\n")
            if i % 25 == 0:
                raw.flush()
                print(f"{i}/{len(queries)} queries ({time.perf_counter() - start:.1f}s)", flush=True)

    summary = {
        "provenance": snapshot(),
        "protocol": manifest["protocol"],
        "config": {"seed": SEED, "resamples": RESAMPLES, "pool_size": POOL_SIZE, "rrf_k": 60},
        "checkpoint_sha256": checkpoint_sha,
        "split_sha256": training["split_sha256"],
        "query_vectors_sha256": sha256(query_vecs.tobytes()).hexdigest(),
        "n_queries": len(queries),
        "n_documents": len(doc_ids),
        "test_ids_with_identical_fit_text": matching_test,
        "trained_parameter_count": sum(p.size for p in kernel.params()),
        "phase_degrees_of_freedom": kernel.dim - kernel.n_blocks,
        "cross_encoder": reranker.provenance if reranker else None,
        "results": {name: report.means() for name, report in reports.items()},
        "paired_vs_weighted_classical": comparisons(reports),
        "seconds": time.perf_counter() - start,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    for report in reports.values():
        print(report.table(list(METRICS)))


if __name__ == "__main__":
    main()
