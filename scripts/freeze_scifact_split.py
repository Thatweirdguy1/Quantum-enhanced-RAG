"""Materialize the query IDs and source hashes fixed by research protocol v1."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from qrag.config import DATA_DIR
from qrag.data import load_qrels


def query_partitions(official_train: set[str], official_test: set[str]) -> dict:
    if len(official_train) < 2 or not official_test or official_train & official_test:
        raise ValueError("Expected nonempty, disjoint official query sets")
    ordered_train = sorted(official_train, key=lambda qid: sha256(qid.encode()).digest())
    ordered_test = sorted(official_test, key=lambda qid: sha256(qid.encode()).digest())
    boundary = len(ordered_train) * 4 // 5
    return {
        "train": ordered_train[:boundary],
        "validation": ordered_train[boundary:],
        "test": ordered_test,
        "generation_pilot": ordered_test[:30],
        "manual_review": ordered_test[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    dataset = DATA_DIR / "scifact"
    official_train = set(load_qrels(dataset / "qrels/train.tsv"))
    official_test = set(load_qrels(dataset / "qrels/test.tsv"))
    partitions = query_partitions(official_train, official_test)
    assert set(partitions["train"]).isdisjoint(partitions["validation"])
    assert set(partitions["train"] + partitions["validation"]) == official_train
    assert set(partitions["test"]) == official_test

    inputs = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")
    manifest = {
        "protocol": "v1",
        "dataset": "beir/scifact",
        "source_sha256": {name: sha256((dataset / name).read_bytes()).hexdigest()
                          for name in inputs},
        "query_ids": partitions,
    }
    with args.output.open("x", encoding="utf8", newline="\n") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print({name: len(ids) for name, ids in partitions.items()})


if __name__ == "__main__":
    main()
