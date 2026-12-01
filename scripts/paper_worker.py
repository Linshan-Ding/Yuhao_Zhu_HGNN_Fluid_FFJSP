"""Isolated worker for the paper workflow. The public command is scripts/run_paper.py."""

import argparse
import json
from pathlib import Path

from paper_study.design import Study, prepare
from result.provenance import runtime_info
from result.storage import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("formal", "smoke"))
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "action",
        choices=("prepare", "train", "evaluate", "seal", "reference", "timing", "report", "verify"),
    )
    parser.add_argument("method", nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    args = parser.parse_args()
    study = Study(args.output, args.mode == "smoke")
    if args.action == "prepare":
        rows = prepare(study)
        atomic_json(study.root / "runtime.json", runtime_info())
        print(f"{len(rows)} cases, {len(study.training_jobs())} training jobs")
        return
    if args.action == "train":
        from paper_study.training import train_one

        train_one(study, args.method, args.seed)
        return
    from paper_study.evaluation import evaluate_one, freeze_models, latency, references

    if args.action == "evaluate":
        evaluate_one(study, args.method, args.seed)
    elif args.action == "seal":
        freeze_models(study)
    elif args.action == "reference":
        references(study)
    elif args.action == "timing":
        freeze_models(study)
        latency(study)
    else:
        from paper_study.reporting import export, verify

        print(
            json.dumps((export if args.action == "report" else verify)(study), ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    main()
