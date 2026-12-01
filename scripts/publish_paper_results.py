"""Publish paper tables, figures and portable inference evidence from a completed formal run."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from _bootstrap import ROOT
from paper_study.design import Study, checked_freeze, read
from paper_study.evaluation import episode_record, latency, panel_rows, references
from paper_study.reporting import FIGURES, TABLES
from paper_study.training import check_model
from result.acceptance import verify_files
from result.storage import atomic_json, digest, object_hash


def archive_file(archive, root, path):
    name = path.relative_to(root).as_posix()
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    archive.writestr(
        info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6
    )


def write_evidence(study, destination, frozen, model_digest):
    selection = read(study.root / "models.json")
    if selection["study"] != frozen:
        raise ValueError("The evaluation policies belong to a different study")
    cases = panel_rows(study)
    files = []
    for method, seed in study.evaluation_jobs():
        if seed:
            complete = check_model(study, method, seed, frozen)
            folder = study.model_dir(method, seed)
            if selection["policies"][f"{method}/s{seed}"] != digest(
                folder / "complete.json"
            ):
                raise ValueError(f"Unsealed model for {method}/{seed}")
            files.extend(
                folder / name for name in [*complete["files"], "complete.json"]
            )
        for case in cases:
            episode_record(study, method, seed, case, model_digest)
            files.append(
                study.root
                / "evaluations"
                / method
                / f"s{seed}"
                / (case["case"] + ".json")
            )
        files.append(study.root / "timing" / f"{method}_s{seed}.json")
    files.extend(
        study.root / "references" / (case["case"] + ".json")
        for case in cases
        if case["tier"] == "small"
    )
    with ZipFile(destination, "w") as archive:
        for path in sorted(files):
            archive_file(archive, study.root, path)
    return len(files)


def publish(source, destination):
    study = Study(source.resolve())
    frozen = checked_freeze(study)
    assets = study.root / "paper_assets"
    report_manifest = read(assets / "manifest.json")
    receipt = read(study.root / "verified.json")
    expected_assets = {
        "REPORT.md",
        "verdict.json",
        *(f"{n}.csv" for n in TABLES),
        *(f"{n}.{ext}" for n in FIGURES for ext in ("png", "svg")),
    }
    expected_episodes = len(study.evaluation_jobs()) * len(panel_rows(study))
    if (
        receipt["mode"] != "formal"
        or receipt["assets"] != digest(assets / "manifest.json")
        or report_manifest["models"] != digest(study.root / "models.json")
        or set(report_manifest["files"]) != expected_assets
        or receipt["training_epochs"] != study.epochs * len(study.training_jobs())
        or receipt["replayed_episodes"] != expected_episodes
    ):
        raise ValueError("Formal completion and export manifests are inconsistent")
    verify_files(assets, report_manifest["files"])
    if len(latency(study, produce=False)) != receipt["timing_samples"]:
        raise ValueError("Timing receipts differ from the verified sample count")
    if len(references(study, produce=False, replay=True)) != receipt["offline_cases"]:
        raise ValueError("Offline schedules differ from the verified case count")
    destination = destination.resolve()
    if destination.is_relative_to(study.root) or study.root.is_relative_to(destination):
        raise ValueError("Choose a publication directory separate from the run")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "formal"
        (staged / "paper_assets").mkdir(parents=True)
        inputs = [
            study.root / n
            for n in ("freeze.json", "models.json", "matrix.csv", "verified.json")
        ]
        inputs.extend(assets / n for n in [*sorted(expected_assets), "manifest.json"])
        for path in inputs:
            shutil.copyfile(path, staged / path.relative_to(study.root))
        evidence = staged / "evidence.zip"
        members = write_evidence(study, evidence, frozen, report_manifest["models"])
        runtime = read(study.root / "runtime.json")
        files = {
            p.relative_to(staged).as_posix(): digest(p)
            for p in sorted(staged.rglob("*"))
            if p.is_file()
        }
        publication = dict(
            study=frozen,
            evidence_members=members,
            files=files,
            runtime={
                k: runtime[k]
                for k in ("python", "os", "cpu", "torch_threads", "cuda", "packages")
            },
            original_runtime_sha256=digest(study.root / "runtime.json"),
        )
        atomic_json(staged / "publication.json", publication)
        if destination.exists():
            if read(destination / "publication.json") != publication:
                raise ValueError(
                    "An existing publication differs. Use a separate destination."
                )
            verify_files(
                destination, publication_files(publication, include_evidence=False)
            )
            if (destination / "evidence.zip").exists():
                verify_files(destination, {"evidence.zip": files["evidence.zip"]})
            else:
                evidence.rename(destination / "evidence.zip")
        else:
            staged.rename(destination)
    return publication


def publication_files(publication, *, include_evidence):
    return {
        name: checksum
        for name, checksum in publication["files"].items()
        if include_evidence or name != "evidence.zip"
    }


def check_publication(folder, *, include_evidence=True):
    publication = read(folder / "publication.json")
    receipt = read(folder / "verified.json")
    manifest = folder / "paper_assets/manifest.json"
    report = read(manifest)
    core_files = {
        "freeze.json",
        "models.json",
        "matrix.csv",
        "verified.json",
        "evidence.zip",
        "paper_assets/manifest.json",
    }
    expected = core_files | {f"paper_assets/{name}" for name in report["files"]}
    if (
        set(publication["files"]) != expected
        or receipt["mode"] != "formal"
        or receipt["assets"] != digest(manifest)
        or report["models"] != digest(folder / "models.json")
        or publication["study"] != checked_freeze(Study(folder.resolve()))
        or read(folder / "models.json")["study"] != publication["study"]
    ):
        raise ValueError("Inconsistent publication provenance")
    verify_files(
        folder, publication_files(publication, include_evidence=include_evidence)
    )
    verify_files(manifest.parent, report["files"])
    if include_evidence:
        with ZipFile(folder / "evidence.zip") as evidence:
            members = evidence.namelist()
            if (
                len(members) != publication["evidence_members"]
                or len(members) != len(set(members))
                or evidence.testzip() is not None
            ):
                raise ValueError("Incomplete portable evidence")
    return publication


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "result/paired_paper")
    parser.add_argument(
        "--destination", type=Path, default=ROOT / "docs/paired-paper/formal"
    )
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument(
        "--check",
        action="store_true",
        help="Check the paper results and the full local inference archive",
    )
    checks.add_argument(
        "--check-tables",
        action="store_true",
        help="Check the tables, figures and receipts shipped on GitHub",
    )
    args = parser.parse_args()
    if args.check or args.check_tables:
        record = check_publication(args.destination, include_evidence=args.check)
    else:
        record = publish(args.source, args.destination)
    scope = f"{len(publication_files(record, include_evidence=False))} paper files"
    if not args.check_tables:
        scope += f", {record['evidence_members']} files in the inference archive"
    print(f"{args.destination}: {scope}, publication {object_hash(record)}")
