"""Build a standalone reproduction package and include an available formal results publication."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from _bootstrap import ROOT
from paper_study.design import FIXED, Study, prepare_panel, read

from result.acceptance import verify_files
from result.storage import replace_file


def build(output):
    study = Study(ROOT / "result/paired_paper")
    prepare_panel(study)
    files = {ROOT / p for p in study.identity["files"]}
    files.update(
        p for p in FIXED.rglob("*") if p.is_file() and p.suffix in {".csv", ".json"}
    )
    files.update(p for p in study.panel.iterdir() if p.suffix in {".csv", ".json"})
    files.update((ROOT / "docs/paired-paper").glob("*.md"))
    files.update(
        p for p in (ROOT / "docs/paired-paper/validation").glob("*") if p.is_file()
    )
    publication = ROOT / "docs/paired-paper/formal"
    if publication.exists():
        from publish_paper_results import check_publication, publication_files

        include_evidence = (publication / "evidence.zip").is_file()
        record = check_publication(publication, include_evidence=include_evidence)
        files.update(
            publication / name
            for name in publication_files(record, include_evidence=include_evidence)
        )
        files.update(
            (publication / "publication.json", ROOT / "docs/claim-verdicts.md")
        )
    # supplements published after the formal study, each with the inventory of its files:
    # the fixed-head ablation, E2 (planners and rules on the independent panel) and E1 (the prior-departure panel)
    for folder in ("fixed-head-ablation", "independent-planners", "prior-shift"):
        supplement = ROOT / "docs/paired-paper" / folder
        if supplement.is_dir():
            manifest = supplement / "publication.json"
            inventory = read(manifest)["files"]
            verify_files(supplement, inventory)
            files.add(manifest)
            files.update(supplement / name for name in inventory)
    # tables derived from the published rows without new runs (evidence ladder, untrained comparisons)
    derived = ROOT / "docs/paired-paper/revision"
    if derived.is_dir():
        manifest = derived / "manifest.json"
        inventory = read(manifest)["outputs"]
        verify_files(derived, inventory)
        files.add(manifest)
        files.update(derived / name for name in inventory)
    files.update(
        [
            ROOT / ".gitattributes",
            ROOT / ".gitignore",
            ROOT / "tests/test_paired_paper.py",
            ROOT / "tests/test_paired_dispatch.py",
            ROOT / "tests/test_fixed_head_ablation.py",
            ROOT / "agent/fixed_posterior_head.py",
            ROOT / "configs/fixed_head_ablation.json",
            ROOT / "scripts/fixed_head_design.py",
            ROOT / "scripts/run_fixed_head_ablation.py",
            ROOT / "scripts/check_paper_parity.py",
            ROOT / "scripts/publish_paper_results.py",
            ROOT / "configs/prior_shift.json",
            ROOT / "scripts/prior_shift_design.py",
            ROOT / "scripts/run_prior_shift.py",
            ROOT / "scripts/paper_decomposition.py",
            ROOT / "tests/test_prior_shift.py",
            ROOT / "configs/requirements-formal-linux.txt",
            Path(__file__).resolve(),
        ]
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8").split(
        "\n## 历史研究\n", 1
    )[0].rstrip() + "\n"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as archive:

        def add(name, data):
            info = ZipInfo(name, (2026, 11, 29, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, data)

        add("README.md", readme.encode())
        for path in sorted(files):
            add(path.relative_to(ROOT).as_posix(), path.read_bytes())
    replace_file(temp, output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, default=ROOT / "dist/paired-posterior-ppo.zip"
    )
    print(build(p.parse_args().output))
