"""Replay every published dispatch and check the identity of every fulfilled order."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from _bootstrap import ROOT
from configs.experiment import config, environment_config
from data.generator import load_instance_csv
from environment.env import SchedulingEnv
from environment.interfaces import Dispatch, Wait
from result.paired_methods import check_roster, seeds_for
from result.storage import atomic_json, digest, object_hash

RELEASE = ROOT / "docs/paired-search-comparison"


def replay_episode(instance, settings, events, score):
    env = SchedulingEnv(instance, settings)
    for event in events:
        action = event["action"]
        _, _, info = env.step(Dispatch(**action) if action else Wait())
        if event["step"] != env.step_count or event["completed"] != info["d_completed"]:
            raise ValueError(f"Different event on {instance.instance_id} at step {env.step_count}")
    fulfilled = np.flatnonzero(env.order_outcome == 1).tolist()
    if (not env.done or env.truncated or np.any(env.order_outcome < 0)
            or fulfilled != score["fulfilled"] or env.n_completed != score["completed"]
            or env.step_count != score["steps"] or env.stats.noop_used != score["waits"]
            or instance.order_count != score["orders"] or env.eta != score["eta"]):
        raise ValueError(f"Final order outcomes differ on {instance.instance_id}")
    return env.step_count


def verify():
    settings = environment_config(config())
    archive_path = RELEASE / "evidence.zip"
    manifest = json.loads((RELEASE / "manifest.json").read_text(encoding="utf-8"))
    if digest(archive_path) != manifest["files"]["evidence.zip"]:
        raise ValueError("The archive differs from the published release")
    methods = {}
    with ZipFile(archive_path) as archive, TemporaryDirectory() as scratch:
        plan = json.loads(archive.read("selection.json"))["plan"]
        panel = json.loads(archive.read("panel/manifest.json"))["cases"]
        shops = []
        for i, case in enumerate(panel):
            path = Path(scratch) / f"{i}.csv"
            path.write_bytes(archive.read("panel/" + case["file"]))
            if digest(path) != case["sha"]:
                raise ValueError(f"The archived shop differs on {case['case']}")
            shops.append(load_instance_csv(path, instance_id=case["case"]))
        for method in check_roster(plan):
            mid = method["id"]
            totals = dict(episodes=0, decisions=0, settled_orders=0)
            for seed in seeds_for(method, plan):
                prefix = f"eval/{mid}/seed{seed}"
                scores = json.loads(archive.read(prefix + "/scores.json"))
                traces = json.loads(archive.read(prefix + "/traces.json"))
                for shop, score, record in zip(shops, scores, traces, strict=True):
                    if (record["case"] != shop.instance_id or score["case"] != shop.instance_id
                            or score["method"] != mid or score["seed"] != seed
                            or object_hash(record["trace"]) != score["trace_sha"]):
                        raise ValueError(f"Different trajectory identity for {prefix} on {shop.instance_id}")
                    totals["decisions"] += replay_episode(shop, settings, record["trace"], score)
                    totals["episodes"] += 1
                    totals["settled_orders"] += shop.order_count
            methods[mid] = totals
    combined = {key: sum(row[key] for row in methods.values()) for key in ("episodes", "decisions", "settled_orders")}
    return dict(**combined, methods=methods, cases=len(shops), evidence_sha256=digest(archive_path),
                release_sha256=digest(RELEASE / "manifest.json"), auditor_sha256=digest(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, help="Save the checked totals and source identities")
    args = parser.parse_args()
    result = verify()
    if args.receipt:
        atomic_json(args.receipt, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
