"""Package measured returns from nine feasible pricing policies on generated training shops."""
from _bootstrap import ROOT
import numpy as np

from result.storage import atomic_json, digest, replace_file, run_lock
from train_drl_epochs import STUDY, read

SOURCE = STUDY / "qa/resource_price_study"
ASSET = ROOT / "configs/drl_rounds/assets/price_returns.npz"
METADATA = ASSET.with_suffix(".json")


def pack():
    parts = {k: [] for k in ("frames", "lengths", "returns", "witness", "reference")}
    shops = []
    for i in range(108):
        folder = SOURCE / f"returns/{i:04}"
        raw = SOURCE / f"shops/{i:04}"
        r, source = read(folder/"verified.json"), read(raw/"verified.json")
        if (r["shop"] != i or r["stream"] != source["stream"] or r["identity"]["source"] != digest(SOURCE/"supervise.py")
                or source["identity"]["planner"] != digest(ROOT/"agent/resource_prices.py")
                or source["identity"]["source"] != digest(SOURCE/"collect.py")
                or r["identity"]["features"] != digest(ROOT/"agent/price_actor.py")
                or r["identity"]["physical"] != source["routes"] or source["routes"] != digest(raw/"routes.json")
                or any(digest(folder/k) != v for k,v in r["files"].items())):
            raise ValueError(f"Price interventions or physical returns changed for shop {i}")
        with np.load(folder/"targets.npz", allow_pickle=False) as z:
            offsets, frame, q = z["offset"], z["frames"], z["q"]
            if (len(frame) != len(q) or frame.shape[1] != 37 or offsets[0] != 0 or offsets[-1] != len(q)
                    or not np.isfinite(frame).all() or len(offsets) != len(z["witness"])+1):
                raise ValueError("The resource menu and empirical values do not align")
            for j,(a,b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
                labels, w, ref = q[a:b], z["witness"][j], z["reference"][j]
                if (len(labels)<2 or labels.max()==-32768 or (w>=0 and labels[w]!=labels.max())
                        or (ref>=0 and labels[ref]==-32768)):
                    raise ValueError("No corresponding feasible scheduling return")
            for dest,k in (("frames","frames"),("returns","q"),("witness","witness"),("reference","reference")):
                parts[dest].append(z[k])
            parts["lengths"].append(np.diff(offsets))
        replay = read(folder/"paths.json")
        if r["assembled"] < r["best_actual"] or r["assembled"] != replay["assembled"]["completed"]:
            raise ValueError("A physically improved trajectory is inconsistent")
        shops.append(dict(shop=i, stream=r["stream"], orders=r["orders"], reference=r["reference"],
            best_actual=r["best_actual"], assembled=r["assembled"], real_steps=source["real_steps"]+r["reference_steps"],
            assembled_steps=len(replay["assembled"]["actions"]), replayed_input_steps=source["real_steps"]+r["reference_steps"],
            price_rollouts=8, six_offer_rollouts=1, routes=source["routes"], targets=r["files"]["targets.npz"],
            replay=r["files"]["paths.json"], nodes=r["training_nodes"], branches=r["branches"]))
    if len({s["stream"] for s in shops}) != len(shops):
        raise ValueError("Generated training streams repeat")
    arrays = {k:np.concatenate(v) for k,v in parts.items()}
    arrays["offsets"] = np.r_[0,np.cumsum(arrays.pop("lengths"))].astype(np.int32)
    with run_lock(SOURCE/"pack"):
        if METADATA.exists() or ASSET.exists():
            current = read(METADATA)
            if current["sha256"] != digest(ASSET) or current["shops"] != shops:
                raise ValueError("A sealed resource-price corpus differs")
            return
        target = ASSET.with_suffix(".partial")
        with target.open("wb") as f:
            np.savez_compressed(f, **arrays)
        replace_file(target, ASSET)
        atomic_json(METADATA, dict(sha256=digest(ASSET), shops=shops, nodes=len(arrays["witness"]),
            actions=len(arrays["returns"]), training_domain=62978011, complete_rollouts=108*9,
            replayed_improvements=108, packer=digest(__file__)))
    print(len(arrays["witness"]), len(arrays["returns"]), digest(ASSET), flush=True)


if __name__ == "__main__":
    pack()
