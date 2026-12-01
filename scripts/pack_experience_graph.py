"""Build a compact, auditable set of real Bellman targets from generated training shops."""
import argparse
from pathlib import Path

from _bootstrap import ROOT
import numpy as np

from result.storage import atomic_json, digest, object_hash, replace_file, run_lock
from train_drl_epochs import STUDY, read

ASSET = ROOT / "configs/drl_rounds/assets/experience_returns.npz"
METADATA = ASSET.with_suffix(".json")
SOURCE = STUDY / "qa/graph_population"


def pack():
    frames, lengths, values, reference, witness, shop_ids = [], [], [], [], [], []
    records = []
    for i in range(108):
        folder = SOURCE / f"shops/{i:04}"
        receipt = read(folder / "verified.json")
        arrays, routes = folder / "returns.npz", folder / "routes.json"
        if (receipt["shop"] != i or receipt["arrays"] != digest(arrays) or
                receipt["routes"] != digest(routes) or
                receipt["identity"]["source"] != digest(SOURCE / "collect.py")):
            raise ValueError(f"Invalid generated experience for shop {i}")
        with np.load(arrays, allow_pickle=False) as z:
            features, offsets, q = z["frames"], z["index"], z["bellman"]
            parent, route = dict(z["reference"].tolist()), dict(z["witness"].tolist())
            seen = np.add.reduceat((q != -32768).astype(int), offsets[:-1])
            indices = sorted(set(parent) | set(route) | set(np.flatnonzero(seen > 1)))
            for k in indices:
                start, end = offsets[k:k + 2]
                labels = q[start:end]
                w = route.get(k, -1)
                if (np.all(labels == -32768) or (w >= 0 and labels[w] != labels.max())
                        or (k in parent and labels[parent[k]] == -32768)):
                    raise ValueError("An empirical return target has no physical witness")
                frames.append(features[start:end])
                lengths.append(end-start)
                values.append(labels)
                reference.append(parent.get(k, -1))
                witness.append(w)
                shop_ids.append(i)
        records.append({k:receipt[k] for k in ("shop","stream","catalog","orders","reference","single_best",
            "graph_best","real_steps","assembled_steps","replayed_steps","native_beam_expansions","changed_values",
            "observed_edges","branches","routes","arrays")})
    if len({r["stream"] for r in records}) != 108:
        raise ValueError("Repeated training streams")
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    with run_lock(SOURCE / "pack"):
        if ASSET.exists() or METADATA.exists():
            existing = read(METADATA)
            if existing["sha256"] != digest(ASSET) or existing["shops"] != records:
                raise ValueError("A sealed population corpus differs")
            return
        temp = ASSET.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez_compressed(f, frames=np.concatenate(frames), offsets=offsets, returns=np.concatenate(values),
                                witness=np.asarray(witness,np.int16), reference=np.asarray(reference,np.int16),
                                shop=np.asarray(shop_ids,np.int16))
        replace_file(temp, ASSET)
        atomic_json(METADATA, dict(sha256=digest(ASSET), source=digest(SOURCE/"collect.py"),
            packer=digest(Path(__file__)), shops=records, streams=object_hash([r["stream"] for r in records]),
            nodes=len(lengths), actions=int(offsets[-1]), complete_rollouts=len(records)*49,
            independently_replayed_assemblies=len(records)))
    print(len(lengths), int(offsets[-1]), digest(ASSET), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    pack()
