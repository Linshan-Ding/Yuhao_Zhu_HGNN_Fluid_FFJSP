"""Deploy the independently selected posterior-return policy from numerical tensors."""
import json
from pathlib import Path

import numpy as np
import torch

from agent.paired_dispatch import PairedDispatchActor
from result.storage import digest,state_hash

RELEASE = Path(__file__).resolve().parents[1]/"docs/paired-search-comparison/weights"


def load_posterior(seed=1,directory=RELEASE):
    path = Path(directory)
    manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    if (manifest["format"]!=1 or manifest["epoch"]!=1500 or seed not in (1,2,3)
            or manifest["spec"]["architecture"]!="paired_dispatch"):
        raise ValueError("Invalid posterior-return release")
    ref = manifest["weights"][str(seed)]
    file = path/f"seed{seed}.npz"
    if digest(file)!=ref["sha256"]:
        raise ValueError("Changed numerical weights")
    with np.load(file,allow_pickle=False) as z:
        tensors = {k:torch.from_numpy(z[k]) for k in z.files}
    if state_hash(tensors)!=ref["network_sha256"]:
        raise ValueError("The loaded tensors disagree with the selected policy")
    net = PairedDispatchActor(manifest["spec"])
    net.load_state_dict(tensors,strict=True)
    return net.eval()
