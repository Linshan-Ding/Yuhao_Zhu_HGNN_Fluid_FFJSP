"""Preserve real fixed-shop return witnesses while protecting actions on unrelated training shops."""

import numpy as np
import torch
from forecast_projection import threadpool_limits
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from agent.return_advantage_features import pack


@torch.no_grad()
def population_geometry(model, initial, spec):
    dimension = model.projection.weight.numel()
    matrix = np.eye(dimension) * spec["fisher_damping"]
    for shop in initial:
        frames = shop["frames"]
        if not frames:
            continue
        positions = np.linspace(0, len(frames) - 1, min(32, len(frames)), dtype=int)
        x, mask = pack([frames[j] for j in positions])
        scores, _, phi, _ = model.components(x, mask)
        probability = (scores / 0.85).softmax(1)
        center = (phi * probability[:, :, None]).sum(1, keepdim=True)
        centered = ((phi - center) * probability.sqrt()[:, :, None])[mask].double().numpy()
        with threadpool_limits(limits=1):
            matrix += (centered.T @ centered) / (len(positions) * len(initial))
    with threadpool_limits(limits=1):
        return cho_factor(matrix, lower=True, check_finite=False)


@torch.no_grad()
def closest_witness(model, bank):
    target = max(w["reward"] for w in bank.values())
    paths = [w for w in bank.values() if w["reward"] == target]
    all_frames = [f for w in paths for f, _ in w["path"]]
    all_actions = [a for w in paths for _, a in w["path"]]
    gaps, changes = [], []
    for start in range(0, len(all_frames), 96):
        frames = all_frames[start : start + 96]
        scores, _ = model(*pack(frames))
        best = scores.max(1)
        actions = torch.tensor(all_actions[start : start + len(frames)])
        changes.extend((actions != best.indices).tolist())
        gaps.extend((best.values - scores[torch.arange(len(frames)), actions]).tolist())
    candidates = []
    start = 0
    for path in paths:
        end = start + len(path["path"])
        candidates.append((sum(changes[start:end]), sum(gaps[start:end]), path["trace"], path))
        start = end
    edits, cost, _, selected = min(candidates, key=lambda x: x[:3])
    return selected, edits, cost


@torch.no_grad()
def project(model, path, chol, spec):
    scores, _, phi, _ = model.components(*pack([f for f, _ in path]))
    basis, prior = phi.numpy(), scores.numpy()
    contrasts, targets = [], []
    for t, (frame, chosen) in enumerate(path):
        alternatives = [j for j in range(len(frame)) if j != chosen]
        rows = basis[t, chosen] - basis[t, alternatives]
        useful = np.einsum("ij,ij->i", rows, rows) > 1e-12
        contrasts.extend(rows[useful])
        targets.extend((spec["trajectory_margin"] - (prior[t, chosen] - prior[t, alternatives]))[useful])
    if not contrasts:
        return {"constraints": 0, "objective": 0.0, "max_violation": 0.0}
    design = np.asarray(contrasts, dtype=float)
    target = np.asarray(targets, dtype=float)
    with threadpool_limits(limits=1):
        inverse = cho_solve(chol, design.T, check_finite=False)
        gram = design @ inverse

        def dual(v):
            g = gram @ v
            return 0.5 * v @ g - v @ target, g - target

        solution = minimize(
            dual,
            np.zeros(len(target)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, 500.0)] * len(target),
            options={"maxiter": 450, "ftol": 1e-13, "gtol": 1e-7, "maxls": 40},
        )
        delta = inverse @ solution.x
    if not np.isfinite(delta).all():
        raise FloatingPointError("Invalid constrained neural policy proposal")
    model.projection.weight.add_(torch.from_numpy(delta.astype(np.float32))[None, :])
    return {
        "constraints": len(target),
        "objective": float(solution.x @ gram @ solution.x),
        "max_violation": float(np.maximum(target - design @ delta, 0).max()),
    }
