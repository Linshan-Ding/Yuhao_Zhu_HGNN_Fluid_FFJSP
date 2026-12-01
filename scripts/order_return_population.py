"""Memoize physically tested population returns across repeated neural policy proposals."""

import numpy as np
import torch
from attribute_drl_dispatch import terminal_count
from build_tree_corpus import population_shop
from order_return_menus import HistoryMenus
from tree_policy_learning import WholeShopPortfolio

from agent.return_advantage_features import pack
from environment.public import SchedulingEnv
from result.storage import object_hash, state_hash


class TestedPopulation(WholeShopPortfolio):
    def __init__(self, spec, seed, cfg, shops=None):
        self.cfg = cfg
        domain = 70811903 + 9353 * (seed + spec["population_seed_offset"])
        self.shops = (
            [population_shop(domain, i) for i in range(spec["portfolio_worlds"])]
            if shops is None
            else list(shops)
        )
        self.retained = self.retained_sha = None
        self.actual_steps = self.reused = 0
        self.menus = [HistoryMenus(spec, 950) for _ in self.shops]
        self.identity = object_hash(
            [
                {
                    "catalog": object_hash(s.proc_times),
                    "stream": object_hash([s.order_product, s.arrival_times, s.due_dates]),
                }
                for s in self.shops
            ]
        )
        self.vectors = {}
        self.paths = [{} for _ in self.shops]
        self.parameter_hits = 0
        self.rehydration_steps = 0

    @torch.no_grad()
    def play(self, model, index):
        env = SchedulingEnv(self.shops[index], self.cfg)
        actions, frames, choices, positions = [], [], [], []
        while not env.done:
            raw = env.candidate_actions()
            a = 0
            if len(raw) > 1:
                frame = self.menus[index].get(env.public_state())[1]
                a = int(model(*pack([frame]))[0][0].argmax())
                frames.append(frame)
                choices.append(a)
                positions.append(env.step_count)
            actions.append(raw[a])
            env.step(raw[a])
        completed = terminal_count(env)
        self.actual_steps += env.step_count
        return {
            "frames": frames,
            "choices": choices,
            "positions": positions,
            "actions": actions,
            "completed": completed,
            "orders": env.inst.order_count,
            "eta": completed / env.inst.order_count,
            "trace": object_hash(actions),
            "steps": env.step_count,
        }

    @torch.no_grad()
    def evaluate(self, model):
        signature = state_hash(model.state_dict())
        if signature in self.vectors:
            self.parameter_hits += 1
            self.reused += len(self.shops)
            if signature == self.retained_sha:
                return self.retained
            return [store[trace] for store, trace in zip(self.paths, self.vectors[signature], strict=True)]
        items = []
        for i in range(len(self.shops)):
            old = None if self.retained is None else self.retained[i]
            if old is not None and all(
                int(model(*pack([f]))[0][0].argmax()) == a
                for f, a in zip(old["frames"], old["choices"], strict=True)
            ):
                items.append(old)
                self.reused += 1
            else:
                items.append(self.play(model, i))
        for store, item in zip(self.paths, items, strict=True):
            if object_hash(item["actions"]) != item["trace"]:
                raise ValueError("A population path does not match its physical action hash")
            choices = np.asarray(item["choices"], dtype=np.int64)
            if np.any((choices < 0) | (choices > 65535)):
                raise ValueError("Cannot serialize an invalid menu choice")
            entry = {k: item[k] for k in ("completed", "orders", "eta", "steps", "trace")}
            entry["choices_le16"] = choices.astype("<u2").tobytes().hex()
            old = store.setdefault(item["trace"], entry)
            if entry != old:
                raise ValueError("The same shop trajectory received different terminal outcomes")
        self.vectors[signature] = [item["trace"] for item in items]
        return items

    @torch.no_grad()
    def materialize(self, model, index, old):
        choices = np.frombuffer(bytes.fromhex(old["choices_le16"]), dtype="<u2")
        env = SchedulingEnv(self.shops[index], self.cfg)
        trace, frames, positions = [], [], []
        while not env.done:
            raw = env.candidate_actions()
            choice = 0
            if len(raw) > 1:
                frame = self.menus[index].get(env.public_state())[1]
                choice = int(model(*pack([frame]))[0][0].argmax())
                if len(frames) >= len(choices) or choice != choices[len(frames)]:
                    raise ValueError("A repeated candidate cannot reproduce its recorded greedy action")
                positions.append(env.step_count)
                frames.append(frame)
            trace.append(raw[choice])
            env.step(raw[choice])
        if (
            len(choices) != len(frames)
            or env.step_count != old["steps"]
            or terminal_count(env) != old["completed"]
            or old["orders"] != self.shops[index].order_count
            or object_hash(trace) != old["trace"]
        ):
            raise ValueError("A cached whole-shop proposal fails physical replay")
        self.actual_steps += env.step_count
        self.rehydration_steps += env.step_count
        return {
            "completed": old["completed"],
            "eta": old["eta"],
            "steps": env.step_count,
            "orders": old["orders"],
            "trace": old["trace"],
            "actions": trace,
            "positions": positions,
            "frames": frames,
            "choices": choices.tolist(),
        }

    def retain(self, model, items):
        restored = [
            item if "frames" in item else self.materialize(model, i, item) for i, item in enumerate(items)
        ]
        super().retain(model, restored)

    def pair(self, incumbent, candidate):
        """A proposed actor must face the incumbent on the same previously unused physical shop."""
        if len(self.shops) != 1:
            raise ValueError("A prospective proposal comparison requires one newly generated shop")
        old = self.evaluate(incumbent)
        self.retain(incumbent, old)
        proposed = self.evaluate(candidate)
        a, b = self.summarize(old)[0], self.summarize(proposed)[0]
        return proposed, {"previous": a, "proposed": b, "gain": b["completed"] - a["completed"]}

    def checkpoint(self):
        body = {
            "population": self.identity,
            "vectors": self.vectors,
            "paths": self.paths,
            "parameter_hits": self.parameter_hits,
            "rehydration_steps": self.rehydration_steps,
        }
        return {"body": body, "checksum": object_hash(body)}

    def restore(self, record):
        body = record["body"]
        if (
            record["checksum"] != object_hash(body)
            or body["population"] != self.identity
            or len(body["paths"]) != len(self.shops)
        ):
            raise ValueError("The saved policy search scores belong to a different training population")
        for vector in body["vectors"].values():
            if len(vector) != len(self.shops) or any(
                h not in paths for h, paths in zip(vector, body["paths"], strict=True)
            ):
                raise ValueError("A previously evaluated policy is missing whole-shop evidence")
        self.vectors, self.paths = body["vectors"], body["paths"]
        self.parameter_hits, self.rehydration_steps = body["parameter_hits"], body["rehydration_steps"]
