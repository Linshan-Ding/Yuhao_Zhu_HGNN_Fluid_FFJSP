import copy
import json
from pathlib import Path

import pytest
import torch

from agent.price_family import build_price_policy
from result.paired_methods import check_roster, seeds_for, summarize

ROOT = Path(__file__).resolve().parents[1]


def miniature():
    methods = [{"id":"main","role":"main","policy":"deep"},{"id":"simple","role":"ablation","policy":"prices_only"},
               {"id":"rule","role":"rule","policy":"rule"}]
    plan = dict(methods=methods,method_limit_including_main=15,training_seeds=[1,2,3],epochs_per_seed=1500)
    cases = [dict(case="a",orders=4),dict(case="b",orders=8),dict(case="c",orders=16)]
    counts = {"main":[[2,2,2],[4,4,4],[14,14,14]], "simple":[[3,3,3],[6,5,4],[9,9,9]], "rule":[[2],[4],[12]]}
    rows = [dict(method=m["id"],case=c["case"],seed=s,completed=n,orders=c["orders"],eta=n/c["orders"])
            for m in methods for c,observed in zip(cases,counts[m["id"]],strict=True)
            for s,n in zip(seeds_for(m,plan),observed,strict=True)]
    return plan,cases,rows


def test_ablation_promotion_and_case_weighting():
    plan,cases,rows = miniature()
    verdict,ranks,pairs,_ = summarize(plan,cases,rows)
    assert verdict == {"passed":True,"eligible":["main","simple"],"selected":"simple"}
    r = next(r for r in ranks if r["method"]=="simple")
    assert r["exact_mean"] == "31/48"
    pair = next(r for r in pairs if (r["candidate"],r["other"])==("simple","rule"))
    assert (pair["wins"],pair["ties"],pair["losses"]) == (2,0,1)
    assert sum(x["completed"] for x in rows if x["method"]=="simple")/3 < sum(
        x["completed"] for x in rows if x["method"]=="main")/3


def test_all_ties_are_not_superiority():
    p,cases,rows = miniature()
    for r in rows:
        r.update(completed=r["orders"]//2,eta=.5)
    verdict,ranks,pairs,_ = summarize(p,cases,rows)
    assert not verdict["passed"] and verdict["selected"] is None
    assert all((p["wins"],p["ties"],p["losses"])==(0,3,0) for p in pairs)
    assert all((r["sole_first"],r["tied_first"])==(0,3) for r in ranks)


def test_each_external_and_win_count_matter_even_for_a_higher_mean():
    p,cases,rows = miniature()
    p["methods"].append({"id":"planner","role":"other","policy":"native_six"})
    # Across cases the simple policy scores 3/4, 5/8 and 9/16. It has a larger
    # mean but loses two cases to this complete planner (0/4, 6/8, 10/16).
    for c,n in zip(cases,(0,6,10),strict=True):
        rows.append(dict(method="planner",seed=0,case=c["case"],orders=c["orders"],
                         completed=n,eta=n/c["orders"]))
    verdict,_,pairs,_=summarize(p,cases,rows)
    pair=next(r for r in pairs if (r["candidate"],r["other"])==("simple","planner"))
    assert pair["mean_delta"]>0 and (pair["wins"],pair["losses"])==(1,2)
    assert verdict["selected"]=="main" and "simple" not in verdict["eligible"]


@pytest.mark.parametrize("damage",["missing","duplicate","wrong_orders","wrong_eta","unexpected_seed"])
def test_incomplete_or_inconsistent_evidence_rejected(damage):
    p,cases,rows = miniature()
    if damage=="missing":
        rows.pop(0)
    elif damage=="duplicate":
        rows.append(rows[0])
    else:
        column,value = {"wrong_orders":("orders",8),"wrong_eta":("eta",1),"unexpected_seed":("seed",4)}[damage]
        rows[0][column] = value
    with pytest.raises(ValueError):
        summarize(p,cases,rows)


def test_real_roster_includes_main_in_limit_and_no_aliases():
    p = json.loads((ROOT/"configs/price_comparison.json").read_text(encoding="utf-8"))
    assert len(check_roster(p))==15
    assert sum(len(seeds_for(m,p)) for m in p["methods"])==35
    p["methods"].append(dict(p["methods"][0],id="extra",role="other"))
    with pytest.raises(ValueError):
        check_roster(p)
    p["methods"].pop()
    p["methods"][-1]["id"]=p["methods"][0]["id"]
    with pytest.raises(ValueError):
        check_roster(p)
    p,_,_=miniature()
    p["methods"][1]["policy"]=p["methods"][0]["policy"]
    with pytest.raises(ValueError):
        check_roster(p)


def test_ablations_learn_through_their_own_action_path():
    spec = json.loads((ROOT/"configs/drl_rounds/r15.json").read_text(encoding="utf-8"))
    torch.manual_seed(44)
    x,mask = torch.randn(2,3,37),torch.ones((2,3),dtype=torch.bool)
    for view in ("uniform_prices","prices_only"):
        actor = build_price_policy(dict(spec,price_policy=view))
        logits,_ = actor(x,mask)
        loss = -logits.log_softmax(-1)[:,0].mean()
        loss.backward()
        price_gradient = actor.prices[-1].weight.grad
        action_gradient = actor.preferences.weight.grad
        if view=="prices_only":
            assert price_gradient.abs().sum()>0 and action_gradient is None
        else:
            assert action_gradient.abs().sum()>0 and price_gradient is None
        restored = build_price_policy(dict(spec,price_policy=view))
        restored.load_state_dict(copy.deepcopy(actor.state_dict()))
        assert torch.equal(logits,restored(x,mask)[0])
