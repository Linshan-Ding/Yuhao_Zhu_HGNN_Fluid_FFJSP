"""Construct a complete deployable PPO policy for one registered price architecture."""
from agent.price_actor import ResourcePriceActor


def build_price_policy(spec):
    view = spec.get("price_policy", "deep")
    if view not in ("deep", "uniform_prices", "prices_only"):
        raise ValueError(f"Unknown capacity-price architecture: {view}")
    model = ResourcePriceActor(spec)
    model.view = view
    return model
