"""Install the exact published source list for a past round before reproducing its training."""
import argparse
from pathlib import Path

from _bootstrap import ROOT
from result.provenance import source_hash
from result.storage import atomic_json, digest, object_hash, run_lock
from train_drl_epochs import ANCHOR, read, round_path


def restore(number):
    identity = read(ROOT/f'docs/drl-epoch-pilot/freezes/r{number:02}.json')
    if (identity['spec']['round'] != number or digest(ANCHOR) != identity['training_case']
            or source_hash() != identity['environment']):
        raise ValueError('Training environment or fixed instance differs from the published round')
    root = round_path(number)
    with run_lock(root):
        marker = root/'freeze.json'
        if marker.exists() and read(marker) != identity:
            raise ValueError('A different round already occupies this directory')
        for name, expected in identity['files'].items():
            source = (ROOT/name).resolve()
            if not source.is_relative_to(ROOT) or digest(source) != expected:
                raise ValueError(f'Current source differs from this training round: {name}')
            copy = root/'source'/Path(name)
            if copy.exists() and digest(copy) != expected:
                raise ValueError(f'Local training snapshot differs: {copy}')
            if not copy.exists():
                copy.parent.mkdir(parents=True, exist_ok=True)
                copy.write_bytes(source.read_bytes())
        if not marker.exists():
            atomic_json(marker, identity)
    return object_hash(identity)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round', type=int, required=True)
    print(restore(p.parse_args().round))
