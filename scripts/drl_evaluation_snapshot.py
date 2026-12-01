"""Preserve the evaluator bytes selected before a transfer panel was opened."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from result.storage import TEXT_SUFFIXES, normalized_bytes, replace_file


INDEX = 'evaluation_source_hashes.json'


def verify_snapshot(path, expected):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if (not expected or len(names) != len(expected) + 1 or set(names) != {*expected, INDEX}
                or json.loads(archive.read(INDEX)) != expected):
            raise ValueError('The archived evaluation sources differ from the frozen panel selection')
        for name, checksum in expected.items():
            raw = archive.read(name)
            if Path(name).suffix.lower() in TEXT_SUFFIXES:
                raw = raw.replace(b'\r\n', b'\n')
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError(f'The archived evaluation program changed: {name}')


def save_snapshot(source_root, path, expected):
    if path.is_file():
        verify_snapshot(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.zip', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
            for name in expected:
                source = (source_root / name).resolve()
                if not source.is_relative_to(source_root.resolve()):
                    raise ValueError(f'Evaluation source outside the checkout: {name}')
                archive.writestr(name, normalized_bytes(source))
            archive.writestr(INDEX, json.dumps(expected, indent=2))
        verify_snapshot(temporary, expected)
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
