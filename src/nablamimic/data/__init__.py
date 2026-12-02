"""Data directory lookup and dataset checks. Datasets are never redistributed: the user downloads them (or points at
a local copy), and files are checked against pinned sha256 lists."""

import hashlib
import os
from pathlib import Path


def data_dir():
    """$NABLAMIMIC_DATA, else <$XDG_CACHE_HOME or ~/.cache>/nablamimic."""
    d = os.environ.get("NABLAMIMIC_DATA")
    if d:
        return Path(d)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "nablamimic"


def cache_dir(*parts):
    p = data_dir().joinpath("cache", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def menagerie_dir():
    """The MuJoCo Menagerie checkout of scripts/setup_menagerie.sh: $MENAGERIE_DIR, else <data dir>/mujoco_menagerie."""
    d = os.environ.get("MENAGERIE_DIR")
    return Path(d) if d else data_dir() / "mujoco_menagerie"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    """{file name: sha256} of a `sha256sum` style list ('#' comments)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            digest, name = line.split(maxsplit=1)
            out[name.lstrip("*")] = digest
    return out
