"""OPSSAT-AD (Zenodo record 15108715, CC BY 4.0): download and loading."""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://zenodo.org/records/15108715/files/{}?download=1"
MD5 = {"segments.csv": "72f109630abb933a386106897a631188",
       "dataset.csv": "5246fdc5e4630a4cecbf7fb6bc8b795e"}


def download(folder):
    """Fetch the two data files once and verify their published checksums."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in MD5.items():
        path = folder / name
        if not path.exists():
            print(f"Downloading {name}...")
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(URL.format(name), partial)
            partial.replace(path)
        if hashlib.md5(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"checksum mismatch for {path}; delete it and retry")
    return folder


def load_segments(path):
    """Raw samples and one row of metadata per segment."""
    samples = pd.read_csv(path, parse_dates=["timestamp"])
    meta = samples.groupby("segment")[["channel", "anomaly", "train", "sampling"]].first()
    return samples, meta


def official_features(path):
    """The 18 handcrafted features shipped with the dataset."""
    table = pd.read_csv(path).set_index("segment").sort_index()
    return table.drop(columns=["anomaly", "train", "channel"])
