"""Italian Civil Protection national COVID-19 data (pcm-dpc/COVID-19, CC-BY-4.0), pinned.
`python -m epibench.italy` downloads it into data/cache/.
"""

import csv
import hashlib
import urllib.request
from dataclasses import dataclass

import numpy as np

from epibench.paths import CACHE_DIR

COMMIT = "fc82987b9ebda01fe8e5b59d5667e3e00721edb9"   # 2025-01-10, last publication
URL = ("https://raw.githubusercontent.com/pcm-dpc/COVID-19/" + COMMIT
       + "/dati-andamento-nazionale/dpc-covid19-ita-andamento-nazionale.csv")
SHA256 = "30f6a1bd3aa3d99d9072af0e9be8ab23c7cab78e09651e1017b37ae0b97a050b"
PATH = CACHE_DIR / "dpc-covid19-ita-andamento-nazionale.csv"

POPULATION = 60_000_000   # N as in Giordano et al. (2020, 2021)

# observed series -> (CSV column, SIDARTHE compartment); recovered and deaths are cumulative
SERIES = {
    "home": ("isolamento_domiciliare", "D"),                       # home isolation
    "ward": ("ricoverati_con_sintomi", "R"),                       # hospitalised with symptoms
    "icu": ("terapia_intensiva", "T"),                             # intensive care
    "recovered": ("dimessi_guariti", "healed from D, R, T (cumulative)"),
    "deaths": ("deceduti", "E"),                                   # cumulative deaths
}


@dataclass(frozen=True)
class ItalyData:
    dates: np.ndarray    # datetime64[D], consecutive days
    counts: dict         # series name -> float array of people (not fractions)

    def fractions(self, name):
        return self.counts[name] / POPULATION


def download(force=False):
    """Download the pinned file to data/cache/ (once) and verify its checksum."""
    if force or not PATH.exists():
        PATH.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            PATH.write_bytes(response.read())
    digest = hashlib.sha256(PATH.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"checksum mismatch for {PATH}: {digest}")
    return PATH


def load() -> ItalyData:
    """Parse the cached file (download() first). Checks for gaps and missing values."""
    if not PATH.exists():
        raise FileNotFoundError(f"{PATH} missing - run `python -m epibench.italy`")
    with open(PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dates = np.array([r["data"][:10] for r in rows], dtype="datetime64[D]")
    if np.any(np.diff(dates) != np.timedelta64(1, "D")):
        raise ValueError("dates are not consecutive days")
    counts = {}
    for name, (column, _) in SERIES.items():
        values = [r[column] for r in rows]
        if any(v == "" for v in values):
            raise ValueError(f"missing values in {column}")
        counts[name] = np.array(values, dtype=float)
    return ItalyData(dates, counts)


if __name__ == "__main__":
    print(download())
