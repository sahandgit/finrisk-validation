"""Explicit real-data acquisition and deterministic offline fixtures."""
from pathlib import Path
import hashlib
import io
import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.special import expit

UCI = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
BOC = "https://www.bankofcanada.ca/valet/observations/FXUSDCAD/json?start_date=2017-01-01&end_date=2025-12-31"
TARGET = "default"
FEATURES = ["LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
            *[f"BILL_AMT{i}" for i in range(1, 7)], *[f"PAY_AMT{i}" for i in range(1, 7)]]

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "finrisk-validation/0.1 (research demo)"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()

def fetch_real(directory):
    """Fetch publisher originals and create a provenance manifest; no fallback."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sources = {"credit": ("uci-credit.zip", UCI), "market": ("boc-usdcad.json", BOC)}
    for name, (filename, url) in sources.items():
        p = directory / filename
        if not p.exists():
            raw = _fetch(url)
            p.write_bytes(raw)
    manifest = {name: {"url": url, "file": filename, "sha256": sha256(directory / filename)}
                for name, (filename, url) in sources.items()}
    (directory / "provenance.json").write_text(json.dumps(manifest, indent=2))
    return manifest

def real_data(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "provenance.json").read_text())
    for item in manifest.values():
        if sha256(directory / item["file"]) != item["sha256"]:
            raise ValueError("Source checksum mismatch")
    with zipfile.ZipFile(directory / manifest["credit"]["file"]) as z:
        xls = next(name for name in z.namelist() if name.endswith(".xls"))
        credit = pd.read_excel(io.BytesIO(z.read(xls)), header=1, engine="xlrd")
    credit = credit.rename(columns={"default payment next month": TARGET})
    if len(credit) != 30000:
        raise ValueError("Unexpected UCI row count")
    payload = json.loads((directory / manifest["market"]["file"]).read_text())
    fx = pd.Series({r["d"]: float(r["FXUSDCAD"]["v"])
                    for r in payload["observations"] if "v" in r.get("FXUSDCAD", {})}, name="FXUSDCAD")
    fx.index = pd.to_datetime(fx.index)
    return credit, fx.sort_index(), manifest

def synthetic_data(n=5000, days=1000, seed=42):
    """Generated observations; not market/client data or claimed business outcomes."""
    rng = np.random.default_rng(seed)
    limit = rng.lognormal(11.3, .55, n)
    latent = rng.normal(size=n)
    df = pd.DataFrame({"ID": np.arange(n), "LIMIT_BAL": limit, "AGE": rng.integers(21, 70, n),
                       "SEX": rng.integers(1, 3, n)})
    for i, key in enumerate(FEATURES[1:7], 1):
        df[key] = np.clip(np.rint(.5 * latent + rng.normal(0, .8, n)), -2, 5)
        df[f"BILL_AMT{i}"] = limit * np.clip(rng.beta(2, 4, n) + .18 * latent, 0, 1.5)
        df[f"PAY_AMT{i}"] = df[f"BILL_AMT{i}"] * rng.beta(2, 5, n)
    p = expit(-2 + .9 * df["PAY_0"] + 2.0 * (df["BILL_AMT1"]/limit) + .3 * latent)
    df[TARGET] = rng.binomial(1, p)
    r = np.zeros(days)
    h = 0.00004
    for i in range(1, days):
        h = 0.000002 + .1 * r[i-1]**2 + .85*h
        r[i] = np.sqrt(h) * rng.standard_t(7) * np.sqrt(5/7)
    fx = pd.Series(1.3*np.exp(np.cumsum(r)), index=pd.bdate_range("2019-01-01", periods=days),
                   name="FXUSDCAD")
    return df, fx, {"generator": "synthetic_data", "seed": seed, "credit_rows": n, "market_days": days}
