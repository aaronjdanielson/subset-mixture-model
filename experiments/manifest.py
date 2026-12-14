"""
Single-source results manifest.

Every table, figure annotation, and prose number in the paper is generated from
files under results_manifest/. This is the structural fix for the reviewer's
central complaint (numbers disagreeing across text/figures/tables): the tables
and figures read from here, and check_consistency.py asserts agreement.

Layout (parquet where pyarrow is available, else csv):
  results_manifest/
    metrics.parquet          per (dataset, method, seed, split) metric row
    weights.parquet          per (dataset, seed, subset) learned weight
    weight_diagnostics.parquet   per (dataset, seed) H / N_eff / HHI / M_k
    calibration.parquet      per (dataset, method, nominal) empirical coverage
    ablation_*.parquet       ablation tables
    mechanism.parquet, continuous.parquet, synthetic.parquet
    figure_sources/<fig>.csv exact data behind each figure
    *.yaml / *.json          datasets, model configs, preprocessing, claims
"""

import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results_manifest"

try:
    import yaml
    _HAS_YAML = True
except Exception:
    _HAS_YAML = False


def _ensure():
    MANIFEST.mkdir(parents=True, exist_ok=True)


def _write_table(df, stem):
    _ensure()
    try:
        p = MANIFEST / f"{stem}.parquet"
        df.to_parquet(p, index=False)
        # remove a stale csv twin if present
        (MANIFEST / f"{stem}.csv").unlink(missing_ok=True)
        return p
    except Exception:
        p = MANIFEST / f"{stem}.csv"
        df.to_csv(p, index=False)
        return p


def read_table(stem):
    """Read a manifest table by stem (tries parquet then csv). None if absent."""
    for suffix, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        p = MANIFEST / f"{stem}{suffix}"
        if p.exists():
            return reader(p)
    return None


def append_table(rows, stem, keys=None):
    """
    Append rows (list-of-dicts or DataFrame) to a manifest table, de-duplicating
    on `keys` (keeping the latest) so re-running a stage overwrites its own rows.
    """
    new = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    cur = read_table(stem)
    if cur is not None and len(cur):
        df = pd.concat([cur, new], ignore_index=True)
        if keys:
            df = df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    else:
        df = new
    return _write_table(df, stem)


def write_table(df, stem):
    """Overwrite a manifest table wholesale."""
    return _write_table(df if isinstance(df, pd.DataFrame) else pd.DataFrame(df), stem)


def write_figure_source(name, df):
    """Persist the exact data behind a figure to figure_sources/<name>.csv."""
    d = MANIFEST / "figure_sources"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.csv"
    (df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)).to_csv(p, index=False)
    return p


def read_figure_source(name):
    p = MANIFEST / "figure_sources" / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def write_config(name, obj):
    """Persist a config as yaml (if available) or json."""
    _ensure()
    if _HAS_YAML and name.endswith((".yaml", ".yml")):
        (MANIFEST / name).write_text(yaml.safe_dump(obj, sort_keys=False))
        return MANIFEST / name
    stem = name.rsplit(".", 1)[0]
    p = MANIFEST / f"{stem}.json"
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def read_config(name):
    for cand in (MANIFEST / name,
                 MANIFEST / f"{name.rsplit('.', 1)[0]}.json",
                 MANIFEST / f"{name.rsplit('.', 1)[0]}.yaml"):
        if cand.exists():
            txt = cand.read_text()
            if cand.suffix in (".yaml", ".yml") and _HAS_YAML:
                return yaml.safe_load(txt)
            return json.loads(txt)
    return None


def storage_format():
    """Report whether parquet is usable (informational)."""
    try:
        pd.DataFrame({"a": [1]}).to_parquet(MANIFEST / "._probe.parquet")
        (MANIFEST / "._probe.parquet").unlink(missing_ok=True)
        return "parquet"
    except Exception:
        return "csv"
