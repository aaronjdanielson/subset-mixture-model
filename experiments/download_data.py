"""
Download every dataset used in the paper and build its splits in data/.

    python experiments/download_data.py                  # everything except NBA (a minute)
    python experiments/download_data.py nba              # NBA attendance (two to three hours)
    python experiments/download_data.py diamonds sgemm   # selected datasets

  name                  rows     source
  bike_sharing          731      UCI 275, day.csv
  student_performance   357      UCI 320, student-mat.csv, final grade above zero
  ames_housing          1,460    OpenML 42165, five features
  ames_hd               1,460    OpenML 42165, fourteen features
  diamonds              53,940   ggplot2, from the seaborn-data repository
  diamonds_mixed        53,940   the same with carat, depth, and table
  forest_fires          517      UCI 162
  sgemm                 241,600  OpenML 44961
  black_friday          166,821  OpenML 41540
  nba                   12,220   NBA.com, one request per game (experiments/download_nba.py)

Each file is compared with the SHA-256 checksum of the file used in the paper. A dataset
that is already present is checked and left alone. NBA attendance has no checksum: the
league corrects individual figures (see download_nba.py).
"""

import argparse
import hashlib
import io
import pathlib
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED = 42
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
OPENML = "https://data.openml.org/datasets/0004/"
CHECKSUMS = {
    "bike_sharing/train.csv":
        "75739eec3f04aa32fc73dfc9a91e69bc0460e618608e64cf635a27eac5efc2b7",
    "bike_sharing/val.csv":
        "57e81cf1bdf691a181acd491ca20fb085cbeac40119b7fd4d9dc0ae48878cc03",
    "bike_sharing/test.csv":
        "11a07ae20c8d4662197b06328123a50c75b8d93ce1772a2deb0069711f510ac5",
    "student_performance/train.csv":
        "e2f1f520a3552a6e6c9590a0f70872d1d98eba6c70c64682f92166922968d7d6",
    "student_performance/val.csv":
        "6fc1cf9942fb7300603919ec20c69996619af2f63a4e9f87f19cb6dd45922f46",
    "student_performance/test.csv":
        "0082cde24299ff6eba97d16c492ee4aa6f7eb3758978c8327effac459874230c",
    "ames_housing/train.csv":
        "fa4a0a609e7d9748b1c23d69becb0b9649f4a0c79393f23ad75914f3fd866432",
    "ames_housing/val.csv":
        "3e7ca3964150164b5b1364338304df31bb9956f66e133373892a0c9614fe01cd",
    "ames_housing/test.csv":
        "91cc89babd839d3a3dd8b90d34a8d062fe4984af7e723e90936f81298442b1c3",
    "ames_hd/train.csv":
        "0fd05ff75bbca47dc694752e4a62a7c8c2884f6403c3bb1fed843ed89e41fa78",
    "ames_hd/val.csv":
        "55e7485cbd3fb1a3fd7a7594cf9bc978c92993e584aeaa127a297b66343b3209",
    "ames_hd/test.csv":
        "41eb8395637a3a1231b4e95dc586ed296c8dc7bb585e2e3909a050ef3b238a11",
    "diamonds/train.csv":
        "3420037d909ab145bc434d13bc0d779d674c28ff8e87b13e6fcff30253f89a64",
    "diamonds/val.csv":
        "2128ab567f27148188ac38372fbfd96c71e980821088c4c26912cd0e0aa2b8ef",
    "diamonds/test.csv":
        "a0b436bf6844f2ad4529875aa5170048972d04838f1174340d5241d8646b1229",
    "diamonds_mixed/train.csv":
        "e5b3635e76b23276d788bd95f793f6c5a78e641ad6c6d2708961ae2de3e258fa",
    "diamonds_mixed/val.csv":
        "862b7cbf04c7f3a5199ed652fc37b5f993351a6ab9b276d84971f6e57375fe24",
    "diamonds_mixed/test.csv":
        "49d428e359c670291bfe0dc166ec569ccf4aa9568ffdb84758adac975a546970",
    "forest_fires/train.csv":
        "2ea72dc087ed4bcc055b87ce7c9327ba33eb0cb494fc136c421ab44b27b06d55",
    "forest_fires/val.csv":
        "3fe5705367862c681ca37ccaeef1e41c08a0e467037d17fe8293395ded044405",
    "forest_fires/test.csv":
        "9816e1689ceb1546df75423143cfa20f91b9d313bbd719efa85735ad5d0b8d06",
    "sgemm/sgemm.parquet":
        "fec2291004e57ab4cc407d10877742794e330f8f84e01bbd944521ce44413640",
    "black_friday/black_friday.parquet":
        "ad576e8ea12fe8ecbe33f9743820f6e8c4e334b118a4c916748e45f95634bd54",
}


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def encode(df, cats, train):
    """Integer codes from the training split; a value absent from it becomes -1."""
    df = df.copy()
    for c in cats:
        dtype = pd.CategoricalDtype(train[c].astype("category").cat.categories)
        df[c] = df[c].astype(dtype).cat.codes
    return df


def split(df, cats):
    """Random 70/15/15 split, integer-coded: {file name: frame}."""
    from sklearn.model_selection import train_test_split
    rest, test = train_test_split(df, test_size=0.15, random_state=SEED)
    train, val = train_test_split(rest, test_size=0.15 / 0.85, random_state=SEED)
    return {f"{k}.csv": encode(d, cats, train)
            for k, d in (("train", train), ("val", val), ("test", test))}


def bike_sharing():
    z = zipfile.ZipFile(io.BytesIO(fetch(UCI + "00275/Bike-Sharing-Dataset.zip")))
    df = pd.read_csv(z.open("day.csv"))
    cats = ["season", "holiday", "weekday", "weathersit", "workingday"]
    df["log_cnt"] = np.log1p(df["cnt"])
    df["season_label"] = df["season"].map({1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"})
    df["weathersit_label"] = df["weathersit"].map(
        {1: "Clear", 2: "Mist", 3: "Light_precip", 4: "Heavy_precip"})
    return split(df[cats + ["log_cnt", "season_label", "weathersit_label"]], cats)


def student_performance():
    z = zipfile.ZipFile(io.BytesIO(fetch(UCI + "00320/student.zip")))
    df = pd.read_csv(z.open("student-mat.csv"), sep=";")
    cats = ["school", "sex", "address", "Mjob", "Fjob"]
    return split(df.loc[df["G3"] > 0, cats + ["G3"]].dropna(), cats)


def _ames(cats, fill):
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=42165, as_frame=True, parser="auto").frame.copy()
    for c in fill:                          # missing means that the house has no such feature
        df[c] = df[c].fillna("None").astype(str)
    df["log_price"] = np.log(df["SalePrice"].astype(float))
    return split(df[cats + ["log_price"]].dropna(), cats)


def ames_housing():
    return _ames(["Neighborhood", "BldgType", "HouseStyle", "Foundation", "GarageType"],
                 ["GarageType"])


def ames_hd():
    cats = ["ExterQual", "BsmtQual", "KitchenQual", "GarageFinish", "GarageType", "Foundation",
            "HeatingQC", "BsmtFinType1", "MasVnrType", "MSZoning", "BsmtExposure", "CentralAir",
            "HouseStyle", "SaleCondition"]
    return _ames(cats, cats)


def _diamonds():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"
    df = pd.read_csv(io.BytesIO(fetch(url)))
    return df.assign(log_price=np.log(df["price"].astype(float)))


def diamonds():
    df = _diamonds()
    levels = {"cut": ["Ideal", "Premium", "Very Good", "Good", "Fair"], "color": list("DEFGHIJ"),
              "clarity": ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"]}
    for c, v in levels.items():
        df[c] = pd.Categorical(df[c], v)
    return split(df[list(levels) + ["log_price"]], list(levels))


def diamonds_mixed():
    """This file was split by a different shuffle from the others."""
    cats = ["cut", "color", "clarity"]
    df = _diamonds()[cats + ["carat", "depth", "table", "log_price"]]
    df = df.iloc[np.random.default_rng(0).permutation(len(df))]
    a, b = int(0.70 * len(df)), int(0.85 * len(df))
    return {k: encode(d, cats, df) for k, d in (("train.csv", df[:a]), ("val.csv", df[a:b]),
                                                ("test.csv", df[b:]))}


def forest_fires():
    df = pd.read_csv(io.BytesIO(fetch(UCI + "forest-fires/forestfires.csv")))
    cats = ["month", "day", "X", "Y"]
    df[["X", "Y"]] = df[["X", "Y"]].astype(str)
    df["log_area"] = np.log1p(df["area"])
    return split(df[cats + ["log_area"]].dropna(), cats)


def sgemm():
    return {"sgemm.parquet": fetch(OPENML + "44961/dataset_44961.pq")}


def black_friday():
    return {"black_friday.parquet": fetch(OPENML + "41540/dataset_41540.pq")}


BUILDERS = {f.__name__: f for f in (bike_sharing, student_performance, ames_housing, ames_hd,
                                    diamonds, diamonds_mixed, forest_fires, sgemm, black_friday)}


def files_of(name, data):
    if name in ("sgemm", "black_friday"):
        return [data / "large" / f"{name}.parquet"]
    return [data / name / f"{s}.csv" for s in ("train", "val", "test")]


def check(name, data):
    """Whether every file of a dataset is byte-identical to the one used in the paper."""
    bad = [p.name for p in files_of(name, data)
           if hashlib.sha256(p.read_bytes()).hexdigest() != CHECKSUMS.get(f"{name}/{p.name}")]
    print(f"{name}: " + (f"DIFFERS from the paper's data: {', '.join(bad)}" if bad
                         else "matches the paper's data"), flush=True)
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="name", help="datasets (default: all except nba)")
    ap.add_argument("--data", type=pathlib.Path, default=ROOT / "data", help="output folder")
    a = ap.parse_args()
    unknown = set(a.names) - set(BUILDERS) - {"nba"}
    if unknown:
        ap.error(f"unknown dataset: {', '.join(sorted(unknown))}")
    ok = True
    for name in [n for n in a.names if n != "nba"] or ([] if a.names else list(BUILDERS)):
        paths = files_of(name, a.data)
        if not all(p.exists() for p in paths):
            made = BUILDERS[name]()
            paths[0].parent.mkdir(parents=True, exist_ok=True)
            for p in paths:
                d = made[p.name]
                p.write_bytes(d if isinstance(d, bytes) else d.to_csv(index=False).encode())
        ok &= check(name, a.data)
    if "nba" in a.names:
        sys.path.insert(0, str(ROOT / "experiments"))
        import download_nba
        download_nba.download(a.data / "nba")
    if not ok:
        sys.exit("Some files differ from those used in the paper, so its numbers will not "
                 "be reproduced exactly.")


if __name__ == "__main__":
    main()
