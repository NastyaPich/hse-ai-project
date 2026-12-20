"""Сборка артефакта выбранной в ML.ipynb модели. Запуск из корня проекта."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from service.inference import HOUSING
from src import build_dataset, clean


def train_model(source: Path) -> Pipeline:
    frame = pd.read_csv(source)
    duplicates = [c for c in [*build_dataset.RAW, "price"] if c != "ID"]
    frame = frame.drop_duplicates(duplicates)
    ok = ~frame.duplicated(["fullAddress", "sale_year", "sale_month"], keep=False)
    area = frame.floorAreaSqM
    ok &= area.isna() | (area.gt(10) & area.lt(499)
                        & (~frame.pt_group.eq("Flat") | area.le(300)))
    for column in HOUSING[1:]:
        x = frame[column]
        ok &= x.isna() | (x.between(1, 9) & x.eq(x.round()))
    ok &= frame.sale_month.between(1, 12) & frame.sale_month.eq(frame.sale_month.round())
    for column, low, high in [("latitude", 51.28, 51.70), ("longitude", -0.52, 0.34)]:
        ok &= frame[column].isna() | frame[column].between(low, high)
    ok &= frame.price.between(20_000, 20_000_000, inclusive="left")
    ok &= area.isna() | (frame.price / area).between(300, 40_000)
    training = frame.loc[ok]
    training, _ = clean.fill_missing(training, training.iloc[:0])
    for column in clean.NUM_FILL + clean.CAT_FILL:
        training[column] = training[f"{column}_filled"]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), [*HOUSING, "sale_year"]),
        ("extra", Pipeline([
            ("fill", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), [c for c in build_dataset.KEEP if c != "borough"]),
        ("cat", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encode", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), ["pt_group", "tenure", "currentEnergyRating", "outcode", "sale_month", "borough"]),
        ("missing", "passthrough", [f"{c}_missing" for c in HOUSING]),
    ], sparse_threshold=1.0)
    model = Pipeline([("preprocess", preprocessor), ("model", Ridge(alpha=1000, solver="lsqr"))])
    model.fit(training.drop(columns="price"), np.log(training.price))
    print(f"Ridge: {len(training):,} обучающих сделок")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/processed/train_final.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/service_ridge.joblib"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(train_model(args.train), args.output, compress=3)
