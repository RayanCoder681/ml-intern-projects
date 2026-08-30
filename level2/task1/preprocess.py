"""Prétraitement du jeu churn télécom (Level 2 Task 1).

Conçu pour : charger, nettoyer, splitter, encoder sans fuite,
puis standardiser via un ColumnTransformer.

Utilisation dans le notebook ::

    from preprocess import preprocess_churn

    X_train, X_test, y_train, y_test, preprocessor = preprocess_churn()
    X_train_pret = preprocessor.fit_transform(X_train)
    X_test_pret = preprocessor.transform(X_test)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_URL = Path(__file__).resolve().parents[2] / "Data Set For Task" / "Churn Prdiction Data" / "churn-bigml-80.csv"

CHARGE_COLUMNS = [
    "Total day charge",
    "Total eve charge",
    "Total night charge",
    "Total intl charge",
]


def _load_churn(data_url: str | Path) -> pd.DataFrame:
    data = pd.read_csv(data_url)
    data.columns = data.columns.str.strip()
    if "Churn" in data.columns:
        data["Churn"] = data["Churn"].astype(str).str.strip()
    return data


def _frequency_encode_from_train(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mappe chaque catégorie à sa fréquence **calculée sur le train uniquement**."""
    X_train = X_train.copy()
    X_test = X_test.copy()
    for col in columns:
        if col not in X_train.columns:
            continue
        freq = X_train[col].value_counts()
        new_name = f"{col}_frequency".replace(" ", "_")
        X_train[new_name] = X_train[col].map(freq)
        X_test[new_name] = X_test[col].map(freq).fillna(0)
        X_train = X_train.drop(columns=[col])
        X_test = X_test.drop(columns=[col])
    return X_train, X_test


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_features),
            ("cat", cat_pipeline, categorical_features),
        ]
    )


def preprocess_churn(
    data_url: str | Path | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
    drop_charge_columns: bool = True,
):
    """Charge le churn, split stratifié, encodage fréquence (train only), pipeline sklearn.

    Returns
    -------
    X_train, X_test, y_train, y_test, preprocessor
        ``preprocessor`` n'est **pas** encore fitté : faire
        ``fit_transform`` sur le train puis ``transform`` sur le test.
    """
    url = Path(data_url) if data_url is not None else DEFAULT_URL
    data = _load_churn(url)

    y = data["Churn"]
    X = data.drop(columns=["Churn"])

    if drop_charge_columns:
        X = X.drop(columns=CHARGE_COLUMNS, errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train, X_test = _frequency_encode_from_train(
        X_train, X_test, columns=["State", "Area code"]
    )

    categorical_features = [
        col for col in ["International plan", "Voice mail plan"] if col in X_train.columns
    ]
    numeric_features = [
        col for col in X_train.columns if col not in categorical_features
    ]

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    return X_train, X_test, y_train, y_test, preprocessor
