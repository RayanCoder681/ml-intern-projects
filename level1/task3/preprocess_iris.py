"""Prétraitement Iris : nettoyage, split, scaling, encodage optionnel de la cible.

Les features Iris sont toutes numériques. On n'encode pas ``species`` dans X
(c'est la cible). ``fit`` des transformateurs se fait uniquement sur le train.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

DEFAULT_URL = Path(__file__).resolve().parents[2] / "Data Set For Task" / "1) iris.csv"


def load_iris(data_url: str | Path | None = None) -> pd.DataFrame:
    url = Path(data_url) if data_url is not None else DEFAULT_URL
    iris = pd.read_csv(url)
    iris.columns = iris.columns.str.strip()
    if "species" in iris.columns:
        iris["species"] = iris["species"].astype(str).str.strip()
    return iris


def missing_value_report(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "missing_values": frame.isna().sum(),
            "pourcentage": (frame.isna().mean() * 100).round(2),
        }
    )


def build_numeric_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", num_pipeline, numeric_features)],
        remainder="drop",
    )


def preprocess_iris(
    data_url: str | Path | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    encode_target: str = "label",
    scale: bool = True,
):
    """Prépare Iris pour un modèle supervisé.

    Parameters
    ----------
    encode_target :
        - ``"label"`` : y en entiers 0/1/2 (KNN, SVM, forêt)
        - ``"onehot"`` : y en matrice binaire (démo L1T1 uniquement)
        - ``"none"``   : y en texte (arbres : plus lisible avec plot_tree)
    scale :
        True pour KNN / SVM / logistique. False pour les arbres
        (le scaling ne change pas les splits mais alourdit la lecture).

    Returns
    -------
    X_train, X_test, y_train, y_test
        Scalers / encodeurs fittés sur le **train** seulement.
        Ne jamais appliquer le pipeline de X sur y.
    """
    if encode_target not in {"label", "onehot", "none"}:
        raise ValueError("encode_target must be 'label', 'onehot' or 'none'")

    iris = load_iris(data_url)
    if iris.isna().any().any():
        numeric_cols = iris.select_dtypes(include="number").columns
        iris[numeric_cols] = iris[numeric_cols].fillna(iris[numeric_cols].median())
        iris = iris.dropna(subset=["species"])

    X = iris.drop(columns=["species"])
    y = iris["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    preprocessor = build_numeric_preprocessor(numeric_features)

    if scale:
        X_train_out = preprocessor.fit_transform(X_train)
        X_test_out = preprocessor.transform(X_test)
    else:
        X_train_out, X_test_out = X_train, X_test

    if encode_target == "label":
        encoder = LabelEncoder()
        y_train_out = encoder.fit_transform(y_train)
        y_test_out = encoder.transform(y_test)
    elif encode_target == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        y_train_out = encoder.fit_transform(y_train.to_frame())
        y_test_out = encoder.transform(y_test.to_frame())
    else:
        y_train_out, y_test_out = y_train, y_test

    return X_train_out, X_test_out, y_train_out, y_test_out
