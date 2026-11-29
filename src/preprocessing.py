"""Preprocesado común que usan todos los notebooks (responsable: P1).

Si cambias algo aquí, avisa al grupo: afecta a clustering, modelos y evaluación.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COL, SEED, TARGET, TEST_SIZE, TRAIN_FILE


def load_train(path=TRAIN_FILE):
    return pd.read_csv(path)


def clean(df):
    """Limpieza que no aprende de los datos (segura antes del split)."""
    df = df.drop_duplicates()
    # TODO P1: inconsistencias detectadas en el EDA (p. ej. valoraciones 0 = "no aplica")
    return df


def split_features_target(df):
    X = df.drop(columns=[c for c in (TARGET, ID_COL) if c in df.columns])
    y = df[TARGET]
    if y.dtype == object:
        # TODO P1: confirmar la etiqueta positiva con los valores reales
        y = (y.str.lower().str.strip() == "satisfied").astype(int)
    return X, y


def split_data(X, y):
    """Hold-out estratificado. El test no se toca hasta la evaluación final (P4)."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def get_column_types(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return numeric, categorical


def build_preprocessor(X):
    """Imputación + escalado de numéricas y One-Hot de categóricas.

    Se ajusta solo con train dentro de un Pipeline para evitar fuga de datos.
    """
    numeric, categorical = get_column_types(X)
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])


def load_prepared():
    """Atajo para P2/P3/P4: devuelve X_train, X_test, y_train, y_test ya limpios."""
    df = clean(load_train())
    X, y = split_features_target(df)
    return split_data(X, y)
