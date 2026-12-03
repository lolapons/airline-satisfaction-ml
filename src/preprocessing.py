"""Preprocesado común que usan todos los notebooks (responsable: Lola).

Si cambias algo aquí, avisa al grupo: afecta a clustering, modelos y evaluación.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import ID_COL, SEED, TARGET, TEST_SIZE, TRAIN_FILE

# Variables que no entran al modelo: Departure Delay repite la información de
# Arrival Delay (correlación 0,84, ver EDA sección 5)
COLS_REDUNDANTES = ["Departure Delay in Minutes"]

# Retrasos: cola muy larga -> log1p antes de escalar (ver EDA sección 6)
COLS_LOG = ["Departure Delay in Minutes", "Arrival Delay in Minutes"]


def load_train(path=TRAIN_FILE):
    """Lee el train.csv de Kaggle."""
    return pd.read_csv(path)


def clean(df):
    """Limpieza que no aprende de los datos (segura antes del split)."""
    # Duplicados comparando todas las columnas menos id (cada fila tiene un id distinto)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != ID_COL])
    # Valoraciones con 0 = "no aplica": se pasan a NaN y luego el imputador del pipeline
    # las rellena con la mediana aprendida solo en train (ver build_preprocessor)
    cols_valoraciones = df.columns[3:16]  # de "Inflight wifi service" a "Cleanliness"
    df[cols_valoraciones] = df[cols_valoraciones].replace(0, np.nan)
    # Nulos de Arrival Delay: se rellenan con el retraso de salida del mismo pasajero
    # (dato de la propia fila, no aprende del resto del dataset)
    df["Arrival Delay in Minutes"] = df["Arrival Delay in Minutes"].fillna(
        df["Departure Delay in Minutes"]
    )
    return df


def split_features_target(df):
    """Separa X (variables de entrada) e y (satisfaction). Quita id y las variables redundantes."""
    X = df.drop(columns=[c for c in (TARGET, ID_COL, *COLS_REDUNDANTES) if c in df.columns])
    y = df[TARGET].astype(int)  # satisfaction viene como True/False -> 1 = satisfecho
    return X, y


def split_data(X, y):
    """Hold-out estratificado. El test no se toca hasta la evaluación final (Andrés)."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def get_column_types(X):
    """Devuelve las columnas numéricas y las categóricas (texto)."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return numeric, categorical


def build_preprocessor(X):
    """Imputación + escalado de numéricas (log1p en los retrasos) y One-Hot de categóricas.

    Se ajusta solo con train dentro de un Pipeline para evitar fuga de datos.
    """
    numeric, categorical = get_column_types(X)
    log_cols = [c for c in COLS_LOG if c in numeric]
    numeric = [c for c in numeric if c not in log_cols]
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    log_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # log(1 + x)
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric),
        ("log", log_pipe, log_cols),
        ("cat", cat_pipe, categorical),
    ])


def load_prepared():
    """Atajo para Patricia/Angela/Andrés: devuelve X_train, X_test, y_train, y_test ya limpios."""
    df = clean(load_train())
    X, y = split_features_target(df)
    return split_data(X, y)
