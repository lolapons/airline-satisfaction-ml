"""Funciones de evaluación e integración (responsable: Andrés).

Lee lo que exportan Patricia y Angela:
- Angela (notebook 03): cada modelo final como Pipeline completo (preprocesado + clasificador)
  entrenado con X_train en ``results/models/03_<modelo>.joblib``, la lista de ficheros en
  ``results/metrics/03_modelos_finales.csv`` (columnas ``modelo`` y ``archivo``), el mejor en
  ``results/models/03_mejor_modelo.joblib`` y la tabla de validación cruzada en
  ``results/metrics/03_cv_modelos_optimizados.csv`` (columnas ``modelo`` y ``cv_roc_auc``).
- Patricia (notebook 02): ``results/metrics/segmentos.csv`` con columnas ``indice`` (índice de la fila
  tras ``load_prepared``), ``split`` (train/test) y ``segmento``.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import METRICS, ROOT, SEED

MODELS = ROOT / "results" / "models"
CV_FILE = METRICS / "03_cv_modelos_optimizados.csv"
FINALES_FILE = METRICS / "03_modelos_finales.csv"
BEST_FILE = MODELS / "03_mejor_modelo.joblib"
SEGMENTOS_FILE = METRICS / "segmentos.csv"


# ---------------------------------------------------------------- carga de artefactos
def load_cv_table(path=CV_FILE):
    """Tabla de CV de Angela, con la columna del ROC-AUC renombrada a ``roc_auc_cv``."""
    if not path.exists():
        return None
    return pd.read_csv(path).rename(columns={"cv_roc_auc": "roc_auc_cv"})


def load_supervised_models(finales=FINALES_FILE, folder=MODELS):
    """{nombre: pipeline} con los modelos finales de Angela cuyo fichero esté disponible."""
    if not finales.exists():
        return {}
    tabla = pd.read_csv(finales)
    return {fila.modelo: joblib.load(folder / fila.archivo)
            for fila in tabla.itertuples() if (folder / fila.archivo).exists()}


def best_model_name(cv_table):
    """Mejor modelo por ROC-AUC en validación cruzada (nunca por el hold-out), igual que Angela."""
    return cv_table.sort_values("roc_auc_cv", ascending=False)["modelo"].iloc[0]


def ensure_best_model(models, best_name, path=BEST_FILE):
    """Si el fichero propio del mejor modelo no está, se usa 03_mejor_modelo.joblib."""
    if best_name not in models and path.exists():
        models[best_name] = joblib.load(path)
    return models


def load_test_segments(X_test, path=SEGMENTOS_FILE):
    """Segmento de Patricia para cada fila del hold-out, alineado por índice.

    Falla con un mensaje claro si los índices no cuadran (señal de que Patricia y Andrés no usan la
    misma limpieza/partición).
    """
    seg = pd.read_csv(path)
    seg = seg[seg["split"] == "test"].set_index("indice")["segmento"]
    out = seg.reindex(X_test.index)
    if out.isna().any():
        raise ValueError(f"{out.isna().sum()} filas del hold-out sin segmento: "
                         "¿Patricia usó la misma versión de src/preprocessing.py?")
    return out.astype(int).rename("segmento")


# ---------------------------------------------------------------- métricas
def get_scores(model, X):
    """Puntuación continua para ROC-AUC: probabilidad si existe, si no decision_function
    (p. ej. LinearSVC no da probabilidades)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def classification_metrics(y_true, y_pred, scores=None):
    m = {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
    }
    # ROC-AUC solo existe si en el grupo hay ejemplos de las dos clases
    if scores is not None and len(np.unique(y_true)) == 2:
        m["roc_auc"] = roc_auc_score(y_true, scores)
    return m


def error_type(y_true, y_pred):
    """Etiqueta cada fila como VP, VN, FP o FN."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = np.where(y_true == 1, np.where(y_pred == 1, "VP", "FN"),
                   np.where(y_pred == 1, "FP", "VN"))
    return pd.Series(out, name="tipo")


def bootstrap_auc(y_true, scores, n_boot=200, seed=SEED):
    """Intervalo de confianza del 95 % del ROC-AUC por bootstrap.

    Sirve para no sobreinterpretar diferencias entre segmentos pequeños.
    """
    rng = np.random.default_rng(seed)
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) == 2:
            aucs.append(roc_auc_score(y_true[idx], scores[idx]))
    if not aucs:
        return np.nan, np.nan
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def metrics_by_group(y_true, y_pred, scores, groups, n_boot=200):
    """Métricas del modelo y tasa real/predicha de satisfacción en cada grupo."""
    df = pd.DataFrame({"y": np.asarray(y_true), "pred": np.asarray(y_pred),
                       "score": np.asarray(scores), "g": np.asarray(groups)})
    filas = []
    for g, d in df.groupby("g"):
        m = classification_metrics(d["y"], d["pred"], d["score"])
        lo, hi = bootstrap_auc(d["y"], d["score"], n_boot=n_boot)
        m.update({
            "segmento": g,
            "pct_pasajeros": len(d) / len(df),
            "tasa_satisfaccion_real": d["y"].mean(),
            "tasa_satisfaccion_predicha": d["pred"].mean(),
            "tasa_error": 1 - m["accuracy"],
            "roc_auc_ic_inf": lo,
            "roc_auc_ic_sup": hi,
        })
        filas.append(m)
    return pd.DataFrame(filas).set_index("segmento")


def standardized_diff(a, b):
    """Diferencia de medias estandarizada (d de Cohen) entre dos grupos, por columna.

    Permite comparar variables con escalas distintas (minutos de retraso vs valoraciones 1-5).
    """
    pooled = np.sqrt((a.var() + b.var()) / 2).replace(0, np.nan)
    return (a.mean() - b.mean()) / pooled


def confusion_counts(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=[0, 1])
