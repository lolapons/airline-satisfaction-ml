# Predicting Airline Satisfaction — ML Challenge

Trabajo en grupo del módulo **Aprendizaje Supervisado y No Supervisado** (curso 2026/2027).
Challenge nº 8: predecir si un pasajero queda **satisfecho** con su vuelo a partir de datos del
vuelo y de su valoración de los servicios, y **segmentar a los pasajeros** para entender en qué
grupos funciona mejor o peor el modelo.

- **Datos:** [Kaggle Playground Series S6E10](https://www.kaggle.com/competitions/playground-series-s6e10)
- **Problema principal:** supervisado · clasificación binaria (métrica principal: ROC-AUC)
- **Problema complementario:** no supervisado · clustering de pasajeros (K-Means + PCA)

## Equipo y reparto

| Nombre | Rol | Notebook | Informe |
|---|---|---|---|
| Lola | Datos, EDA y preprocesado base | `01_eda_preprocesado` | §2, §3 |
| Patricia | No supervisado: clustering de pasajeros | `02_clustering` | §4, §5 (clustering) |
| Angela | Supervisado: modelado y optimización | `03_modelado_supervisado` | §4 (supervisado) |
| Andrés | Evaluación, integración y conclusiones | `04_evaluacion_integracion` | §5, §6 |

## Estructura

```
airline-satisfaction-ml/
├── data/                  # Datos (no se suben) + instrucciones de descarga
│   ├── raw/               # train.csv, test.csv de Kaggle
│   └── processed/         # salidas intermedias
├── notebooks/
│   ├── 01_eda_preprocesado.ipynb        # Lola · fases 4.2 y 4.3
│   ├── 02_clustering.ipynb              # Patricia · 4.4 no supervisado + 4.6
│   ├── 03_modelado_supervisado.ipynb    # Angela · 4.4 supervisado + 4.5
│   └── 04_evaluacion_integracion.ipynb  # Andrés · 4.6 y 4.7
├── src/                   # Código común que importan los notebooks (config, preprocesado, evaluación)
├── results/
│   ├── figures/           # Gráficos para informe y defensa
│   ├── metrics/           # Métricas y tablas en CSV/JSON
│   └── models/            # Mejor modelo entrenado (.joblib)
├── README.md
└── requirements.txt
```

## Cómo ejecutarlo

```bash
git clone https://github.com/lolapons/airline-satisfaction-ml.git
cd airline-satisfaction-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Descargar los datos siguiendo data/README.md
jupyter lab
```

Ejecutar los notebooks **en orden** (01 → 04). Todo usa la semilla `SEED = 42` de `src/config.py`.

## Resultados principales

| Modelo | ROC-AUC (CV) | ROC-AUC (hold-out) | F1 (hold-out) |
|---|---|---|---|
| Dummy | 0,500 | 0,500 | 0,000 |
| Regresión Logística | 0,934 | 0,935 | 0,868 |
| SVM lineal | 0,934 | 0,935 | 0,868 |
| SVM RBF | 0,943 | 0,944 | 0,895 |
| Random Forest | **0,951** | **0,955** | **0,910** |

CV: validación cruzada estratificada de 5 folds con los hiperparámetros optimizados, sobre una submuestra
de 30.000 filas del train (20.000 en el SVM RBF). Hold-out: 20 % reservado (139.927 pasajeros).
Fuente: `results/metrics/03_cv_modelos_optimizados.csv` (Dummy: `03_cv_modelos_por_defecto.csv`) y
`results/metrics/04_metricas_holdout.csv`.

- **Mejor modelo:** Random Forest (`n_estimators=100`, `max_depth=20`, `max_features='sqrt'`,
  `min_samples_leaf=5`), con ROC-AUC 0,955 en el hold-out.
- **Segmentos** (K-Means, k = 2; silhouette 0,168, Davies-Bouldin 2,12): *S0 · Eco, poco satisfecho*
  (42,8 % del hold-out, 13,1 % satisfechos) y *S1 · Business, muy satisfecho* (57,2 %, 67,8 % satisfechos).
- **Análisis por segmento:** ROC-AUC 0,861 en S0 (IC 95 %: 0,855–0,866) frente a 0,941 en S1 (0,938–0,943),
  y recall de 0,502 en S0. El punto ciego del modelo son los pasajeros satisfechos de Eco.
