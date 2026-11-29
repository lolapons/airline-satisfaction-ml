# Predicting Airline Satisfaction — ML Challenge

Trabajo en grupo del módulo **Aprendizaje Supervisado y No Supervisado** (curso 2026/2027).
Challenge nº 8: predecir si un pasajero queda **satisfecho** con su vuelo a partir de datos del
vuelo y de su valoración de los servicios, y **segmentar a los pasajeros** para entender en qué
grupos funciona mejor o peor el modelo.

- **Datos:** [Kaggle Playground Series S6E10](https://www.kaggle.com/competitions/playground-series-s6e10)
- **Problema principal:** supervisado · clasificación binaria (métrica principal: ROC-AUC)
- **Problema complementario:** no supervisado · clustering de pasajeros (K-Means + PCA)

> 📌 Antes de nada, lee las [**NORMAS.md**](NORMAS.md) del proyecto.

## Equipo y reparto

| Persona | Nombre | Rol | Notebook | Informe |
|---|---|---|---|---|
| P1 | _(nombre)_ | Datos, EDA y preprocesado base | `01_eda_preprocesado` | §2, §3 |
| P2 | _(nombre)_ | No supervisado: clustering de pasajeros | `02_clustering` | §4, §5 (clustering) |
| P3 | _(nombre)_ | Supervisado: modelado y optimización | `03_modelado_supervisado` | §4 (supervisado) |
| P4 | _(nombre)_ | Evaluación, integración y conclusiones | `04_evaluacion_integracion` | §5, §6 |

## Estructura

```
airline-satisfaction-ml/
├── data/                  # Datos (no se suben) + instrucciones de descarga
│   ├── raw/               # train.csv, test.csv de Kaggle
│   └── processed/         # salidas intermedias
├── notebooks/
│   ├── 01_eda_preprocesado.ipynb        # P1 · fases 4.2 y 4.3
│   ├── 02_clustering.ipynb              # P2 · 4.4 no supervisado + 4.6
│   ├── 03_modelado_supervisado.ipynb    # P3 · 4.4 supervisado + 4.5
│   └── 04_evaluacion_integracion.ipynb  # P4 · 4.6 y 4.7
├── src/                   # Código común (config, preprocesado)
├── results/
│   ├── figures/           # Gráficos para informe y defensa
│   └── metrics/           # Métricas y tablas en CSV/JSON
├── docs/                  # Enunciado, plantilla del informe, guion de la defensa
├── NORMAS.md              # Reglas del equipo
├── README.md
└── requirements.txt
```

## Cómo ejecutarlo

```bash
git clone <url-del-repo>
cd airline-satisfaction-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Descargar los datos siguiendo data/README.md
jupyter lab
```

Ejecutar los notebooks **en orden** (01 → 04). Todo usa la semilla `SEED = 42` de `src/config.py`.

## Resultados principales

_(Rellenar al final: tabla comparativa de modelos, mejor ROC-AUC en hold-out, segmentos encontrados
y la conclusión del análisis por segmento.)_

| Modelo | ROC-AUC (CV) | ROC-AUC (hold-out) | F1 |
|---|---|---|---|
| Dummy | | | |
| Regresión Logística | | | |
| SVM lineal | | | |
| SVM RBF | | | |
| Random Forest | | | |

## Documentación
- [Normas del proyecto](NORMAS.md)
- [Resumen del enunciado y rúbrica](docs/enunciado_y_rubrica.md)
- [Plantilla del informe](docs/informe_plantilla.md)
- [Guion de la defensa](docs/defensa_guion.md)
