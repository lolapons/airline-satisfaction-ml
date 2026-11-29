# Normas del proyecto

Estas normas existen para **no salirnos de lo que pide la práctica** y para que el
trabajo de las cuatro encaje. Antes de abrir una rama o escribir una sección del
informe, léelas. El resumen completo del enunciado y la rúbrica está en
[docs/enunciado_y_rubrica.md](docs/enunciado_y_rubrica.md).

---

## 1. Qué estamos haciendo (y qué no)

- **Challenge elegido:** nº 8, *Predicting Airline Satisfaction* (Kaggle Playground S6E10).
- **Problema principal:** supervisado · **clasificación binaria** (satisfecho / no satisfecho).
- **Problema secundario:** no supervisado · **clustering de pasajeros** (segmentación).
- **Hilo conductor de la defensa:** *¿cambia la satisfacción y el rendimiento del modelo
  según el tipo de pasajero?* Todo lo que hagamos tiene que poder conectarse con esta pregunta.

**Fuera de alcance** (no gastar tiempo en ello salvo que todo lo demás esté terminado):
- Deep learning / redes neuronales profundas.
- Modelos que no estén en clase o en la MLpedia sin consultarlo antes con el grupo.
- Perseguir el leaderboard de Kaggle. Subir predicciones es un **extra opcional** (se valora),
  pero no sustituye a la evaluación local.

## 2. Las 7 fases obligatorias (sección 4 del enunciado)

Ninguna puede faltar. Cada una tiene responsable, pero todas revisamos todas.

| Fase | Contenido mínimo | Responsable | Dónde vive |
|------|------------------|-------------|------------|
| 4.1 Comprensión del problema | Objetivo, tipo de problema, suposiciones y riesgos | **Todas** (redacta P4) | README + informe §1 |
| 4.2 EDA | Estadística básica, distribuciones, correlaciones, outliers, visualizaciones, hipótesis | P1 | `notebooks/01_eda_preprocesado.ipynb` |
| 4.3 Preprocesamiento | Nulos, duplicados, inconsistencias, escalado, One-Hot, **justificación** | P1 | `src/preprocessing.py` + notebook 01 |
| 4.4 Modelos | ≥1 modelo justificado (nosotras: comparativa + supervisado y no supervisado) | P2 (no sup.) · P3 (sup.) | notebooks 02 y 03 |
| 4.5 Optimización | Grid/Random Search, validación cruzada, control de sobreajuste | P3 (y P2 para elegir k) | notebook 03 |
| 4.6 Evaluación | Métricas adecuadas, análisis, **interpretación de errores**, visualizaciones | P4 (sup.) · P2 (clustering) | notebook 04 |
| 4.7 Conclusiones | Qué funcionó y qué no, limitaciones, mejoras | P4 | notebook 04 + informe §6 |

## 3. Reparto (debe quedar reflejado en el informe §7)

- **P1 — Datos, EDA y preprocesado base.** Carga, limpieza, EDA, y el *preprocesado común*
  (`ColumnTransformer`: escalado de numéricas + One-Hot de categóricas) en `src/preprocessing.py`.
  Informe §2 y §3.
- **P2 — No supervisado.** K-Means + PCA, elección de k (codo + silhouette), DBSCAN opcional,
  perfilado de segmentos con `inverse_transform` sobre centroides, silhouette y Davies-Bouldin.
  Informe §4 y §5 (su parte).
- **P3 — Supervisado.** Regresión Logística (baseline), SVM lineal y RBF, Random Forest.
  Grid/Random Search con **validación cruzada estratificada**. Informe §4 (su parte).
- **P4 — Evaluación, integración y cierre.** Accuracy, precision, recall, F1, ROC-AUC, matriz de
  confusión, interpretación de errores, importancia de variables, **análisis por segmento**
  (une P2 y P3), conclusiones. Informe §5 y §6.

> Nombres reales: rellenar la tabla de equipo en el [README](README.md).

## 4. Reglas técnicas (no negociables)

### 4.1 Reproducibilidad
- Semilla única: `SEED = 42`, definida en `src/config.py`. Usarla en **todo** lo aleatorio
  (`random_state`, `train_test_split`, `KFold`, `KMeans`, submuestreos…).
- Rutas siempre desde `src/config.py`, nunca rutas absolutas de nuestro ordenador.
- Cada notebook debe ejecutarse de arriba a abajo con *Restart & Run All* sin errores
  antes de subirlo.
- Si añades una librería, añádela a `requirements.txt` en el mismo commit.

### 4.2 Evitar fuga de datos (*data leakage*)
- El `test.csv` de Kaggle **no tiene etiqueta** → evaluamos con un **hold-out propio** sacado
  de `train.csv` (`src/preprocessing.split_data`, estratificado, 20 %).
- El hold-out **no se toca** hasta la evaluación final de P4. Toda la optimización se hace con
  validación cruzada **sobre train**.
- El preprocesado (escalado, imputación, One-Hot) se **ajusta solo con train**: siempre dentro de
  un `Pipeline`, nunca `fit` sobre el dataset completo.
- El clustering **no usa la variable objetivo** como entrada. La satisfacción solo se mira
  *después*, para perfilar los segmentos.

### 4.3 Un único preprocesado
- P2, P3 y P4 importan el preprocesado de `src/preprocessing.py`. Nadie duplica la limpieza
  en su notebook. Si hace falta cambiar algo, se cambia en `src/` y se avisa al grupo.

### 4.4 Métricas
- Supervisado: **ROC-AUC** como métrica principal (es la de Kaggle y no depende del umbral),
  y además accuracy, precision, recall, F1 y matriz de confusión.
- Comprobar el balance de clases en el EDA. Si está desbalanceado, accuracy sola **no vale**.
- Clustering: silhouette y Davies-Bouldin, más interpretación de perfiles.
- Comparar siempre contra un **baseline** (Regresión Logística, y un `DummyClassifier`).

### 4.5 Coste computacional
- El dataset de Playground es grande. Para **SVM RBF** y para el silhouette usar una
  **submuestra estratificada** con semilla (p. ej. 20–30k filas) y justificarlo en el informe.
- Guardar métricas en `results/metrics/` para no tener que reentrenar para el informe.

### 4.6 Cada decisión, justificada
La rúbrica premia **por qué**, no solo **qué**. Cada decisión (imputar o eliminar, qué escalado,
qué k, qué hiperparámetros, qué métrica) lleva al lado una celda Markdown de 1–3 frases con el
motivo, apoyado en un dato o gráfico. Eso luego se copia casi tal cual al informe.

## 5. Estilo de código

- Librerías estándar: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`.
- Comentarios **claros pero no excesivos**: explican el porqué, no repiten el código.
- Funciones reutilizables → `src/`. Notebooks → narrativa, gráficos y resultados.
- Nombres de variables en inglés o castellano, pero coherentes dentro de cada archivo.
- Figuras: guardar con `savefig` en `results/figures/` con prefijo del notebook
  (`01_distribucion_target.png`, `03_roc_modelos.png`…), a 150 dpi.
- Nada de código en el informe: solo **referencias** (“ver `notebooks/03_...`, sección X”).

## 6. Flujo de trabajo con Git

- `main` siempre debe funcionar. No se hace push directo a `main`.
- Una rama por persona/tarea: `p1-eda`, `p2-clustering`, `p3-modelos`, `p4-evaluacion`.
- Integrar con **Pull Request** revisado por al menos otra compañera.
- Commits pequeños y con mensaje en castellano que diga qué cambia
  (`EDA: añadir análisis de outliers en retrasos`).
- **No subir datos** (`data/raw/*.csv` está en `.gitignore`). Cada una los descarga siguiendo
  [data/README.md](data/README.md).
- Antes de commitear un notebook: *Restart & Run All* y comprobar que no pesa demasiado.

## 7. Orden y dependencias

```
P1 (EDA + src/preprocessing.py) ──┬──► P2 (clustering) ──┐
                                  └──► P3 (modelos)    ──┴──► P4 (evaluación + por segmento + conclusiones)
```

1. **P1 entrega primero** una versión estable de `src/preprocessing.py` (aunque el EDA siga).
2. P2 y P3 trabajan en paralelo.
3. P2 exporta la etiqueta de segmento (`results/metrics/segmentos.csv` o función en `src/`) y
   P3 exporta el mejor modelo / sus predicciones, para que P4 haga el análisis cruzado.

## 8. Checklist antes de entregar

**Repositorio** (estructura exigida en el apartado 5.1)
- [ ] `data/` con instrucciones de descarga
- [ ] `notebooks/` ejecutables de principio a fin
- [ ] `results/` con figuras y métricas
- [ ] `README.md` con resumen, equipo, cómo ejecutar y resultados principales
- [ ] `requirements.txt` completo
- [ ] Repo **público** y enlace puesto en el informe

**Informe PDF (8–12 páginas, sin código)**
- [ ] 1 Introducción y contexto · 2 Dataset · 3 Metodología · 4 Modelos y justificación
- [ ] 5 Resultados y evaluación · 6 Conclusiones · 7 Reparto de tareas
- [ ] Enlace al repositorio

**Defensa oral (10–15 min)**
- [ ] Hablan las 4, tiempo equilibrado
- [ ] Explica qué, por qué, para qué, cómo y qué resultados — sin código
- [ ] Ensayada con cronómetro
- [ ] Preparadas preguntas típicas (ver [docs/defensa_guion.md](docs/defensa_guion.md))

**Extra opcional:** subir `submission.csv` a Kaggle y comentarlo en el informe.
