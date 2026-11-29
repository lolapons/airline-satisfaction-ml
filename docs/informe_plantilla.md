# Plantilla del informe técnico

Formato final: **PDF, 8–12 páginas, sin código** (solo referencias a notebooks/archivos).
Extensión orientativa por sección para no pasarnos.

**Portada:** título, asignatura, nombres, fecha y **enlace público al repositorio**.

## 1. Introducción y contexto del problema — ~1 pág. · redacta P4, revisan todas
- Por qué importa la satisfacción de pasajeros para una aerolínea.
- Objetivo: clasificación binaria + segmentación de pasajeros.
- Tipo de problema (supervisado / no supervisado) y por qué.
- Suposiciones iniciales y **riesgos anticipados** (datos sintéticos de Playground, desbalance,
  tamaño del dataset, posibles valoraciones 0 = “no aplica”, fuga de datos).
- Hipótesis de partida (p. ej. viajes de negocio y clase Business → más satisfacción;
  wifi y embarque online pesan mucho).

## 2. Descripción del dataset — ~1,5 págs. · P1
- Origen, tamaño, variables (tabla: nombre, tipo, descripción).
- Balance de la variable objetivo.
- Calidad: nulos, duplicados, inconsistencias.
- Hallazgos del EDA con 2–4 figuras clave (distribuciones, correlaciones, outliers).

## 3. Metodología — ~1,5 págs. · P1 (preprocesado) + todas
- Esquema del flujo (diagrama): datos → limpieza → split → pipeline → modelos → evaluación.
- Preprocesado y **justificación de cada decisión** (imputación, escalado, One-Hot, outliers).
- Estrategia de validación: hold-out 20 % estratificado + CV estratificada en train. Semilla.
- Cómo se evita la fuga de datos.

## 4. Modelos utilizados y justificación — ~2 págs. · P3 (sup.) + P2 (no sup.)
- **Supervisado:** por qué Regresión Logística como baseline, SVM lineal/RBF, Random Forest.
  Hiperparámetros explorados, método de búsqueda, control de sobreajuste (train vs CV).
- **No supervisado:** por qué K-Means + PCA, elección de k (codo + silhouette), DBSCAN si se usa.
- Cómo se combinan ambos enfoques.

## 5. Resultados y evaluación — ~2,5 págs. · P4 (sup. + cruce) + P2 (clustering)
- Tabla comparativa de modelos (CV y hold-out).
- Curvas ROC, matriz de confusión del mejor modelo.
- **Interpretación de errores:** ¿qué pasajeros se clasifican mal y por qué?
- Importancia de variables.
- Perfiles de los segmentos + métricas de clustering + visualización PCA.
- **Análisis por segmento:** tasa de satisfacción y rendimiento del modelo en cada grupo.

## 6. Conclusiones — ~1 pág. · P4
- Qué ha funcionado y qué no.
- Limitaciones del enfoque.
- Posibles mejoras / siguientes pasos.
- (Extra) resultado en Kaggle si se ha subido.

## 7. Reparto de tareas del equipo — ~0,5 pág. · todas
Tabla: persona · tareas · notebooks/archivos · secciones del informe.
