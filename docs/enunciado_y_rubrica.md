# Enunciado y rúbrica (resumen)

Resumen del documento *ML Challenge – Aprendizaje Supervisado y No Supervisado 2026/2027*.
Si hay dudas, manda el PDF original del profesor.

> “No se evalúa solo que el modelo funcione, sino que sepáis explicar **por qué lo habéis
> elegido**, **cómo lo habéis entrenado** y **qué significan los resultados**.”

## Objetivo
- Solución **completa** de ML: de la exploración de datos a la evaluación del modelo final.
- Uno o varios modelos (supervisados y/o no supervisados), **justificando la elección**.
- Demostrar análisis crítico, experimentación, validación y comunicación técnica.
- Equipos de 4, todas contribuyen y el reparto queda reflejado. Código original, reproducible y comprensible.

## Challenge 8 — Predicting Airline Satisfaction
- Tipo: supervisado · clasificación binaria · nivel fácil–intermedio.
- Predecir la satisfacción de pasajeros a partir de datos de vuelos y servicios.
- Sugerido: comparar regresión logística, árboles y ensembles, e interpretar variables relevantes.
- Datos: https://www.kaggle.com/competitions/playground-series-s6e10
- Si la competición está cerrada, se usan los datos para evaluación local. Participar en el
  leaderboard es opcional pero **se valora positivamente**.

## Alcance técnico mínimo
1. **Comprensión del problema:** objetivo, tipo de problema, suposiciones iniciales y riesgos.
2. **EDA:** estadística básica, distribuciones, correlaciones, outliers, visualizaciones, primeras hipótesis.
3. **Preprocesamiento:** nulos, duplicados, inconsistencias; escalado/normalización; codificación
   de categóricas; justificación de cada decisión.
4. **Modelos:** al menos uno visto en clase o en MLpedia, justificado y entrenado.
   *Valorado:* comparativa entre varios y uso combinado de supervisado + no supervisado.
5. **Optimización:** Grid Search / Random Search u otro, validación cruzada, evitar sobreajuste.
6. **Evaluación:** métricas adecuadas, análisis de resultados, interpretación de errores,
   visualizaciones (curvas, matrices, clusters…).
7. **Conclusiones:** qué ha funcionado y qué no, limitaciones, mejoras.

## Entregables
**Repositorio** (GitHub público o ZIP):
```
data/            datos o instrucciones para obtenerlos
notebooks/       EDA, modelado, evaluación
results/         figuras, métricas, outputs
README.md        resumen y presentación del código
requirements.txt dependencias
```
Código ejecutable y ordenado, comentarios claros (no excesivos), librerías estándar,
semillas aleatorias.

**Informe PDF (≈ 8–12 páginas), sin código:**
1. Introducción y contexto · 2. Dataset · 3. Metodología · 4. Modelos y justificación ·
5. Resultados y evaluación · 6. Conclusiones · 7. Reparto de tareas. Incluir enlace al repo.

**Defensa oral:** 10–15 min, intervienen todas. Decisiones clave, resultados y aprendizajes.
Sin código: qué hicimos, por qué, para qué, cómo y qué resultados.

**Entrega:** Canvas, antes de la fecha límite.

## Ponderación
| Apartado | Peso |
|---|---|
| Comprensión del problema y planteamiento | 15 % |
| Exploración y preprocesamiento de datos | 20 % |
| Modelado y elección de algoritmos | **30 %** |
| Evaluación, análisis y resultados | 25 % |
| Código, reproducibilidad y buenas prácticas | 10 % |

## Rúbrica del trabajo — qué hace falta para “Muy bien hecho”
| Criterio | Muy bien hecho |
|---|---|
| Comprensión (15 %) | Comprensión profunda, **hipótesis claras**, contexto y **anticipación de limitaciones**. |
| EDA y preprocesado (20 %) | EDA exhaustivo y riguroso. Preprocesado bien diseñado, **justificado y alineado con el modelado**. |
| Modelado (30 %) | Elección excelente, **comparativa entre enfoques**, decisiones técnicas sólidamente argumentadas. |
| Evaluación (25 %) | Evaluación profunda y crítica, **análisis de errores**, limitaciones y conclusiones bien fundamentadas. |
| Código (10 %) | Modular, documentado, reproducible, buenas prácticas profesionales. |

## Rúbrica de la presentación — “Muy bien hecho”
| Criterio | Muy bien hecho |
|---|---|
| Estructura y claridad | Muy clara, fluida, con **hilo conductor** sólido. |
| Dominio técnico | Sólido y seguro, respuestas claras a preguntas. |
| Justificación de decisiones | Muy bien argumentadas y **conectadas con los resultados**. |
| Tiempo y apoyo visual | Excelente gestión del tiempo, diapositivas claras y profesionales. |
| Participación | Excelente coordinación, participación **equilibrada**. |
