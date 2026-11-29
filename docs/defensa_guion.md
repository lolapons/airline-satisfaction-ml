# Guion de la defensa oral (10–15 min)

Sin código. Contar **qué hicimos, por qué, para qué, cómo y qué resultados**. Hablan las cuatro
con tiempos parecidos. Hilo conductor: *¿todos los pasajeros son iguales para el modelo?*

| Min. | Bloque | Quién | Ideas clave |
|---|---|---|---|
| 0–2 | Problema y planteamiento | P4 | Contexto, objetivo, tipo de problema, hipótesis, riesgos |
| 2–5 | Datos, EDA y preprocesado | P1 | 2–3 hallazgos del EDA, decisiones de limpieza y por qué |
| 5–8 | Segmentación de pasajeros | P2 | Por qué clustering, elección de k, quiénes son los segmentos |
| 8–11 | Modelos supervisados | P3 | Por qué estos modelos, cómo se optimizaron, cómo se evitó sobreajuste |
| 11–14 | Resultados, errores y cierre | P4 | Métricas, errores, resultados por segmento, conclusiones y mejoras |
| 14–15 | Preguntas | Todas | |

Una diapositiva ≈ 1 minuto. Gráficos sacados de `results/figures/`.

## Preguntas que nos pueden hacer (preparadlas todas, no solo la de vuestra parte)
- ¿Por qué ROC-AUC y no accuracy?
- ¿Cómo sabéis que no hay sobreajuste?
- ¿Por qué escaláis los datos? ¿Afecta a Random Forest?
- ¿Por qué ese valor de k? ¿Qué pasa si elegís otro?
- ¿Usasteis la variable objetivo en el clustering?
- ¿Por qué submuestreáis para SVM RBF?
- ¿Cómo evitáis la fuga de datos entre train y test?
- ¿Qué variable es la más importante y tiene sentido de negocio?
- ¿Qué tipo de pasajero falla más el modelo? ¿Por qué?
- Si tuvierais más tiempo, ¿qué haríais?
