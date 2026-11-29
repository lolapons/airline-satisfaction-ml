# Datos

Los datos **no se suben al repositorio** (pesan y son de Kaggle). Cada una los descarga así:

## Opción A — Web
1. Entrar en https://www.kaggle.com/competitions/playground-series-s6e10/data
   (hay que aceptar las normas de la competición con tu cuenta).
2. Descargar y descomprimir en `data/raw/`:
   ```
   data/raw/train.csv
   data/raw/test.csv
   data/raw/sample_submission.csv
   ```

## Opción B — API de Kaggle
```bash
pip install kaggle
# Poner kaggle.json (Account → Create New Token) en ~/.kaggle/
kaggle competitions download -c playground-series-s6e10 -p data/raw
unzip data/raw/playground-series-s6e10.zip -d data/raw
```

## Notas
- `test.csv` **no tiene etiqueta**: solo sirve para generar `submission.csv` si subimos a Kaggle.
  Toda la evaluación se hace con un hold-out sacado de `train.csv` (ver `src/preprocessing.py`).
- Tras descargar, comprobar en `src/config.py` que `TARGET` e `ID_COL` coinciden con los nombres
  reales de las columnas.
- `data/processed/` es para salidas intermedias generadas por los notebooks (tampoco se suben).
