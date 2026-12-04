import sqlite3
import time
import pandas as pd
import numpy as np
import joblib

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

inicio = time.perf_counter()

print("=" * 65)
print("INSTACART | ENTRENAMIENTO MODELO LIGHTGBM")
print("=" * 65)

# 1. Carga de datos
conexion = sqlite3.connect("instacart.db")

train = pd.read_sql_query(
    "SELECT * FROM transformado_train", conexion
)

validation = pd.read_sql_query(
    "SELECT * FROM transformado_validation", conexion
)

conexion.close()

# 2. Separacion de predictores y objetivo
excluir = ["user_id", "product_id", "recompra"]

X_train = train.drop(columns=excluir).astype(np.float32)
y_train = train["recompra"].astype(np.int8)

X_val = validation.drop(columns=excluir).astype(np.float32)
y_val = validation["recompra"].astype(np.int8)

del train, validation

assert X_train.shape[1] == 11
assert list(X_train.columns) == list(X_val.columns)
assert np.isfinite(X_train.to_numpy()).all()
assert np.isfinite(X_val.to_numpy()).all()
assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

print("\n01 - DATASET")
print(f"Entrenamiento: {len(X_train):,}")
print(f"Validacion: {len(X_val):,}")
print(f"Predictores: {X_train.shape[1]}")
print(f"Tasa de recompra: {y_train.mean():.2%}")

# 3. Configuracion del modelo
parametros = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 5,
    "num_leaves": 31,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1
}

modelo = LGBMClassifier(**parametros)

print("\n02 - CONFIGURACION")

for nombre, valor in parametros.items():
    print(f"{nombre}: {valor}")

# 4. Entrenamiento
print("\nEntrenando modelo...")

inicio_entrenamiento = time.perf_counter()

modelo.fit(X_train, y_train)

tiempo_entrenamiento = (
    time.perf_counter() - inicio_entrenamiento
)

print("\n03 - ENTRENAMIENTO")
print(f"Arboles entrenados: {modelo.n_estimators_}")
print(f"Tiempo: {tiempo_entrenamiento:.2f} segundos")

# 5. Evaluacion sobre validacion
y_pred = modelo.predict(X_val)

print("\n04 - METRICAS DE VALIDACION")
print(f"Accuracy:  {accuracy_score(y_val, y_pred):.4f}")
print(f"Precision: {precision_score(y_val, y_pred, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_val, y_pred, zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_val, y_pred, zero_division=0):.4f}")

# 6. Matriz de confusion
tn, fp, fn, tp = confusion_matrix(
    y_val, y_pred, labels=[0, 1]
).ravel()

print("\n05 - MATRIZ DE CONFUSION")
print(f"TN: {tn:,}")
print(f"FP: {fp:,}")
print(f"FN: {fn:,}")
print(f"TP: {tp:,}")

# 7. Almacenamiento del modelo
joblib.dump(modelo, "modelo_lightgbm_inicial.joblib")

print("\n06 - RESULTADO FINAL")
print("Modelo guardado: modelo_lightgbm_inicial.joblib")
print(f"Tiempo total: {time.perf_counter() - inicio:.2f} segundos")
print("ENTRENAMIENTO LIGHTGBM COMPLETADO")

