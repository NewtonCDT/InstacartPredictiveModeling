import sqlite3
import time
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

inicio = time.perf_counter()

print("=" * 70)
print("INSTACART | OPTIMIZACION DE HIPERPARAMETROS")
print("=" * 70)

# 1. Carga de datos
conexion = sqlite3.connect("instacart.db")

train = pd.read_sql_query(
    "SELECT * FROM transformado_train", conexion
)

validation = pd.read_sql_query(
    "SELECT * FROM transformado_validation", conexion
)

conexion.close()

excluir = ["user_id", "product_id", "recompra"]

X_train = train.drop(columns=excluir).astype(np.float32)
y_train = train["recompra"].astype(np.int8)

X_val = validation.drop(columns=excluir).astype(np.float32)
y_val = validation["recompra"].astype(np.int8)

del train, validation

print("\n01 - DATASET")
print(f"Entrenamiento: {len(X_train):,}")
print(f"Validacion: {len(X_val):,}")
print(f"Predictores: {X_train.shape[1]}")

# 2. Configuraciones de hiperparametros
configuraciones = {
    "A": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 7,
        "num_leaves": 63,
        "class_weight": None
    },
    "B": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 7,
        "num_leaves": 63,
        "class_weight": "balanced"
    },
    "C": {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "max_depth": 8,
        "num_leaves": 127,
        "class_weight": "balanced"
    }
}

# 3. Funcion de evaluacion
def evaluar(nombre, modelo, tiempo):

    y_pred = modelo.predict(X_val)

    tn, fp, fn, tp = confusion_matrix(
        y_val, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "Configuracion": nombre,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Tiempo_entrenamiento_s": tiempo
    }

# 4. Recuperar modelo inicial
modelo_inicial = joblib.load(
    "modelo_lightgbm_inicial.joblib"
)

resultados = [
    evaluar("Inicial", modelo_inicial, 11.12)
]

mejor_modelo = modelo_inicial
mejor_f1 = resultados[0]["F1"]
mejor_configuracion = "Inicial"

# 5. Entrenar configuraciones alternativas
for nombre, parametros in configuraciones.items():

    print("\n" + "-" * 70)
    print(f"CONFIGURACION {nombre}")

    for parametro, valor in parametros.items():
        print(f"{parametro}: {valor}")

    modelo = LGBMClassifier(
        **parametros,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )

    print("Entrenando modelo...", flush=True)

    inicio_entrenamiento = time.perf_counter()

    modelo.fit(X_train, y_train)

    tiempo = time.perf_counter() - inicio_entrenamiento

    resultado = evaluar(nombre, modelo, tiempo)

    resultados.append(resultado)

    print(f"Accuracy:  {resultado['Accuracy']:.4f}")
    print(f"Precision: {resultado['Precision']:.4f}")
    print(f"Recall:    {resultado['Recall']:.4f}")
    print(f"F1-score:  {resultado['F1']:.4f}")
    print(f"Tiempo:    {tiempo:.2f} segundos")

    if resultado["F1"] > mejor_f1:
        mejor_f1 = resultado["F1"]
        mejor_modelo = modelo
        mejor_configuracion = nombre

# 6. Consolidacion de resultados
resumen = pd.DataFrame(resultados)

metricas = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1"
]

print("\n02 - COMPARACION DE CONFIGURACIONES")

print(
    resumen[
        ["Configuracion"] + metricas
        + ["Tiempo_entrenamiento_s"]
    ].round(4).to_string(index=False)
)

print("\n03 - MATRICES DE CONFUSION")

print(
    resumen[
        ["Configuracion", "TN", "FP", "FN", "TP"]
    ].to_string(index=False)
)

# 7. Seleccion del mejor modelo
f1_inicial = resultados[0]["F1"]

mejora_absoluta = mejor_f1 - f1_inicial
mejora_relativa = mejora_absoluta / f1_inicial * 100

print("\n04 - RESULTADO DE LA OPTIMIZACION")
print(f"Mejor configuracion: {mejor_configuracion}")
print(f"F1 inicial: {f1_inicial:.4f}")
print(f"F1 seleccionado: {mejor_f1:.4f}")
print(f"Mejora absoluta: {mejora_absoluta:.4f}")
print(f"Mejora relativa: {mejora_relativa:.2f}%")

print("\nHiperparametros seleccionados:")

for parametro in [
    "n_estimators",
    "learning_rate",
    "max_depth",
    "num_leaves",
    "class_weight"
]:
    print(
        f"{parametro}: "
        f"{mejor_modelo.get_params()[parametro]}"
    )

# 8. Guardar modelo seleccionado
joblib.dump(
    mejor_modelo,
    "modelo_lightgbm_optimizado.joblib"
)

# 9. Exportar resultados
resumen.to_csv(
    "resultados_optimizacion.csv",
    index=False,
    encoding="utf-8-sig"
)

# Exportar configuraciones evaluadas
tabla_parametros = pd.DataFrame.from_dict(
    configuraciones,
    orient="index"
)

tabla_parametros.loc["Inicial"] = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 5,
    "num_leaves": 31,
    "class_weight": None
}

tabla_parametros.index.name = "Configuracion"

tabla_parametros.to_csv(
    "hiperparametros_evaluados.csv",
    encoding="utf-8-sig"
)

# 10. Grafico comparativo
ax = resumen.set_index("Configuracion")[metricas].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.75,
    color=["#64748b", "#2563eb", "#0d9488", "#d97706"]
)

ax.set_title("Optimizacion de hiperparametros - LightGBM")
ax.set_ylabel("Valor de la metrica")
ax.set_xlabel("Configuracion")
ax.set_ylim(0, 1.15)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

for contenedor in ax.containers:
    ax.bar_label(
        contenedor,
        fmt="%.3f",
        padding=3,
        fontsize=8
    )

plt.tight_layout()

plt.savefig(
    "comparacion_optimizacion.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n05 - ARCHIVOS GENERADOS")
print("modelo_lightgbm_optimizado.joblib")
print("resultados_optimizacion.csv")
print("hiperparametros_evaluados.csv")
print("comparacion_optimizacion.png")

print(f"\nTiempo total: {time.perf_counter() - inicio:.2f} segundos")
print("OPTIMIZACION COMPLETADA")
