import sqlite3
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("=" * 70)
print("INSTACART | EVALUACION COMPARATIVA DE MODELOS")
print("=" * 70)

# 1. Carga del conjunto de validacion
with sqlite3.connect("instacart.db") as conexion:
    validation = pd.read_sql_query(
        "SELECT * FROM transformado_validation",
        conexion
    )

X_val = validation.drop(
    columns=["user_id", "product_id", "recompra"]
).astype(np.float32)

y_val = validation["recompra"].astype(np.int8)

del validation

# 2. Recuperacion de modelos entrenados
modelos = {
    "Regresion logistica": joblib.load(
        "modelo_baseline.joblib"
    ),
    "LightGBM inicial": joblib.load(
        "modelo_lightgbm_inicial.joblib"
    )
}

resultados = []

# 3. Evaluacion de los modelos
for nombre, modelo in modelos.items():

    y_pred = modelo.predict(X_val)

    matriz = confusion_matrix(
        y_val, y_pred, labels=[0, 1]
    )

    tn, fp, fn, tp = matriz.ravel()

    resultados.append({
        "Modelo": nombre,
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
        "TP": tp
    })

    # Grafico de matriz de confusion
    fig, ax = plt.subplots(figsize=(7, 5))

    visualizacion = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=["No recompra", "Recompra"]
    )

    visualizacion.plot(
        ax=ax,
        cmap="Blues",
        values_format=",d",
        colorbar=False
    )

    ax.set_title(nombre)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    fig.tight_layout()

    archivo = nombre.lower().replace(" ", "_")

    fig.savefig(
        f"matriz_{archivo}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# 4. Consolidacion de resultados
resumen = pd.DataFrame(resultados)

metricas = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1"
]

print("\n01 - METRICAS COMPARATIVAS")
print(
    resumen[["Modelo"] + metricas]
    .round(4)
    .to_string(index=False)
)

print("\n02 - MATRICES DE CONFUSION")
print(
    resumen[["Modelo", "TN", "FP", "FN", "TP"]]
    .to_string(index=False)
)

# 5. Comparacion con clasificador mayoritario
accuracy_mayoritaria = (y_val == 0).mean()

print("\n03 - REFERENCIA CLASE MAYORITARIA")
print(f"Accuracy: {accuracy_mayoritaria:.4f}")

# 6. Grafico comparativo
ax = resumen.set_index("Modelo")[metricas].T.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#64748b", "#2563eb"],
    width=0.65
)

ax.set_title("Comparacion de modelos predictivos")
ax.set_ylabel("Valor de la metrica")
ax.set_xlabel("")
ax.set_ylim(0, 1.10)
ax.tick_params(axis="x", rotation=0)
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

for contenedor in ax.containers:
    ax.bar_label(
        contenedor,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    "comparacion_modelos.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 7. Exportacion de resultados
resumen.to_csv(
    "metricas_comparativas.csv",
    index=False,
    encoding="utf-8-sig"
)

# 8. Seleccion preliminar segun F1
mejor = resumen.loc[resumen["F1"].idxmax()]

print("\n04 - MEJOR MODELO SEGUN F1")
print(f"Modelo: {mejor['Modelo']}")
print(f"F1-score: {mejor['F1']:.4f}")

print("\n05 - ARCHIVOS GENERADOS")
print("metricas_comparativas.csv")
print("comparacion_modelos.png")
print("matriz_regresion_logistica.png")
print("matriz_lightgbm_inicial.png")

print("\nEVALUACION COMPARATIVA COMPLETADA")
