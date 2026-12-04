import sqlite3
import time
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

inicio = time.perf_counter()

print("=" * 75)
print("INSTACART | EVALUACION FINAL Y GENERALIZACION")
print("=" * 75)

# 1. Recuperacion de modelos entrenados
modelos = {
    "Regresion logistica": joblib.load(
        "modelo_baseline.joblib"
    ),
    "LightGBM inicial": joblib.load(
        "modelo_lightgbm_inicial.joblib"
    ),
    "LightGBM optimizado": joblib.load(
        "modelo_lightgbm_optimizado.joblib"
    )
}

conjuntos = {
    "Train": "transformado_train",
    "Validation": "transformado_validation",
    "Test": "transformado_test"
}

resultados = []

excluir = ["user_id", "product_id", "recompra"]

# 2. Evaluacion por conjunto
with sqlite3.connect("instacart.db") as conexion:

    for conjunto, tabla in conjuntos.items():

        print("\n" + "-" * 75)
        print(f"CONJUNTO: {conjunto.upper()}")

        datos = pd.read_sql_query(
            f"SELECT * FROM {tabla}",
            conexion
        )

        X = datos.drop(
            columns=excluir
        ).astype(np.float32)

        y = datos["recompra"].astype(np.int8)

        del datos

        print(f"Registros: {len(X):,}")
        print(f"Tasa de recompra: {y.mean():.2%}")

        for nombre, modelo in modelos.items():

            print(f"\nEvaluando: {nombre}")

            y_pred = modelo.predict(X)

            matriz = confusion_matrix(
                y, y_pred, labels=[0, 1]
            )

            tn, fp, fn, tp = matriz.ravel()

            resultado = {
                "Modelo": nombre,
                "Conjunto": conjunto,
                "Accuracy": accuracy_score(y, y_pred),
                "Precision": precision_score(
                    y, y_pred, zero_division=0
                ),
                "Recall": recall_score(
                    y, y_pred, zero_division=0
                ),
                "F1": f1_score(
                    y, y_pred, zero_division=0
                ),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp
            }

            resultados.append(resultado)

            print(f"Accuracy:  {resultado['Accuracy']:.4f}")
            print(f"Precision: {resultado['Precision']:.4f}")
            print(f"Recall:    {resultado['Recall']:.4f}")
            print(f"F1-score:  {resultado['F1']:.4f}")

            # Matriz final del modelo optimizado
            if (
                conjunto == "Test"
                and nombre == "LightGBM optimizado"
            ):

                fig, ax = plt.subplots(figsize=(7, 5))

                ConfusionMatrixDisplay(
                    confusion_matrix=matriz,
                    display_labels=[
                        "No recompra", "Recompra"
                    ]
                ).plot(
                    ax=ax,
                    cmap="Blues",
                    values_format=",d",
                    colorbar=False
                )

                ax.set_title(
                    "LightGBM optimizado - Test"
                )

                ax.set_xlabel("Clase predicha")
                ax.set_ylabel("Clase real")

                fig.tight_layout()

                fig.savefig(
                    "matriz_lightgbm_optimizado_test.png",
                    dpi=300,
                    bbox_inches="tight"
                )

                plt.close(fig)

        del X, y, y_pred

# 3. Consolidacion de metricas
resumen = pd.DataFrame(resultados)

metricas = [
    "Accuracy", "Precision", "Recall", "F1"
]

print("\n01 - RESULTADOS CONSOLIDADOS")

print(
    resumen[
        ["Modelo", "Conjunto"] + metricas
    ].round(4).to_string(index=False)
)

# 4. Comparacion del F1 por conjunto
comparacion = resumen.pivot(
    index="Modelo",
    columns="Conjunto",
    values="F1"
)

comparacion = comparacion[
    ["Train", "Validation", "Test"]
]

comparacion["Brecha_train_test"] = (
    comparacion["Train"] - comparacion["Test"]
)

comparacion["Brecha_val_test"] = (
    comparacion["Validation"] - comparacion["Test"]
)

print("\n02 - CONTROL DE SOBREAJUSTE")
print(comparacion.round(4).to_string())

# 5. Matrices de confusion sobre test
resultados_test = resumen[
    resumen["Conjunto"] == "Test"
]

print("\n03 - MATRICES DE CONFUSION TEST")

print(
    resultados_test[
        ["Modelo", "TN", "FP", "FN", "TP"]
    ].to_string(index=False)
)

# 6. Resultados del modelo seleccionado
seleccionado = resultados_test[
    resultados_test["Modelo"]
    == "LightGBM optimizado"
].iloc[0]

print("\n04 - MODELO SELECCIONADO EN VALIDACION")
print("Modelo: LightGBM optimizado")
print(f"Accuracy:  {seleccionado['Accuracy']:.4f}")
print(f"Precision: {seleccionado['Precision']:.4f}")
print(f"Recall:    {seleccionado['Recall']:.4f}")
print(f"F1-score:  {seleccionado['F1']:.4f}")

# 7. Exportacion de resultados
resumen.to_csv(
    "metricas_generalizacion.csv",
    index=False,
    encoding="utf-8-sig"
)

comparacion.to_csv(
    "control_sobreajuste.csv",
    encoding="utf-8-sig"
)

# 8. Grafico de generalizacion
ax = comparacion[
    ["Train", "Validation", "Test"]
].plot(
    kind="bar",
    figsize=(11, 6),
    color=["#64748b", "#2563eb", "#0d9488"],
    width=0.70
)

ax.set_title("Generalizacion de los modelos - F1-score")
ax.set_ylabel("F1-score")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

for contenedor in ax.containers:
    ax.bar_label(
        contenedor,
        fmt="%.4f",
        padding=3,
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    "comparacion_generalizacion.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n05 - ARCHIVOS GENERADOS")
print("metricas_generalizacion.csv")
print("control_sobreajuste.csv")
print("comparacion_generalizacion.png")
print("matriz_lightgbm_optimizado_test.png")

print(f"\nTiempo total: {time.perf_counter() - inicio:.2f} segundos")
print("EVALUACION FINAL COMPLETADA")
