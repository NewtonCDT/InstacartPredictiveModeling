# InstacartPredictiveModeling

Proyecto desarrollado para la evaluación formativa de la Unidad 2,
Módulo 2, del Diplomado en Inteligencia Artificial Aplicada a
Entornos Industriales y Logísticos Inteligentes de INACAP.

## 1. Objetivo

Desarrollar y evaluar modelos de clasificación capaces de predecir
la recompra de productos mediante el historial de consumo de los
clientes de Instacart.

## 2. Origen de los datos

El proyecto utiliza el dataset preparado durante la Unidad 1,
disponible en el siguiente repositorio:

https://github.com/NewtonCDT/InstacartAnalytics

Se utilizan 12.422.758 combinaciones usuario-producto,
11 predictores y una variable objetivo binaria denominada recompra.

| Conjunto | Registros |
|---|---:|
| Entrenamiento | 8.683.754 |
| Validación | 1.862.156 |
| Prueba | 1.876.848 |
| Total | 12.422.758 |

La separación se realiza por usuario y el preprocesamiento
se ajusta exclusivamente con el conjunto de entrenamiento.

## 3. Metodología

- Entrenamiento de un modelo baseline mediante regresión logística.
- Entrenamiento inicial mediante LightGBM.
- Evaluación comparativa de métricas de clasificación.
- Optimización manual de hiperparámetros.
- Ponderación de clases para abordar el desbalance.
- Evaluación de generalización y control de sobreajuste.
- Análisis de importancia de variables mediante Gain.

## 4. Resultados finales

Métricas obtenidas sobre el conjunto de prueba:

| Modelo | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Regresión logística | 0.9036 | 0.5833 | 0.1377 | 0.2228 |
| LightGBM inicial | 0.9045 | 0.6226 | 0.1233 | 0.2058 |
| LightGBM optimizado | 0.7346 | 0.2285 | 0.6916 | 0.3435 |

El modelo optimizado fue seleccionado mediante el F1-score
del conjunto de validación.

La optimización permitió incrementar el F1-score de LightGBM
en un 66,24 % sobre validación.

![Optimización](comparacion_optimizacion.png)

## 5. Generalización

El modelo seleccionado obtuvo los siguientes valores de F1-score:

- Entrenamiento: 0.3453
- Validación: 0.3441
- Prueba: 0.3435

Las diferencias observadas no evidencian un sobreajuste relevante
en las particiones evaluadas.

![Generalización](comparacion_generalizacion.png)

## 6. Importancia de variables

La frecuencia histórica de compra del producto concentra
el 88,52 % de la importancia relativa según Gain.

![Importancia de variables](importancia_variables.png)

## 7. Requisitos

- Python 3.14
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Joblib
- Matplotlib
- SQLite

Instalación de dependencias:

```bash
python -m pip install -r requirements.txt
```

## 8. Instrucciones de ejecución

Clonar el repositorio:

```bash
git clone https://github.com/NewtonCDT/InstacartPredictiveModeling.git
cd InstacartPredictiveModeling
```

Obtener la base de datos instacart.db mediante el procedimiento
documentado en el repositorio InstacartAnalytics y colocarla
en el directorio principal del proyecto.

Ejecutar los scripts en el siguiente orden:

```bash
python entrenamiento_baseline.py
python entrenamiento_lightgbm.py
python evaluacion_comparativa.py
python optimizacion_lightgbm.py
python evaluacion_generalizacion.py
python importancia_variables.py
```

Los scripts generan automáticamente los modelos entrenados,
archivos CSV y gráficos correspondientes.

La base de datos y los modelos serializados se excluyen del
repositorio mediante .gitignore.

## 9. Limitaciones y mejoras futuras

- Desbalance de la variable objetivo.
- Elevada cantidad de falsos positivos en el modelo optimizado.
- Evaluación de nuevas variables predictoras.
- Optimización del umbral de clasificación.
- Evaluación de calibración de probabilidades.
- Validación frente a cambios temporales futuros.

La importancia de variables no constituye evidencia de causalidad.

## 10. Desarrollo

Felipe Herrera S | Newton Labs | 2026

Proyecto académico desarrollado en el marco del
Diplomado en Inteligencia Artificial Aplicada a
Entornos Industriales y Logísticos Inteligentes.

Durante el desarrollo utilicé herramientas 
de inteligencia artificial como apoyo en 
correccion, mejora del código y análisis de errores.

Los scripts fueron ejecutados localmente
y sus resultados fueron verificados.
