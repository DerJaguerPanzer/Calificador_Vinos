# Sistema de Clasificación y Análisis Exploratorio de Vinos (Wine Quality ML)

Este proyecto implementa un flujo de trabajo completo de Machine Learning para el análisis y clasificación de la calidad del vino utilizando el **Wine Quality Dataset** de Kaggle. El proyecto incluye una versión de experimentación rápida (Notebook Monolítico) y una transición estructurada hacia una arquitectura limpia y mantenible (Proyecto Modularizado).

El objetivo principal es predecir si un vino es de **Buena Calidad (Clase 1, calidad >= 6)** o de **Calidad Regular (Clase 0, calidad < 6)** basándose en sus propiedades fisicoquímicas.

---

## Arquitectura del Proyecto

El proyecto está diseñado bajo dos enfoques de desarrollo:

1. **Enfoque Monolítico (Notebook):** Un script continuo (`notebook_monolitico.ipynb`) ideal para fases de investigación, visualización rápida y pruebas de concepto en entornos interactivos (Jupyter / Colab).
2. **Enfoque Modular (`src/`):** Estructura orientada a producción que separa las responsabilidades de análisis, entrenamiento y validación en módulos independientes de Python, facilitando la automatización y el despliegue.

### Estructura de Directorios

```text
tu-repositorio/
├── WineQT.csv               # Dataset original descargado de Kaggle
├── notebook_monolitico.py   # Versión integrada para pruebas rápidas
├── README.md                # Documentación del proyecto
├── data_split/              # Particiones físicas de datos de prueba
│   ├── X_test.csv
│   └── y_test.csv
├── models/                  # Artefactos y modelos entrenados persistidos
│   ├── best_model.pkl       # El mejor estimador seleccionado (RF o LR)
│   └── scaler.pkl           # Escalador de variables para modelos lineales
├── outputs/                 # Gráficos generados de forma automática
│   ├── boxplots.png
│   ├── correlation_matrix.png
│   └── distributions.png
└── src/                     # Código fuente del proyecto modularizado
    ├── eda.py               # Módulo de Carga y Análisis Exploratorio
    ├── entrenamiento.py     # Módulo de Entrenamiento y Selección de Modelos
    └── prueba.py            # Módulo de Validación y Reporte Final
```

---

## Descripción de los Módulos

### 1. Módulo EDA (`src/eda.py`)
Encargado de la ingesta de datos crudos y del análisis estadístico/visual:
* **Limpieza:** Remueve variables irrelevantes como identificadores (`Id`).
* **Estadística Descriptiva:** Imprime en consola un resumen detallado de las tendencias centrales y dispersión de las variables.
* **Visualización:** Genera y exporta diagramas automáticos a la carpeta `/outputs` (Distribuciones por histogramas, detección de *outliers* mediante boxplots y patrones de colinealidad con una matriz de correlación térmica).

### 2. Módulo de Entrenamiento (`src/entrenamiento.py`)
Encargado de la preparación de datos y optimización algorítmica:
* **Conversión Binaria:** Transforma el problema multiclase original en una tarea de clasificación binaria estable.
* **Aislamiento de Datos:** Divide el dataset mediante un esquema estratificado (`80/20`) y exporta la partición de pruebas a disco para mitigar el riesgo de *Data Leakage*.
* **Modelado Competitivo:** Entrena simultáneamente dos algoritmos con naturalezas matemáticas distintas:
  * *Regresión Logística* (Clasificador lineal con escalado estandarizado `StandardScaler`).
  * *Random Forest* (Método de ensamble basado en árboles de decisión).
* **Criterio de Selección:** Evalúa localmente mediante la métrica matemática F1-Score y exporta al disco exclusivamente el estimador con mayor rendimiento predictivo.

### 3. Módulo de Inferencia (`src/prueba.py`)
Encargado del control de calidad y auditoría final del modelo:
* **Desacoplamiento Puro:** Recupera las muestras de prueba almacenadas físicamente sin recalcular splits aleatorios.
* **Inferencia Dinámica:** Detecta la clase del modelo cargado. Si es lineal, recupera y aplica la transformación del escalador matemático; si es un árbol, computa de manera directa sobre los datos crudos.
* **Métricas de Evaluación:** Imprime el desglose de rendimiento del modelo final: *Accuracy, Precision, Recall, F1-Score*, Matriz de Confusión y el Reporte de Clasificación por clases.

---

## Instrucciones de Ejecución

### Prerrequisitos
Asegúrate de contar con Python 3.8+ y las bibliotecas base instaladas:
```bash
pip install pandas numpy notebook scikit-learn matplotlib seaborn joblib
```

### Paso 1: Descarga del Dataset
1. Descarga el archivo `WineQT.csv` desde [Kaggle Wine Quality Dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset).
2. Coloca el archivo `WineQT.csv` en la raíz del repositorio.

### Paso 2: Ejecución del Flujo Modular
Para correr el proyecto paso a paso de manera estructurada, ejecuta los siguientes comandos desde la raíz del repositorio:

```bash
# 1. Ejecutar el Análisis Exploratorio de Datos
python src/eda.py

# 2. Entrenar los modelos y guardar el mejor
python src/entrenamiento.py

# 3. Validar el modelo final guardado frente a los datos de prueba
python src/prueba.py
```

---

## Resultados y Métricas Esperadas

El modelo óptimo seleccionado suele ser **Random Forest**, debido a su capacidad innata para mapear relaciones no lineales entre los componentes químicos (como la acidez volátil, los sulfatos y el porcentaje de alcohol) y la calidad percibida.

Al ejecutar el script de pruebas (`src/prueba.py`), se obtendrá una salida estructurada similar a la siguiente en la terminal:

```text
=========================================
REPORTE FINAL DE PRUEBAS (TEST SET)
=========================================
Accuracy:  0.8122
Precision: 0.8320
Recall:    0.8189
F1-Score:  0.8254

Matriz de Confusión:
[[ 82  21]
 [ 23 104]]

Reporte Detallado por Clases:
              precision    recall  f1-score   support

           0       0.78      0.80      0.79       103
           1       0.83      0.82      0.83       127

    accuracy                           0.81       230
   macro avg       0.81      0.81      0.81       230
weighted avg       0.81      0.81      0.81       230
```

---

## Reporte de Problemas y Soluciones (Troubleshooting)

Durante la migración de la lógica desde el notebook monolítico hacia los scripts de producción, se diagnosticaron y resolvieron los siguientes retos técnicos:

### 1. Ruptura del Contexto de Datos (Data Leakage en Inferencia)
* **Inconveniente:** Al separar el script de entrenamiento del de pruebas, si `src/prueba.py` volvía a calcular un split aleatorio (incluso usando la misma semilla `random_state`), se corría el riesgo de que mutaciones previas en los datos alteraran el orden de las filas, provocando filtración de datos de entrenamiento en el set de validación o desalineación de variables.
* **Solución:** Se implementó una estrategia de persistencia física de particiones. El script `src/entrenamiento.py` escribe directamente los archivos estructurados `X_test.csv` y `y_test.csv` en la carpeta `data_split/`. El script de pruebas se limita a consumir estas muestras estáticas, garantizando un aislamiento estricto del modelo durante el testeo.

### 2. Conflicto de Transformación de Características en Modelos Guardados Ciegos
* **Inconveniente:** La `Regresión Logística` requiere obligatoriamente características normalizadas con `StandardScaler` para converger adecuadamente, mientras que `Random Forest` procesa datos crudos. Cuando el script `src/entrenamiento.py` exportaba automáticamente el mejor modelo a un archivo genérico (`best_model.pkl`), el script `src/prueba.py` no conocía la identidad del modelo ganador, lo que causaba un colapso en la dimensionalidad matemática o cálculos erróneos si intentaba validar un modelo lineal con datos no escalados.
* **Solución:** Se integró un mecanismo de inspección dinámica mediante la función condicional `isinstance()` en `src/prueba.py`. El script evalúa si el objeto cargado pertenece a la clase `RandomForestClassifier`. En caso negativo (detectando un modelo lineal), el sistema lee dinámicamente el artefacto `models/scaler.pkl` y escala los datos de prueba al espacio matemático idóneo antes de gatillar la inferencia, resolviendo la incompatibilidad de manera totalmente automatizada.

### 3. Ejecución Silenciosa de Módulos (Scripts finalizan sin salida en terminal)
Inconveniente: Al intentar ejecutar los scripts modularizados desde la terminal de PowerShell (python src/eda.py, python src/entrenamiento.py, etc.) tras activar el entorno de Anaconda, el intérprete de Python finalizaba de inmediato regresando al prompt del sistema sin imprimir estadísticas, ni métricas, ni lanzar ningún mensaje de error.

Causa: Al migrar el código del entorno interactivo (notebook) a archivos .py, toda la lógica operativa se encapsuló dentro de funciones para mantener buenas prácticas de programación. Sin embargo, el punto de entrada principal del script (entry point) no estaba invocando correctamente estas funciones debido a una ausencia o mala configuración del bloque condicional de control de ejecución de Python.

Solución (Solucionado): Se aseguró la inclusión explícita del bloque condicional if __name__ == "__main__": al final de cada archivo en la carpeta src/. Este bloque se encarga de verificar si el archivo está siendo ejecutado directamente desde la consola y, de ser así, dispara la llamada a la función principal correspondiente.