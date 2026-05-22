# Tutorial del Proyecto

## 1. Introducción

Este tutorial explica el flujo completo del proyecto de clasificación del dataset Iris con un árbol de decisión ID3. La intención es que cualquier persona con conocimientos básicos de Python y Machine Learning pueda entender qué se hizo, por qué se hizo y cómo ejecutar la solución final.

## 2. Comprender el objetivo

El problema consiste en predecir la especie de una flor Iris a partir de cuatro medidas físicas:

- `sepallength`
- `sepalwidth`
- `petallength`
- `petalwidth`

La salida esperada es una de tres clases:

- `Iris-setosa`
- `Iris-versicolor`
- `Iris-virginica`

## 3. Cargar las librerías

El Notebook original utiliza librerías estándar de análisis de datos, visualización y modelado:

- `pandas`
- `matplotlib`
- `numpy`
- `seaborn`
- `scikit-learn`

En la app final también se usa `Streamlit` y `Plotly` para la experiencia interactiva.

## 4. Cargar el dataset

El Notebook toma los datos desde una URL pública de OpenML. El dataset contiene:

- 150 muestras
- 4 variables numéricas
- 3 clases balanceadas

En la aplicación final se mantiene esta lógica y se añade un mecanismo de respaldo usando el dataset Iris empaquetado en `scikit-learn`, para facilitar la ejecución local cuando la URL remota no esté disponible.

## 5. Separar variables y objetivo

Se define:

- `X`: todas las columnas numéricas.
- `y`: la columna `class`.

Esto prepara los datos para el entrenamiento supervisado.

## 6. Dividir en entrenamiento y prueba

La separación usada en el Notebook es:

- `test_size=0.2`
- `random_state=1`

Eso produce:

- 120 muestras de entrenamiento
- 30 muestras de prueba

## 7. Entrenar el modelo

El modelo utilizado es:

```python
DecisionTreeClassifier(criterion="entropy")
```

El criterio `entropy` hace que el árbol siga la lógica de ID3: elegir divisiones que maximicen la ganancia de información y reduzcan el desorden.

## 8. Generar predicciones

Una vez entrenado el modelo, se usa:

```python
y_pred = model.predict(X_test)
```

Esto permite comparar predicciones reales vs. esperadas y construir métricas de evaluación.

## 9. Evaluar el desempeño

El Notebook reporta:

- Accuracy: `96.67%`
- Excelente rendimiento para `Iris-setosa`
- Alto rendimiento para `Iris-versicolor`
- Buen rendimiento para `Iris-virginica`, con una ligera zona de ambigüedad

La matriz de confusión reconstruida es:

| Real \ Predicha | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 11 | 0 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 0 | 6 |

## 10. Interpretar el árbol

La explicación técnica del Notebook destaca tres reglas prácticas:

1. Si `petalwidth <= 0.8`, la muestra es `Iris-setosa`.
2. Si `petalwidth > 1.75`, la muestra tiende a ser `Iris-virginica`.
3. Si el ancho del pétalo está en una zona intermedia, `petallength <= 4.95` ayuda a distinguir `Iris-versicolor`.

Esta interpretabilidad es una de las principales fortalezas del proyecto.

## 11. Ejecutar la aplicación Streamlit

Instala dependencias:

```bash
pip install -r requirements.txt
```

Luego ejecuta:

```bash
streamlit run app.py
```

## 12. Usar la aplicación

La app está organizada en secciones:

- `Inicio`: resumen del proyecto y métricas clave.
- `Dataset`: vista tabular y descripción estadística.
- `EDA`: análisis exploratorio con visualizaciones interactivas.
- `Modelado`: explicación del árbol y reglas extraídas.
- `Métricas`: matriz de confusión y reporte de clasificación.
- `Predicción`: formulario para ingresar nuevas medidas.
- `CRISP-ML`: trazabilidad metodológica del ciclo de vida.

## 13. Revisar la landing page

La landing page sirve para presentar el proyecto a docentes, reclutadores o clientes. Allí se resumen:

- problema
- dataset
- modelo
- resultados
- metodología CRISP-ML
- integración con la app

## 14. Revisar la memoria técnica

El documento Word fue reescrito por completo como una memoria técnica formal, útil para:

- entregas universitarias
- documentación empresarial
- soporte de portafolio profesional

## 15. Recomendaciones para mejora futura

- Añadir validación cruzada para medir estabilidad.
- Guardar el modelo entrenado para despliegues repetibles.
- Registrar inferencias en producción para monitoreo.
- Vigilar deriva de datos si el sistema se usa con nuevas muestras reales.

## 16. Cierre

Este proyecto muestra cómo transformar un Notebook formativo en una solución más completa, trazable y presentable. La clave no fue inventar nuevos resultados, sino estructurar mejor la evidencia ya existente y convertirla en productos útiles para documentación, despliegue e interacción.
