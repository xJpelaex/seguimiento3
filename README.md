# Árbol de Decisión ID3 con el Dataset Iris

Proyecto integral de Machine Learning reconstruido a partir del Notebook `Arbol_ID3_Estudiante_Iris_Completado.ipynb`. El objetivo es transformar un ejercicio de clasificación multiclase en una solución presentable a nivel académico, empresarial y de portafolio, con documentación técnica, despliegue interactivo y narrativa metodológica completa.

## Propósito

El proyecto clasifica flores del dataset Iris en tres especies (`Iris-setosa`, `Iris-versicolor` e `Iris-virginica`) mediante un árbol de decisión basado en entropía, alineado con la lógica del algoritmo ID3. La propuesta destaca por su interpretabilidad, ya que permite expresar las decisiones del modelo mediante reglas explícitas sobre el ancho y largo del pétalo.

## Entregables incluidos

- `app.py`: aplicación Streamlit para exploración, modelado, métricas y predicción.
- `Tutorial.md`: guía paso a paso para comprender y reproducir el proyecto.
- `CICLO DE VIDA DE LA INGENIERÍA DE DATOS.docx`: memoria técnica profesional reescrita desde cero.
- `landing/index.html`: landing page moderna con narrativa visual del proyecto.
- `assets/`: recursos gráficos usados por la documentación y la landing.
- `requirements.txt`: dependencias sugeridas para ejecutar la solución.

## Tecnologías utilizadas

- Python
- pandas
- scikit-learn
- Streamlit
- Plotly
- python-docx
- HTML5 + CSS3

## Flujo técnico del Notebook

1. Carga del dataset Iris desde OpenML.
2. Separación de variables predictoras y variable objetivo.
3. División entrenamiento/prueba con proporción `80/20` y `random_state=1`.
4. Entrenamiento de `DecisionTreeClassifier(criterion='entropy')`.
5. Evaluación con matriz de confusión, reporte de clasificación y accuracy.
6. Visualización e interpretación explícita del árbol.
7. Predicción manual con ejemplos prototípicos de cada especie.

## Métricas reportadas

- Accuracy: `96.67%`
- Macro F1: `0.96`
- Weighted F1: `0.97`
- Soporte del conjunto de prueba: `30 muestras`

### Rendimiento por clase

| Clase | Precisión | Recall | F1-score | Soporte |
|---|---:|---:|---:|---:|
| Iris-setosa | 1.00 | 1.00 | 1.00 | 11 |
| Iris-versicolor | 1.00 | 0.92 | 0.96 | 13 |
| Iris-virginica | 0.86 | 1.00 | 0.92 | 6 |

## Reglas clave del modelo

- Si `petalwidth <= 0.8`, la flor se clasifica como `Iris-setosa`.
- Si `petalwidth > 1.75`, la predicción dominante es `Iris-virginica`.
- Si `0.8 < petalwidth <= 1.75` y `petallength <= 4.95`, la clase dominante es `Iris-versicolor`.

## Arquitectura del proyecto

```text
ingenieria de datos/
├── app.py
├── README.md
├── Tutorial.md
├── requirements.txt
├── CICLO DE VIDA DE LA INGENIERÍA DE DATOS.docx
├── assets/
│   ├── confusion_matrix.png
│   ├── crisp_ml_flow.png
│   └── metrics_hero.png
└── landing/
    ├── index.html
    └── styles.css
```

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución de la aplicación

```bash
streamlit run app.py
```

## Metodología CRISP-ML

- Comprensión del problema: clasificación interpretable de especies Iris.
- Comprensión de los datos: dataset balanceado con cuatro variables morfológicas.
- Preparación: separación de atributos y partición de entrenamiento/prueba.
- Modelado: árbol de decisión con entropía.
- Evaluación: accuracy, matriz de confusión y reporte por clase.
- Despliegue: dashboard, landing page y memoria técnica.
- Monitoreo: seguimiento de deriva de datos y estabilidad de reglas.

## Observaciones de trazabilidad

Todo el contenido de los entregables se construyó a partir de la evidencia presente en el Notebook original. Cuando fue necesario generar recursos adicionales de presentación, estos se limitaron a sintetizar visualmente métricas, reglas y conclusiones ya justificadas en dicho Notebook.
