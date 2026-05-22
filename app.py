from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


st.set_page_config(
    page_title="Iris ID3 Dashboard",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

OPENML_URL = "https://www.openml.org/data/get_csv/61/dataset_61_iris.arff"
TARGET_MAP = {0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"}
FEATURE_LABELS = {
    "sepallength": "Largo del sépalo",
    "sepalwidth": "Ancho del sépalo",
    "petallength": "Largo del pétalo",
    "petalwidth": "Ancho del pétalo",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    try:
        df = pd.read_csv(OPENML_URL)
    except Exception:
        iris = load_iris(as_frame=True)
        df = iris.frame.rename(
            columns={
                "sepal length (cm)": "sepallength",
                "sepal width (cm)": "sepalwidth",
                "petal length (cm)": "petallength",
                "petal width (cm)": "petalwidth",
                "target": "class",
            }
        )
        df["class"] = df["class"].map(TARGET_MAP)
    return df


@st.cache_resource
def train_model():
    df = load_data()
    x = df.drop(columns=["class"])
    y = df["class"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )
    model = DecisionTreeClassifier(criterion="entropy", random_state=1)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    return {
        "df": df,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "model": model,
        "accuracy": accuracy_score(y_test, y_pred),
        "report": report,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=model.classes_),
    }


def render_home(bundle):
    st.title("Árbol de Decisión ID3 con el Dataset Iris")
    st.caption(
        "Dashboard interactivo construido a partir del Notebook original, con foco en interpretabilidad y despliegue académico-profesional."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{bundle['accuracy']:.2%}")
    col2.metric("Muestras", len(bundle["df"]))
    col3.metric("Variables", bundle["df"].shape[1] - 1)
    col4.metric("Clases", bundle["df"]["class"].nunique())

    st.markdown(
        """
        ### Resumen del proyecto
        El modelo clasifica flores Iris en tres especies usando un árbol de decisión con criterio de entropía,
        equivalente a la lógica del algoritmo ID3. La principal fortaleza del enfoque es su interpretabilidad:
        el ancho del pétalo domina la primera decisión y permite separar con gran claridad a `Iris-setosa`.
        """
    )

    feature_df = pd.DataFrame(
        {
            "Variable": bundle["x_train"].columns,
            "Importancia": bundle["model"].feature_importances_,
        }
    ).sort_values("Importancia", ascending=True)
    fig = px.bar(
        feature_df,
        x="Importancia",
        y="Variable",
        orientation="h",
        color="Importancia",
        color_continuous_scale=["#cddafd", "#2f5bea"],
        title="Importancia relativa de variables",
    )
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_dataset(bundle):
    st.header("Exploración del dataset")
    df = bundle["df"]
    st.dataframe(df, use_container_width=True)

    left, right = st.columns((1, 1))
    with left:
        st.subheader("Descripción estadística")
        st.dataframe(df.describe(), use_container_width=True)
    with right:
        st.subheader("Distribución por clase")
        counts = df["class"].value_counts().reset_index()
        counts.columns = ["class", "count"]
        fig = px.bar(
            counts,
            x="class",
            y="count",
            color="class",
            text="count",
            color_discrete_sequence=["#183153", "#1b8a89", "#d46a4c"],
        )
        fig.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig, use_container_width=True)


def render_eda(bundle):
    st.header("Análisis exploratorio")
    df = bundle["df"]
    numeric_cols = [c for c in df.columns if c != "class"]
    feature_x = st.selectbox("Variable eje X", numeric_cols, index=2)
    feature_y = st.selectbox("Variable eje Y", numeric_cols, index=3)

    scatter = px.scatter(
        df,
        x=feature_x,
        y=feature_y,
        color="class",
        symbol="class",
        title="Relación entre variables del Iris",
        color_discrete_sequence=["#183153", "#1b8a89", "#d46a4c"],
    )
    scatter.update_layout(height=500)
    st.plotly_chart(scatter, use_container_width=True)

    corr = df[numeric_cols].corr()
    heat = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Blues",
        title="Mapa de correlación",
    )
    heat.update_layout(height=500)
    st.plotly_chart(heat, use_container_width=True)


def render_model(bundle):
    st.header("Modelado y lógica del árbol")
    st.markdown(
        """
        El Notebook entrena `DecisionTreeClassifier(criterion='entropy')`, que replica el criterio de
        ganancia de información propio de ID3. Las reglas más destacadas reportadas en el análisis original son:

        - `petalwidth <= 0.8`: separación perfecta de `Iris-setosa`.
        - `petalwidth > 1.75`: aislamiento casi directo de `Iris-virginica`.
        - `petallength <= 4.95`: ajuste fino para distinguir `Iris-versicolor`.
        """
    )

    st.subheader("Reglas textuales extraídas del árbol entrenado")
    rules = export_text(bundle["model"], feature_names=list(bundle["x_train"].columns))
    st.code(rules, language="text")

    depth_col, leaves_col, criteria_col = st.columns(3)
    depth_col.metric("Profundidad del árbol", bundle["model"].get_depth())
    leaves_col.metric("Número de hojas", bundle["model"].get_n_leaves())
    criteria_col.metric("Criterio", "entropy")


def render_metrics(bundle):
    st.header("Evaluación del modelo")
    classes = list(bundle["model"].classes_)
    cm_df = pd.DataFrame(
        bundle["confusion_matrix"],
        index=[f"Real: {label}" for label in classes],
        columns=[f"Pred: {label}" for label in classes],
    )
    st.dataframe(cm_df, use_container_width=True)

    fig = go.Figure(
        data=go.Heatmap(
            z=bundle["confusion_matrix"],
            x=classes,
            y=classes,
            colorscale="Reds",
            text=bundle["confusion_matrix"],
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        title="Matriz de confusión",
        xaxis_title="Clase predicha",
        yaxis_title="Clase real",
        height=520,
    )
    st.plotly_chart(fig, use_container_width=True)

    report_df = (
        pd.DataFrame(bundle["report"])
        .transpose()
        .reset_index()
        .rename(columns={"index": "segmento"})
    )
    st.subheader("Reporte de clasificación")
    st.dataframe(report_df, use_container_width=True)


def render_prediction(bundle):
    st.header("Predicción interactiva")
    df = bundle["df"]
    numeric_cols = [c for c in df.columns if c != "class"]
    medians = df[numeric_cols].median()

    with st.form("prediction_form"):
        cols = st.columns(2)
        values = {}
        for idx, col in enumerate(numeric_cols):
            with cols[idx % 2]:
                values[col] = st.number_input(
                    FEATURE_LABELS[col],
                    min_value=float(df[col].min()),
                    max_value=float(df[col].max()),
                    value=float(round(medians[col], 2)),
                    step=0.1,
                )
        submitted = st.form_submit_button("Predecir especie")

    if submitted:
        input_df = pd.DataFrame([values])
        prediction = bundle["model"].predict(input_df)[0]
        probabilities = bundle["model"].predict_proba(input_df)[0]
        st.success(f"Especie predicha: {prediction}")
        prob_df = pd.DataFrame(
            {"Clase": bundle["model"].classes_, "Probabilidad": probabilities}
        )
        fig = px.bar(
            prob_df,
            x="Clase",
            y="Probabilidad",
            color="Clase",
            text=prob_df["Probabilidad"].map(lambda x: f"{x:.1%}"),
            color_discrete_sequence=["#183153", "#1b8a89", "#d46a4c"],
        )
        fig.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig, use_container_width=True)


def render_crispml():
    st.header("CRISP-ML documentado")
    stages = [
        ("Comprensión del problema", "Clasificación multiclase de flores a partir de mediciones morfológicas."),
        ("Comprensión de los datos", "Dataset Iris con 150 filas, 4 variables y 3 especies balanceadas."),
        ("Preparación de datos", "Separación de variables y partición entrenamiento/prueba."),
        ("Modelado", "Árbol de decisión con criterio de entropía."),
        ("Evaluación", "Accuracy, reporte por clase y matriz de confusión."),
        ("Despliegue", "Dashboard Streamlit, landing page y memoria técnica."),
        ("Monitoreo", "Seguimiento de deriva de datos y estabilidad de las reglas del árbol."),
    ]
    for idx, (title, description) in enumerate(stages, start=1):
        st.markdown(f"**{idx}. {title}**")
        st.write(description)


bundle = train_model()
section = st.sidebar.radio(
    "Navegación",
    [
        "Inicio",
        "Dataset",
        "EDA",
        "Modelado",
        "Métricas",
        "Predicción",
        "CRISP-ML",
    ],
)

if section == "Inicio":
    render_home(bundle)
elif section == "Dataset":
    render_dataset(bundle)
elif section == "EDA":
    render_eda(bundle)
elif section == "Modelado":
    render_model(bundle)
elif section == "Métricas":
    render_metrics(bundle)
elif section == "Predicción":
    render_prediction(bundle)
else:
    render_crispml()
