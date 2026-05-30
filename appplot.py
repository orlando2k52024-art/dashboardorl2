import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris

# Configuración de página
st.set_page_config(
    page_title="Dashboard IRIS",
    page_icon="🌸",
    layout="wide"
)

# Carga de datos
@st.cache_data
def load_data():
    iris = load_iris(as_frame=True)

    df = iris.frame.copy()

    species_map = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"
    }

    df["species"] = df["target"].map(species_map)

    return df

df = load_data()

# Título
st.title("🌸 Dashboard Dataset IRIS")
st.caption("Visualización interactiva del conjunto de datos IRIS")

st.divider()

# Sidebar
st.sidebar.header("Filtros")

species_selected = st.sidebar.multiselect(
    "Especie",
    options=sorted(df["species"].unique()),
    default=sorted(df["species"].unique())
)

filtered_df = df[df["species"].isin(species_selected)]

# Métricas
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Registros", len(filtered_df))

with col2:
    st.metric(
        "Sepal Length Prom.",
        round(filtered_df["sepal length (cm)"].mean(), 2)
    )

with col3:
    st.metric(
        "Petal Length Prom.",
        round(filtered_df["petal length (cm)"].mean(), 2)
    )

with col4:
    st.metric(
        "Especies",
        filtered_df["species"].nunique()
    )

st.divider()

# Gráficos principales
left, right = st.columns(2)

with left:

    fig_scatter = px.scatter(
        filtered_df,
        x="sepal length (cm)",
        y="petal length (cm)",
        color="species",
        size="petal width (cm)",
        template="plotly_white",
        color_discrete_sequence=px.colors.sequential.Viridis
    )

    fig_scatter.update_layout(
        title="Relación entre Sépalo y Pétalo"
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

with right:

    fig_box = px.box(
        filtered_df,
        x="species",
        y="sepal width (cm)",
        color="species",
        template="plotly_white",
        color_discrete_sequence=px.colors.sequential.Viridis
    )

    fig_box.update_layout(
        title="Distribución del Ancho del Sépalo"
    )

    st.plotly_chart(
        fig_box,
        use_container_width=True
    )

# Segunda fila
left2, right2 = st.columns(2)

with left2:

    fig_hist = px.histogram(
        filtered_df,
        x="petal width (cm)",
        color="species",
        nbins=20,
        template="plotly_white",
        color_discrete_sequence=px.colors.sequential.Viridis
    )

    fig_hist.update_layout(
        title="Distribución del Ancho del Pétalo"
    )

    st.plotly_chart(
        fig_hist,
        use_container_width=True
    )

with right2:

    corr = filtered_df.drop(
        columns=["target", "species"]
    ).corr()

    fig_heatmap = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="Viridis",
        aspect="auto"
    )

    fig_heatmap.update_layout(
        title="Matriz de Correlación"
    )

    st.plotly_chart(
        fig_heatmap,
        use_container_width=True
    )

st.divider()

# Tabla de datos
st.subheader("Datos")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

# Estadísticas descriptivas
st.subheader("Resumen Estadístico")

st.dataframe(
    filtered_df.describe(),
    use_container_width=True
)
