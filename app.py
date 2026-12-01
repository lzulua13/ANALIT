import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="Dashboard EDA", page_icon="📊", layout="wide")


def generar_datos():
    """Genera 100 filas con 10 columnas de datos aleatorios."""
    rng = np.random.default_rng()

    df = pd.DataFrame({
        "edad": rng.integers(18, 71, size=100),
        "ingresos": rng.normal(3500, 1200, size=100).round(2),
        "gasto_mensual": rng.uniform(100, 1500, size=100).round(2),
        "puntuacion": rng.normal(70, 15, size=100).clip(0, 100).round(1),
        "visitas": rng.integers(1, 31, size=100),
        "categoria": rng.choice(["Básica", "Estándar", "Premium"], size=100),
        "region": rng.choice(
            ["Norte", "Sur", "Este", "Oeste"], size=100
        ),
        "canal": rng.choice(
            ["Web", "Móvil", "Tienda"], size=100
        ),
        "convertido": rng.choice([True, False], size=100),
        "fecha": rng.choice(
            pd.date_range("2025-01-01", periods=365, freq="D"), size=100
        ),
    })

    # Añade algunos valores faltantes para mostrar su análisis en el EDA.
    indices_ingresos = rng.choice(df.index, size=4, replace=False)
    indices_categoria = rng.choice(df.index, size=3, replace=False)
    df.loc[indices_ingresos, "ingresos"] = np.nan
    df.loc[indices_categoria, "categoria"] = None

    return df


if "datos" not in st.session_state:
    st.session_state.datos = generar_datos()


st.title("📊 Dashboard de datos aleatorios")
st.write(
    "Explora un conjunto sintético de **100 muestras y 10 columnas** "
    "con estadísticas y gráficos de análisis exploratorio."
)

if st.button("🎲 Generar nuevos datos"):
    st.session_state.datos = generar_datos()

df = st.session_state.datos

# Indicadores principales
col1, col2, col3 = st.columns(3)
col1.metric("Muestras", df.shape[0])
col2.metric("Columnas", df.shape[1])
col3.metric("Valores faltantes", int(df.isna().sum().sum()))

tab_resumen, tab_datos, tab_eda = st.tabs(
    ["Resumen", "Datos", "Análisis exploratorio (EDA)"]
)

with tab_resumen:
    st.subheader("Vista general")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Tipos de datos")
    tipos = df.dtypes.astype(str).rename("Tipo de dato").to_frame()
    st.dataframe(tipos, use_container_width=True)

with tab_datos:
    st.subheader("Conjunto de datos completo")
    st.dataframe(df, use_container_width=True)

    st.download_button(
        label="⬇️ Descargar datos como CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="datos_aleatorios.csv",
        mime="text/csv",
    )

with tab_eda:
    st.subheader("Estadísticas descriptivas")
    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True,
    )

    st.subheader("Valores faltantes por columna")
    faltantes = (
        df.isna()
        .sum()
        .rename_axis("columna")
        .reset_index(name="valores_faltantes")
    )
    fig_faltantes = px.bar(
        faltantes,
        x="columna",
        y="valores_faltantes",
        title="Valores faltantes",
    )
    st.plotly_chart(fig_faltantes, use_container_width=True)

    st.subheader("Distribución de una columna")
    columna = st.selectbox("Selecciona una columna", df.columns)
    serie = df[columna].dropna()

    if pd.api.types.is_numeric_dtype(df[columna]):
        fig_distribucion = px.histogram(
            df,
            x=columna,
            nbins=20,
            title=f"Distribución de {columna}",
        )
    else:
        conteos = serie.astype(str).value_counts().rename_axis(
            columna
        ).reset_index(name="cantidad")
        fig_distribucion = px.bar(
            conteos,
            x=columna,
            y="cantidad",
            title=f"Frecuencia de {columna}",
        )

    st.plotly_chart(fig_distribucion, use_container_width=True)

    columnas_numericas = df.select_dtypes(include="number").columns
    if len(columnas_numericas) > 1:
        st.subheader("Correlación entre columnas numéricas")
        correlacion = df[columnas_numericas].corr()
        fig_correlacion = px.imshow(
            correlacion,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matriz de correlación",
        )
        st.plotly_chart(fig_correlacion, use_container_width=True)