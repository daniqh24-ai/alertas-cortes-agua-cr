"""
Tablero de consulta (componente de Inteligencia de Negocios) para el sistema
de alertas de cortes de agua por zona.

Corre con: streamlit run dashboard/app.py
"""
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Alertas de cortes de agua por zona", layout="wide")

CAT_COLS = ["operador", "provincia", "tipo_corte"]
NUM_COLS = ["horas_anticipacion", "longitud_descripcion", "fin_no_especificado"]


@st.cache_data
def cargar_datos():
    df = pd.read_csv("data/avisos_dashboard.csv")
    df["fin_no_especificado"] = df["fin_no_especificado"].astype(bool)
    return df


@st.cache_resource
def cargar_modelo():
    return joblib.load("data/modelo_rf.joblib")


@st.cache_data
def cargar_metricas():
    with open("data/resultados_modelo.json", encoding="utf-8") as f:
        return json.load(f)


def predecir(df, _modelo):
    X = df[CAT_COLS + NUM_COLS].copy()
    X["fin_no_especificado"] = X["fin_no_especificado"].astype(int)
    proba = _modelo.predict_proba(X)[:, 1]
    pred = _modelo.predict(X)
    out = df.copy()
    out["probabilidad_critico"] = proba
    out["prediccion"] = pd.Series(pred).map({0: "Normal", 1: "Crítico"}).values
    return out


def main():
    df = cargar_datos()
    modelo = cargar_modelo()
    metricas = cargar_metricas()
    df_pred = predecir(df, modelo)

    st.title("💧 Sistema de alertas de cortes de agua por zona — Costa Rica")
    st.caption(
        "Tablero de consulta para priorizar avisos por criticidad, con explicación local "
        "de cada predicción. Componente de Inteligencia de Negocios del sistema de calidad."
    )

    with st.sidebar:
        st.header("Filtros")
        operadores = st.multiselect(
            "Operador", sorted(df_pred["operador"].dropna().unique()),
            default=sorted(df_pred["operador"].dropna().unique()),
        )
        provincias = st.multiselect(
            "Provincia", sorted(df_pred["provincia"].unique()),
            default=sorted(df_pred["provincia"].unique()),
        )
        solo_criticos = st.checkbox("Mostrar solo avisos críticos", value=False)

    filtrado = df_pred[
        df_pred["operador"].isin(operadores) & df_pred["provincia"].isin(provincias)
    ]
    if solo_criticos:
        filtrado = filtrado[filtrado["prediccion"] == "Crítico"]

    # --- KPIs ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avisos en vista", len(filtrado))
    col2.metric("Avisos críticos", int((filtrado["prediccion"] == "Crítico").sum()))
    col3.metric(
        "F1 del modelo (prueba)",
        f"{metricas['random_forest_global']['f1']:.3f}",
    )
    col4.metric(
        "AUC del modelo (prueba)",
        f"{metricas['random_forest_global']['auc']:.3f}",
    )

    st.divider()

    tab1, tab2, tab3 = st.tabs(["📍 Avisos por zona", "📊 Criticidad por operador", "🔎 Explicación de un aviso"])

    with tab1:
        st.subheader("Avisos por provincia y operador")
        resumen_zona = (
            filtrado.groupby(["provincia", "operador"])
            .agg(
                avisos=("id_aviso", "count"),
                criticos=("prediccion", lambda s: (s == "Crítico").sum()),
                prob_media=("probabilidad_critico", "mean"),
            )
            .reset_index()
            .sort_values("criticos", ascending=False)
        )
        st.dataframe(resumen_zona, use_container_width=True, hide_index=True)

        st.subheader("Detalle de avisos")
        st.dataframe(
            filtrado[[
                "id_aviso", "operador", "provincia", "tipo_corte",
                "horas_anticipacion", "prediccion", "probabilidad_critico",
            ]].sort_values("probabilidad_critico", ascending=False),
            use_container_width=True, hide_index=True,
        )

    with tab2:
        st.subheader("Proporción de avisos críticos por operador")
        por_operador = (
            filtrado.groupby("operador")["prediccion"]
            .apply(lambda s: (s == "Crítico").mean())
            .sort_values(ascending=False)
        )
        st.bar_chart(por_operador)

        st.subheader("Desempeño del modelo por subgrupo (conjunto de prueba)")
        st.table(pd.DataFrame({
            "Subgrupo": ["AyA y ESPH (centralizados)", "ASADAS y municipalidades (rural o local)"],
            "Precisión": [metricas["ayA_esph_centralizados"]["precision"], metricas["asadas_municipalidades_rural"]["precision"]],
            "Recall": [metricas["ayA_esph_centralizados"]["recall"], metricas["asadas_municipalidades_rural"]["recall"]],
            "F1": [metricas["ayA_esph_centralizados"]["f1"], metricas["asadas_municipalidades_rural"]["f1"]],
        }))

    with tab3:
        st.subheader("Explicación local de un aviso")
        opciones = filtrado.sort_values("probabilidad_critico", ascending=False)["id_aviso"].tolist()
        if opciones:
            seleccion = st.selectbox("Elegí un aviso", opciones)
            fila = filtrado[filtrado["id_aviso"] == seleccion].iloc[0]
            st.write(
                f"**Operador:** {fila['operador']} · **Provincia:** {fila['provincia']} · "
                f"**Tipo de corte:** {fila['tipo_corte']}"
            )
            st.progress(float(fila["probabilidad_critico"]))
            st.write(
                f"Probabilidad estimada de ser crítico (más de 6 horas): "
                f"**{fila['probabilidad_critico']*100:.1f}%** → **{fila['prediccion']}**"
            )
            if fila["fin_no_especificado"]:
                st.info(
                    "Este aviso no tiene duración confirmada. La alerta se basa en el tipo de "
                    "corte y la anticipación reportada, no en una duración garantizada."
                )
            st.caption(
                "Explicación en lenguaje sencillo: el tipo de corte y si la duración está "
                "confirmada son los factores que más mueven esta predicción (ver SHAP/LIME "
                "en el artículo, sección 4.4)."
            )
        else:
            st.write("No hay avisos con los filtros seleccionados.")


if __name__ == "__main__":
    main()
