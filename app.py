import streamlit as st
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.types import *
from pyspark.sql import functions as F

st.set_page_config(
    page_title="WillItThrive? — Yelp Business Predictor",
    page_icon="🍽️",
    layout="wide"
)

@st.cache_resource
def load_spark_and_model():
    spark = SparkSession.builder \\
        .appName("WillItThrive") \\
        .config("spark.driver.memory", "4g") \\
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    model = PipelineModel.load("modelo_final")
    return spark, model

spark, model = load_spark_and_model()

# --- HEADER ---
st.title("🍽️ WillItThrive?")
st.markdown("### Predice si un negocio estará **abierto o cerrado** en el futuro")
st.markdown("---")

# --- SIDEBAR ---
st.sidebar.header("📋 Ingresa los datos del negocio")

nombre     = st.sidebar.text_input("Nombre del negocio", "Mi Restaurante")
categoria  = st.sidebar.selectbox("Macro-categoría", [
    "Food & Restaurants", "Bars & Nightlife", "Health & Medical",
    "Beauty & Spas", "Shopping & Retail", "Home Services",
    "Automotive", "Fitness & Sports", "Arts & Entertainment",
    "Hotels & Travel", "Education", "Professional Services",
    "Pets", "Food & Drink Stores", "Other"
])
estado     = st.sidebar.selectbox("Estado", [
    "AZ", "CA", "CO", "FL", "GA", "IL", "IN", "LA", "MO",
    "NC", "NJ", "NV", "NY", "OH", "OR", "PA", "TN", "TX", "WA"
])

st.sidebar.markdown("---")
st.sidebar.subheader("⭐ Ratings y reseñas")
stars           = st.sidebar.slider("Rating promedio", 1.0, 5.0, 3.5, 0.5)
review_count    = st.sidebar.number_input("Número de reseñas", 0, 5000, 50)
pct_malas       = st.sidebar.slider("% Reseñas malas", 0.0, 100.0, 30.0, 1.0)
polarizacion    = st.sidebar.slider("Polarización (varianza en ratings)", 0.0, 2.5, 0.8, 0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Engagement")
total_checkins  = st.sidebar.number_input("Total de check-ins", 0, 10000, 50)
total_tips      = st.sidebar.number_input("Total de tips", 0, 1000, 10)
total_useful    = st.sidebar.number_input("Votos útiles totales", 0, 10000, 100)
clientes_leales = st.sidebar.number_input("Clientes que repiten visita", 0, 500, 5)
anios_activo    = st.sidebar.slider("Años activo en Yelp", 0, 15, 2)
pico_anual      = st.sidebar.number_input("Pico de reseñas en un año", 0, 1000, 20)

st.sidebar.markdown("---")
st.sidebar.subheader("🏪 Atributos del negocio")
tiene_delivery  = st.sidebar.checkbox("Tiene Delivery")
tiene_takeout   = st.sidebar.checkbox("Tiene Takeout")
tiene_wifi      = st.sidebar.checkbox("Tiene WiFi")
price_range     = st.sidebar.select_slider("Rango de precio", [1, 2, 3, 4], 2)

# --- PREDICCIÓN ---
if st.sidebar.button("🔮 Predecir", use_container_width=True):

    pct_buenas   = 100.0 - pct_malas
    avg_useful   = round(total_useful / max(review_count, 1), 2)
    engagement   = round((total_useful + total_checkins + total_tips) / max(review_count, 1), 2)
    promedio_res = round(review_count / max(anios_activo, 1), 1)

    schema = StructType([
        StructField("business_id",            StringType(),  True),
        StructField("stars",                  FloatType(),   True),
        StructField("review_count",           IntegerType(), True),
        StructField("total_checkins",         IntegerType(), True),
        StructField("total_tips",             IntegerType(), True),
        StructField("total_useful",           IntegerType(), True),
        StructField("avg_useful_per_review",  FloatType(),   True),
        StructField("engagement_score",       FloatType(),   True),
        StructField("pct_resenas_malas",      FloatType(),   True),
        StructField("pct_resenas_buenas",     FloatType(),   True),
        StructField("polarizacion",           FloatType(),   True),
        StructField("clientes_leales",        IntegerType(), True),
        StructField("avg_visitas_repetidas",  FloatType(),   True),
        StructField("pico_resenas_anual",     IntegerType(), True),
        StructField("promedio_resenas_anual", FloatType(),   True),
        StructField("anios_activo",           IntegerType(), True),
        StructField("ratio_elite",            FloatType(),   True),
        StructField("avg_stars_reviewers",    FloatType(),   True),
        StructField("avg_fans_reviewers",     FloatType(),   True),
        StructField("tiene_delivery",         IntegerType(), True),
        StructField("tiene_takeout",          IntegerType(), True),
        StructField("tiene_wifi",             IntegerType(), True),
        StructField("price_range_num",        FloatType(),   True),
        StructField("state",                  StringType(),  True),
        StructField("macro_category",         StringType(),  True),
    ])

    row = [(
        "input_001",
        float(stars), int(review_count), int(total_checkins),
        int(total_tips), int(total_useful), float(avg_useful),
        float(engagement), float(pct_malas), float(pct_buenas),
        float(polarizacion), int(clientes_leales), 1.0,
        int(pico_anual), float(promedio_res), int(anios_activo),
        0.05, float(stars), 5.0,
        int(tiene_delivery), int(tiene_takeout), int(tiene_wifi),
        float(price_range), estado, categoria
    )]

    df_input = spark.createDataFrame(row, schema=schema)
    pred     = model.transform(df_input)
    result   = pred.select("prediction", "probability").collect()[0]

    prediccion   = int(result["prediction"])
    prob_exito   = round(float(result["probability"][1]) * 100, 1)
    prob_cierre  = round(100 - prob_exito, 1)

    st.markdown("## 🔮 Resultado de la predicción")
    col1, col2, col3 = st.columns(3)

    with col1:
        if prediccion == 1:
            st.success(f"## ✅ ABIERTO")
            st.markdown("El modelo predice que este negocio **sobrevivirá**")
        else:
            st.error(f"## ❌ CERRADO")
            st.markdown("El modelo predice que este negocio **cerrará**")

    with col2:
        st.metric("Probabilidad de éxito",  f"{prob_exito}%")

    with col3:
        st.metric("Probabilidad de cierre", f"{prob_cierre}%")

    st.markdown("---")

    # Barra de probabilidad
    st.markdown("### Confianza del modelo")
    st.progress(int(prob_exito))

    # Resumen de inputs
    st.markdown("### 📋 Resumen del negocio evaluado")
    resumen = pd.DataFrame({
        "Variable": ["Nombre", "Categoría", "Estado", "Rating", "Reseñas",
                     "% Reseñas malas", "Check-ins", "Clientes leales",
                     "Delivery", "WiFi", "Precio"],
        "Valor": [nombre, categoria, estado, stars, review_count,
                  f"{pct_malas}%", total_checkins, clientes_leales,
                  "Sí" if tiene_delivery else "No",
                  "Sí" if tiene_wifi else "No",
                  "$" * price_range]
    })
    st.dataframe(resumen, use_container_width=True, hide_index=True)

else:
    st.info("👈 Ingresa los datos del negocio en el panel izquierdo y presiona **Predecir**")

    st.markdown("### 💡 ¿Cómo funciona?")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📊 Dataset**")
        st.markdown("Entrenado con +150,000 negocios reales del Yelp Open Dataset (~10 GB)")
    with col2:
        st.markdown("**⚙️ Tecnología**")
        st.markdown("PySpark MLlib — procesamiento distribuido de 7M+ reseñas")
    with col3:
        st.markdown("**🎯 Modelo**")
        st.markdown("Random Forest / GBT con 23 features de ingeniería de características")
