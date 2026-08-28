# ============================================================
# YELP DATASET — ANÁLISIS CON PYSPARK
# Proyecto Final: Datos Masivos
# Ejecutar en Google Colab celda por celda
# ============================================================

# ===========================================================
# CELDA 1 — Instalación
# ===========================================================
# !pip install pyspark findspark -q

# ===========================================================
# CELDA 2 — SparkSession
# ===========================================================
import findspark
findspark.init()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType
from pyspark.sql.window import Window
import warnings
warnings.filterwarnings("ignore")

spark = SparkSession.builder \
    .appName("YelpDashboard") \
    .config("spark.driver.memory", "8g") \
    .config("spark.sql.shuffle.partitions", "50") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print(f"PySpark {spark.version} iniciado")

# ===========================================================
# CELDA 3 — Montar Drive y definir rutas
# Sube tus archivos a Drive en una carpeta llamada yelp_dataset/
# ===========================================================

from google.colab import drive
drive.mount("/content/drive")



# Este notebook está diseñado para Google Colab.
# Sube los 5 JSON del Yelp Open Dataset a MyDrive/Proyectos_DM/ y ejecuta de arriba a abajo.
# Los mapas y el dashboard se guardan en /content/ (descárgalos al terminar).
BASE      = "/content/drive/MyDrive/yelp_dataset/"
BIZ_PATH  = BASE + "yelp_academic_dataset_business.json"
REV_PATH  = BASE + "yelp_academic_dataset_review.json"
USER_PATH = BASE + "yelp_academic_dataset_user.json"
CHK_PATH  = BASE + "yelp_academic_dataset_checkin.json"
TIP_PATH  = BASE + "yelp_academic_dataset_tip.json"

# Carpeta en Drive donde se guardarán los resultados
PARQUET_OUT = BASE + "master.parquet"
MODEL_OUT   = BASE + "rf_model"

print("Rutas configuradas OK")

# ===========================================================
# CELDA 4 — Ingesta con PySpark
# review.json pesa ~6.5 GB: esto demuestra por qué se usa Spark
# ===========================================================
print("Cargando archivos JSON...")

df_business = spark.read.json(BIZ_PATH)
df_review   = spark.read.json(REV_PATH)
df_user     = spark.read.json(USER_PATH)
df_checkin  = spark.read.json(CHK_PATH)
df_tip      = spark.read.json(TIP_PATH)

print(f"business : {df_business.count():>10,}")
print(f"review   : {df_review.count():>10,}  <- imposible en Pandas")
print(f"user     : {df_user.count():>10,}  <- imposible en Pandas")
print(f"checkin  : {df_checkin.count():>10,}")
print(f"tip      : {df_tip.count():>10,}")

# ===========================================================
# CELDA 5 — Limpieza de business.json
# ===========================================================
df_biz = df_business.select(
    "business_id", "name", "city", "state",
    "stars", "review_count", "is_open",
    "categories",
    F.col("attributes.RestaurantsTakeOut").alias("takeout"),
    F.col("attributes.WiFi").alias("wifi"),
    F.col("attributes.RestaurantsDelivery").alias("delivery"),
    F.col("attributes.RestaurantsPriceRange2").alias("price_range"),
).filter(
    F.col("business_id").isNotNull() &
    F.col("stars").isNotNull() &
    F.col("review_count").isNotNull()
).withColumn(
    "main_category",
    F.trim(F.split(F.col("categories"), ",")[0])
).withColumn(
    "is_open", F.col("is_open").cast(IntegerType())
)

print(f"Negocios limpios: {df_biz.count():,}")

# ===========================================================
# CELDA 6 — Limpieza de review.json
# ===========================================================
df_rev = df_review.select(
    "review_id", "user_id", "business_id",
    "stars", "useful", "funny", "cool",
    F.to_date("date", "yyyy-MM-dd").alias("review_date"),
    "text"
).filter(
    F.col("business_id").isNotNull() &
    F.col("stars").isNotNull()
)

print(f"Resenas limpias: {df_rev.count():,}")

# ===========================================================
# CELDA 7 — Agregaciones por negocio (checkin y tip)
# ===========================================================
df_chk_agg = df_checkin.withColumn(
    "total_checkins",
    F.size(F.split(F.col("date"), ","))
).select("business_id", "total_checkins")

df_tip_agg = df_tip.groupBy("business_id").agg(
    F.count("*").alias("total_tips"),
    F.sum("compliment_count").alias("total_tip_compliments")
)

# ===========================================================
# CELDA 8 — Agregaciones de reviews por negocio
# Esto es lo que no cabe en Pandas: 6.5 GB de operaciones
# ===========================================================
rev_agg = df_rev.groupBy("business_id").agg(
    F.count("*").alias("review_count_actual"),
    F.round(F.avg("stars"), 3).alias("avg_review_stars"),
    F.round(F.stddev("stars"), 3).alias("std_review_stars"),
    F.sum("useful").alias("total_useful"),
    F.sum("funny").alias("total_funny"),
    F.sum("cool").alias("total_cool"),
    F.round(F.avg("useful"), 2).alias("avg_useful_per_review"),
    F.min("review_date").alias("first_review"),
    F.max("review_date").alias("last_review")
)

print(f"Negocios con resenas: {rev_agg.count():,}")

# ===========================================================
# CELDA 9 — Join maestro
# ===========================================================
df_master = df_biz \
    .join(rev_agg,     on="business_id", how="left") \
    .join(df_chk_agg,  on="business_id", how="left") \
    .join(df_tip_agg,  on="business_id", how="left") \
    .fillna({
        "total_checkins": 0, "total_tips": 0,
        "total_tip_compliments": 0, "total_useful": 0,
        "avg_useful_per_review": 0.0, "std_review_stars": 0.0
    }) \
    .withColumn(
        "engagement_score",
        F.round(
            (F.col("total_useful") + F.col("total_checkins") + F.col("total_tips")) /
            F.greatest(F.col("review_count"), F.lit(1)), 2
        )
    )

print(f"Dataset maestro: {df_master.count():,} filas")
print(f"Columnas: {df_master.columns}")

# Guardar como Parquet en Drive (si cae la sesion no rehaces el trabajo)
df_master.write.mode("overwrite").parquet(PARQUET_OUT)
print(f"Guardado en: {PARQUET_OUT}")

# ===========================================================
# CELDA 10 — ANÁLISIS 1: abiertos vs cerrados
# ===========================================================
status = df_biz.groupBy("is_open").agg(
    F.count("*").alias("count"),
    F.round(F.avg("stars"), 2).alias("avg_stars"),
    F.round(F.avg("review_count"), 0).alias("avg_reviews")
).withColumn(
    "status", F.when(F.col("is_open") == 1, "Abierto").otherwise("Cerrado")
).orderBy("is_open", ascending=False)

status.show()
status_pd = status.toPandas()

# ===========================================================
# CELDA 11 — ANÁLISIS 2: ciudades con mayor tasa de éxito
# ===========================================================
city_df = df_biz.groupBy("city", "state").agg(
    F.count("*").alias("total"),
    F.sum("is_open").alias("abiertos"),
    F.round(F.avg("stars"), 2).alias("avg_rating")
).withColumn(
    "tasa_exito",
    F.round(F.col("abiertos") / F.col("total") * 100, 1)
).filter(F.col("total") >= 200).orderBy("total", ascending=False)

city_df.show(15)
city_pd = city_df.limit(20).toPandas()

# ===========================================================
# CELDA 12 — ANÁLISIS 3: categorías con mayor/menor tasa de éxito
# ===========================================================
cat_df = df_biz.withColumn(
    "category", F.explode(F.split(F.col("categories"), ","))
).withColumn("category", F.trim(F.col("category"))) \
 .groupBy("category").agg(
    F.count("*").alias("total"),
    F.sum("is_open").alias("abiertos"),
    F.round(F.avg("stars"), 2).alias("avg_stars")
).withColumn(
    "tasa_exito",
    F.round(F.col("abiertos") / F.col("total") * 100, 1)
).filter(F.col("total") >= 500)

print("Top 10 categorias con mayor tasa de FRACASO:")
cat_df.orderBy("tasa_exito").show(10)

print("Top 10 categorias con mayor tasa de EXITO:")
cat_df.orderBy("tasa_exito", ascending=False).show(10)

cat_pd = cat_df.orderBy("total", ascending=False).limit(30).toPandas()

# ===========================================================
# CELDA 13 — ANÁLISIS 4: evolución temporal de reseñas
# ===========================================================
temporal_df = df_rev.withColumn("year", F.year("review_date")) \
    .groupBy("year").agg(
        F.count("*").alias("total_reviews"),
        F.round(F.avg("stars"), 2).alias("avg_stars")
    ).filter(F.col("year").between(2005, 2022)) \
    .orderBy("year")

temporal_df.show(20)
temporal_pd = temporal_df.toPandas()

# ===========================================================
# CELDA 14 — ANÁLISIS 5: correlaciones con is_open
# ===========================================================
cols_corr = ["stars", "review_count", "total_checkins",
             "total_tips", "total_useful", "engagement_score"]

print("Correlacion con is_open:")
print("-" * 40)
for col in cols_corr:
    r = df_master.stat.corr(col, "is_open")
    bar = "█" * int(abs(r) * 40)
    print(f"  {col:<25}: {r:+.4f}  {bar}")

# ===========================================================
# CELDA 15 — VISUALIZACIONES con Matplotlib/Plotly
# ===========================================================
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

G = "#639922"  # verde
R = "#E24B4A"  # rojo
B = "#378ADD"  # azul

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Yelp Dataset — Análisis de Éxito y Fracaso de Negocios",
             fontsize=15, fontweight="bold")

# --- 1. Donut abiertos vs cerrados ---
ax = axes[0, 0]
sizes  = status_pd.sort_values("is_open", ascending=False)["count"].values
labels = ["Abiertos", "Cerrados"]
ax.pie(sizes, labels=labels, colors=[G, R], autopct="%1.1f%%",
       startangle=90, wedgeprops=dict(width=0.5))
ax.set_title("Distribución global", fontweight="bold")

# --- 2. Rating promedio ---
ax = axes[0, 1]
vals = status_pd.sort_values("is_open", ascending=False)["avg_stars"].values
bars = ax.bar(["Abiertos", "Cerrados"], vals, color=[G, R], width=0.4)
ax.set_ylim(3.0, 4.3)
ax.set_title("Rating promedio por estado", fontweight="bold")
ax.set_ylabel("Estrellas")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.03,
            f"{v:.2f}", ha="center", fontweight="bold")

# --- 3. Top ciudades tasa de éxito ---
ax = axes[0, 2]
top = city_pd.nlargest(10, "total")
colors = [G if t >= 70 else R for t in top["tasa_exito"]]
ax.barh(top["city"], top["tasa_exito"], color=colors)
ax.axvline(x=70, color="gray", linestyle="--", alpha=0.6, label="70%")
ax.set_title("Tasa de éxito por ciudad (%)", fontweight="bold")
ax.legend()

# --- 4. Evolución temporal ---
ax = axes[1, 0]
ax.fill_between(temporal_pd["year"], temporal_pd["total_reviews"],
                color=B, alpha=0.25)
ax.plot(temporal_pd["year"], temporal_pd["total_reviews"],
        color=B, linewidth=2, marker="o", markersize=4)
ax.set_title("Evolución de reseñas por año", fontweight="bold")
ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

# --- 5. Distribución de ratings ---
ax = axes[1, 1]
rating_pd = df_biz.groupBy("is_open", "stars") \
    .count().orderBy("is_open", "stars").toPandas()
open_r   = rating_pd[rating_pd["is_open"] == 1]
closed_r = rating_pd[rating_pd["is_open"] == 0]
ax.bar(open_r["stars"] - 0.15,   open_r["count"],
       width=0.3, label="Abiertos", color=G, alpha=0.85)
ax.bar(closed_r["stars"] + 0.15, closed_r["count"],
       width=0.3, label="Cerrados", color=R, alpha=0.85)
ax.set_title("Distribución de ratings", fontweight="bold")
ax.set_xlabel("Estrellas")
ax.legend()

# --- 6. Top categorías fracaso ---
ax = axes[1, 2]
fracaso = cat_pd.nsmallest(10, "tasa_exito")
colors_cat = [G if t >= 65 else R for t in fracaso["tasa_exito"]]
ax.barh(fracaso["category"], fracaso["tasa_exito"], color=colors_cat)
ax.set_title("Categorías con mayor fracaso", fontweight="bold")
ax.set_xlabel("% negocios abiertos")

plt.tight_layout()
plt.savefig("/content/yelp_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("Dashboard guardado en /content/yelp_dashboard.png")

# ===========================================================
# CELDA 16 — MODELO CLASIFICADOR (Random Forest)
# ===========================================================
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, Imputer
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# Cargar desde Parquet (más rápido que releer JSONs)
df_model = spark.read.parquet(PARQUET_OUT) \
    .filter(F.col("is_open").isNotNull())

print(f"Dataset para modelo: {df_model.count():,}")
df_model.groupBy("is_open").count().show()

# ===========================================================
# CELDA 17 — Pipeline de ML
# ===========================================================
numeric_cols = ["stars", "review_count", "total_checkins",
                "total_tips", "total_useful", "avg_useful_per_review",
                "engagement_score"]

city_idx  = StringIndexer(inputCol="city",          outputCol="city_idx",  handleInvalid="keep")
state_idx = StringIndexer(inputCol="state",         outputCol="state_idx", handleInvalid="keep")
cat_idx   = StringIndexer(inputCol="main_category", outputCol="cat_idx",   handleInvalid="keep")
imputer   = Imputer(inputCols=numeric_cols, outputCols=numeric_cols, strategy="median")
assembler = VectorAssembler(
    inputCols=numeric_cols + ["city_idx", "state_idx", "cat_idx"],
    outputCol="features",
    handleInvalid="skip"
)

train, test = df_model.randomSplit([0.8, 0.2], seed=42)
print(f"Train: {train.count():,} | Test: {test.count():,}")

# ===========================================================
# CELDA 18 — Entrenar y evaluar modelos
# ===========================================================
auc_eval = BinaryClassificationEvaluator(labelCol="is_open", metricName="areaUnderROC")
acc_eval = MulticlassClassificationEvaluator(labelCol="is_open", metricName="accuracy")

# Baseline: Logistic Regression
lr = LogisticRegression(labelCol="is_open", featuresCol="features", maxIter=20)
pipeline_lr = Pipeline(stages=[city_idx, state_idx, cat_idx, imputer, assembler, lr])

print("Entrenando Logistic Regression...")
model_lr = pipeline_lr.fit(train)
pred_lr  = model_lr.transform(test)
print(f"LR  → AUC: {auc_eval.evaluate(pred_lr):.4f} | Acc: {acc_eval.evaluate(pred_lr):.4f}")

# Random Forest
rf = RandomForestClassifier(labelCol="is_open", featuresCol="features",
                             numTrees=100, maxDepth=10, seed=42)
pipeline_rf = Pipeline(stages=[city_idx, state_idx, cat_idx, imputer, assembler, rf])

print("Entrenando Random Forest (~3 min)...")
model_rf = pipeline_rf.fit(train)
pred_rf  = model_rf.transform(test)
auc_rf   = auc_eval.evaluate(pred_rf)
acc_rf   = acc_eval.evaluate(pred_rf)
print(f"RF  → AUC: {auc_rf:.4f} | Acc: {acc_rf:.4f}")

# Feature importance
rf_stage = model_rf.stages[-1]
feat_names = numeric_cols + ["city", "state", "category"]
importances = sorted(zip(feat_names, rf_stage.featureImportances.toArray()),
                     key=lambda x: x[1], reverse=True)

print("\nFeature Importance (Random Forest):")
for feat, imp in importances:
    bar = "█" * int(imp * 60)
    print(f"  {feat:<25}: {imp:.4f}  {bar}")

# Guardar modelo
model_rf.write().overwrite().save(MODEL_OUT)
print(f"\nModelo guardado en: {MODEL_OUT}")
