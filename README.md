# WillItThrive — Predicción de supervivencia de negocios con PySpark

Modelo de clasificación binaria que predice si un negocio seguirá operando, entrenado sobre el
**Yelp Open Dataset** con PySpark y MLlib. El proyecto compara tres algoritmos en dos iteraciones
de ingeniería de variables y documenta la mejora obtenida al pasar de 10 a 23 features.

**Mejor modelo: Gradient Boosted Trees — AUC 0.8225, exactitud 84.4%**

---

## Resultados

Dataset maestro de **150,346 negocios** tras unir e agregar `business`, `review`, `checkin` y `tip`.
División 80/20: 120,491 registros de entrenamiento, 29,855 de prueba.

### Iteración 1 — 10 variables base

| Modelo | AUC | Exactitud |
|---|---|---|
| Logistic Regression | 0.6395 | 79.40% |
| Random Forest | 0.7008 | 79.78% |

La primera versión reveló un problema: las variables con más peso eran `category` (0.354) y
`city` (0.270), es decir, el modelo predecía sobre todo a partir de *dónde* y *qué* era el negocio,
no de su comportamiento. Eso motivó la segunda iteración.

### Iteración 2 — 23 variables con ingeniería de features

| Modelo | AUC | Exactitud |
|---|---|---|
| Logistic Regression | 0.7654 | 82.40% |
| Random Forest | 0.7983 | 83.45% |
| **Gradient Boosted Trees** | **0.8225** | **84.39%** |

El AUC de la regresión logística subió 0.126 puntos y el de Random Forest 0.098 respecto a la
iteración 1 — la ganancia vino del feature engineering, no del cambio de algoritmo.

### Variables más importantes (Random Forest, v2)

| Variable | Importancia |
|---|---|
| `anios_activo` | 0.2309 |
| `macro_category` | 0.1267 |
| `tiene_delivery` | 0.1113 |
| `tiene_takeout` | 0.0691 |
| `engagement_score` | 0.0468 |
| `promedio_resenas_anual` | 0.0419 |
| `total_tips` | 0.0414 |
| `avg_fans_reviewers` | 0.0373 |

La antigüedad del negocio domina la predicción, seguida por la categoría y por si ofrece
entrega a domicilio o comida para llevar.

---

## Variables construidas

Las 13 features añadidas en la iteración 2 se agrupan en cuatro familias:

- **Temporales**: `anios_activo` (desde la primera reseña hasta la última), `promedio_resenas_anual`
- **Sentimiento**: `pct_resenas_malas`, `pct_resenas_buenas`, `polarizacion` (desviación estándar
  de las estrellas por negocio — mide si las opiniones están divididas)
- **Interacción**: `engagement_score` combinando check-ins, tips y reseñas útiles
- **Atributos**: `tiene_delivery`, `tiene_takeout`, `price_range`, `wifi`, y una reagrupación de
  las ~1,300 categorías originales de Yelp en macro-categorías. La más grande, `Food & Restaurants`,
  concentra 50,619 negocios.

---

## Stack

PySpark · MLlib (GBTClassifier, RandomForestClassifier, LogisticRegression) · Parquet ·
Folium · Pandas · Matplotlib · Streamlit

Caching intermedio en Parquet para no reprocesar los JSON en cada iteración.

---

## Visualizaciones

Nueve mapas coropléticos generados con Folium:

| Archivo | Contenido |
|---|---|
| [`mapa1_distribucion.html`](mapas/mapa1_distribucion.html) | Distribución geográfica de negocios |
| [`mapa2_tasa_exito.html`](mapas/mapa2_tasa_exito.html) | Tasa de supervivencia por zona |
| [`mapa3_resenas.html`](mapas/mapa3_resenas.html) | Densidad de reseñas |
| [`mapa4_distribucion_estado.html`](mapas/mapa4_distribucion_estado.html) | Agregado por estado |
| [`mapa5_tasa_exito_estado.html`](mapas/mapa5_tasa_exito_estado.html) | Tasa de supervivencia por estado |
| [`mapa6_resenas_estado.html`](mapas/mapa6_resenas_estado.html) | Reseñas por estado |
| [`mapa7_precio_estado.html`](mapas/mapa7_precio_estado.html) | Rango de precios por estado |
| [`mapa8_food_heatmap.html`](mapas/mapa8_food_heatmap.html) | Mapa de calor de restaurantes |
| [`mapa9_cerrados_estado.html`](mapas/mapa9_cerrados_estado.html) | Concentración de cierres |

Más un dashboard exploratorio y gráficas de evolución temporal en `figuras/`.

![Dashboard exploratorio](figuras/dashboard_principal.png)

---

## Reproducirlo

Los datos **no están en este repositorio**: el Yelp Open Dataset pesa alrededor de 10 GB y su
acuerdo de uso no permite redistribuirlo. Descárgalo desde
[yelp.com/dataset](https://www.yelp.com/dataset) y coloca los cinco archivos JSON en `data/`.

```bash
pip install -r requirements.txt
jupyter notebook willitthrive_pyspark.ipynb
```

**Nota sobre rutas**: el notebook está pensado para Google Colab y lee los JSON de `/content/drive/MyDrive/yelp_dataset/`. Si lo corres en tu computadora, cambia la variable `BASE` de la celda de rutas por `data/`.

---

## Estructura

```
├── willitthrive_pyspark.ipynb    # Notebook principal (Google Colab)
├── yelp_pyspark.py               # El mismo análisis como script
├── app.py                        # App de Streamlit para consultar el modelo (usa modelo_final/)
├── requirements.txt
├── informe/
│   ├── articulo_academico.pdf    # Artículo del proyecto
│   ├── reporte_cientifico.docx
│   └── presentacion_web.html     # Página de presentación
├── mapas/                        # 9 mapas de Folium (HTML)
└── figuras/                      # Dashboard y gráficas
```

---

Proyecto desarrollado para la asignatura de Datos Masivos, Licenciatura en Ciencia de Datos,
UNAM FES Acatlán. Autor: Arturo Jaramillo Salmerón.
