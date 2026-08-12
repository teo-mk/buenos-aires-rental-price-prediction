# Predicción de Precios de Alquiler de Departamentos en Buenos Aires

*[Read in English](README.md)*

Sistema de regresión que estima el alquiler mensual de departamentos en el **Área Metropolitana de Buenos Aires (AMBA)** a partir de ~275.000 publicaciones de Mercado Libre, desarrollado como trabajo práctico final de *Aprendizaje Automático y Aprendizaje Profundo* (Ingeniería en Inteligencia Artificial, Universidad de San Andrés, 2024).

La idea central: en lugar de ajustar un único modelo sobre toda el área metropolitana, **dividir el AMBA en cuatro regiones y ajustar un modelo independiente en cada una**, de modo que cada modelo capture las dinámicas locales de su propio mercado y pueda tunearse por separado. Ese cambio llevó el R² de test de **0,83 a 0,86**, y de **0,75** del baseline.

---

## Resultados

Conjunto de test (27.499 publicaciones), R² sobre el precio en pesos constantes:

| Modelo | R² test | Notas |
|---|---|---|
| Árbol de decisión (baseline) | 0,75 | Mejor de 42 configuraciones de preprocesamiento |
| XGBoost, modelo global único | 0,83 | Tuneado sobre toda el área metropolitana |
| **XGBoost, un modelo por región** | **0,86** | MAE ≈ 3.805 pesos constantes |

Desglose por región del modelo ganador:

| Región | R² test | R² validación |
|---|---|---|
| Capital | 0,90 | 0,86 |
| Norte | 0,70 | 0,79 |
| Oeste | 0,52 | 0,58 |
| Sur | 0,73 | 0,30 |

Capital Federal — el mercado más denso y mejor representado — es donde el enfoque regional más rinde. Las zonas periféricas son notablemente más débiles y, en el caso de Sur, inestables entre validación y test: esas regiones tienen muchas menos publicaciones, y la brecha responde al tamaño de muestra antes que al modelado. Es la limitación honesta del enfoque.

---

## Enfoque

**1. Análisis exploratorio** — [`notebooks/estudio_features.ipynb`](notebooks/estudio_features.ipynb)

Cada una de las 45 columnas fue analizada contra el precio y conservada, transformada o descartada según la evidencia. El dataset es desprolijo de formas instructivas: superficies negativas, departamentos de más de 100.000 m², una columna `Antiguedad` que mezcla antigüedades, años de construcción y texto libre, y flags binarios codificados de cinco maneras distintas entre filas. Este notebook es el núcleo del proyecto y donde se justifican la mayoría de las decisiones.

**2. Preprocesamiento** — [`src/preprocessing.py`](src/preprocessing.py)

En lugar de fijar una única estrategia de limpieza, el preprocesamiento está **parametrizado** sobre cómo tratar los valores fuera de rango (`Map` / `Mean` / `Median` / `Cut`) y los faltantes (`Mean` / `Median` / `Cut`). Todos los estadísticos — rangos, medias, medianas, codificaciones — se calculan **únicamente sobre el split de entrenamiento** y se persisten en `data/preprocessing_data/`, para luego recargarse al transformar validación y test.

La ciudad se maneja con **mean encoding**; una ciudad no vista en entrenamiento se mapea a la ciudad conocida geográficamente más cercana por distancia entre centroides, de modo que el pipeline degrada con elegancia en vez de fallar.

**3. Baseline** — [`notebooks/baseline.ipynb`](notebooks/baseline.ipynb)

Se barre un árbol de decisión sobre las 42 combinaciones válidas de preprocesamiento para responder una pregunta empírica — *¿qué estrategia de limpieza ayuda realmente?* — antes de tunear ningún modelo. Ganó completar tanto los valores inválidos como los faltantes con la media de entrenamiento.

**4. Modelo global** — [`notebooks/final_model.ipynb`](notebooks/final_model.ipynb)

XGBoost, elegido porque el conjunto de features es mayoritariamente categórico y los ensambles de árboles lo manejan sin codificaciones pesadas. Alcanza 0,83 de R² en test.

**5. Extensión regional** — [`extension/`](extension/)

La hipótesis que motivó el proyecto. Tres pasos:

- [`define_polygons.ipynb`](extension/define_polygons.ipynb) traza cuatro polígonos GeoJSON sobre el AMBA — Capital, Norte, Oeste, Sur — y [`assign_polygons.py`](extension/assign_polygons.py) asigna cada publicación a uno, con fallback al polígono más cercano para los puntos que caen fuera de los cuatro.
- [`trenes_subtes.ipynb`](extension/trenes_subtes.ipynb) incorpora el transporte público como señal. [`preprocessing_ext.py`](extension/preprocessing_ext.py) calcula la **distancia haversine a la estación de tren más cercana** para cada publicación, más la **distancia a la estación de subte más cercana** en Capital, donde existe la red.
- [`ext_final_model.ipynb`](extension/ext_final_model.ipynb) entrena y tunea de forma independiente un XGBoost por región, y luego evalúa las predicciones concatenadas.

Como cada región recibe sus propios hiperparámetros, estos difieren marcadamente — Capital admite 400 árboles profundos, mientras que Sur, mucho más escasa, rinde mejor con 26 árboles poco profundos y regularización fuerte.

---

## Estructura del repositorio

```
├── src/preprocessing.py          # Pipeline parametrizado de limpieza y codificación
├── notebooks/
│   ├── data_split.ipynb          # Remoción de outliers, split estratificado
│   ├── estudio_features.ipynb    # EDA completo — 45 features contra el precio
│   ├── baseline.ipynb            # Árbol de decisión sobre 42 configuraciones
│   └── final_model.ipynb         # XGBoost global tuneado
├── extension/
│   ├── define_polygons.ipynb     # Polígonos de regiones sobre el AMBA
│   ├── assign_polygons.py        # Asignación punto-en-polígono
│   ├── trenes_subtes.ipynb       # Geodatos de estaciones de tren y subte
│   ├── preprocessing_ext.py      # Pipeline por región + distancias de transporte
│   └── ext_final_model.ipynb     # Cuatro modelos regionales tuneados por separado
├── data/
│   ├── sample/                   # Muestra estratificada, versionada (ver abajo)
│   └── preprocessing_data/       # Estadísticos y codificaciones de entrenamiento
├── data_extension/extra_data/    # Polígonos, coordenadas de estaciones, centroides
└── docs/
    ├── DATASET.md                # Diccionario de datos y procedencia
    ├── Informe.pdf               # Informe completo
    └── Poster.pdf                # Póster
```

---

## Datos

El dataset subyacente — publicaciones de Mercado Libre de 2021–2022, ajustadas por inflación y anonimizadas a centroides de una grilla de 200 m × 200 m — fue provisto como material de cátedra y **no se redistribuye aquí**.

Lo que sí está versionado es una **muestra estratificada** en [`data/sample/`](data/sample/) (~15k filas de entrenamiento / 4k de validación / 2k de test, 4,5 MB), tomada a lo largo de deciles de precio y regiones para preservar las distribuciones del target y espacial de los datos completos. Alcanza para leer los notebooks, inspeccionar el pipeline y correrlo de punta a punta; las métricas de arriba provienen del dataset completo y no se reproducen exactamente desde la muestra.

Más detalle en [`docs/DATASET.md`](docs/DATASET.md).

---

## Cómo ejecutarlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Los notebooks resuelven rutas relativas a su propio directorio, así que conviene ejecutarlos desde donde están. Orden: `data_split` → `estudio_features` → `baseline` → `final_model`, y luego los notebooks de `extension/`.

Los artefactos de modelos entrenados (`final_model.joblib`, `extension/models.joblib`) no están versionados — al correr los notebooks se regeneran.

---

## Autores

**Teo Manuel Kaucher** y **Lucio Luque Materazzi**
Ingeniería en Inteligencia Artificial, Universidad de San Andrés — Primavera 2024
