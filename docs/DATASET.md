# Dataset

## Provenance

The dataset covers apartment rental listings published on **Mercado Libre Argentina during 2021–2022** in the Buenos Aires Metropolitan Area (AMBA), and was supplied as coursework material for a machine learning course at Universidad de San Andrés. It is **not redistributed in this repository** — see [Data](../README.md#data) in the README.

Two properties of the data are worth knowing before reading the notebooks:

- **Prices are inflation-adjusted.** The target is expressed in *constant pesos*, so listings from different months are directly comparable without deflating them yourself. This matters in the Argentine context, where nominal prices over a two-year window would otherwise be dominated by inflation rather than by property characteristics.
- **Locations are anonymised to a grid.** Rather than exact coordinates, the AMBA was tiled into 200 m × 200 m polygons and each listing was snapped to the centroid of its polygon. `LATITUDE` / `LONGITUDE` are therefore centroid coordinates, and many listings share the same point. `id_grid` identifies the polygon.

The full set contains ~278,700 rows and 45 columns.

## Splits

Produced by [`notebooks/data_split.ipynb`](../notebooks/data_split.ipynb):

1. Listings above **1,200,000** constant pesos are dropped as implausible (3,743 rows, 1.34%). The price distribution is bimodal — a dominant mode at plausible rents and a small high tail that the EDA treats as data-entry noise.
2. Stratified 90/10 split into dev / test, stratifying on price *quantile* (50 bins) so both sides carry the same price distribution.
3. Stratified 80/20 split of dev into train / val, same strategy.

| Split | Rows |
|---|---|
| dev | 247,483 |
| train | 197,986 |
| val | 49,497 |
| test | 27,499 |

## Columns

**Target**

| Column | Meaning |
|---|---|
| `precio_pesos_constantes` | Rental price in constant (inflation-adjusted) pesos |

**Location**

| Column | Meaning |
|---|---|
| `id_grid` | ID of the 200 m × 200 m polygon the listing belongs to |
| `LATITUDE`, `LONGITUDE` | Coordinates of that polygon's centroid |
| `ITE_ADD_CITY_NAME` | City |
| `ITE_ADD_STATE_NAME` | Province / GBA zone |
| `ITE_ADD_NEIGHBORHOOD_NAME` | Neighbourhood |

**Property attributes**

| Column | Meaning |
|---|---|
| `TIPOPROPIEDAD` | Property type |
| `STotalM2` | Total surface (m²) |
| `SConstrM2` | Built surface (m²) |
| `Dormitorios` | Bedrooms |
| `Banos` | Bathrooms |
| `Ambientes` | Rooms |
| `Antiguedad` | Age of the property in years |
| `Cocheras` | Garage spaces |
| `ITE_TIPO_PROD` | Condition — `U` used, `N` new, `S` unclassified |
| `Amoblado` | Furnished |

**Listing metadata**

| Column | Meaning |
|---|---|
| `MesListing` | Month the listing was posted |
| `year` | Year the listing was posted |
| `SitioOrigen` | Source of the ad |

**Amenity flags** (binary)

`AccesoInternet`, `AireAC`, `AreaCine`, `AreaJuegosInfantiles`, `AreaParrillas`, `Ascensor`,
`BusinessCenter`, `Calefaccion`, `CanchaTennis`, `Chimenea`, `Cisterna`, `Estacionamiento`,
`EstacionamientoVisitas`, `Gimnasio`, `Jacuzzi`, `Laundry`, `LocalesComerciales`, `Lobby`,
`Pileta`, `PistaJogging`, `Recepcion`, `SalonDeUsosMul`, `SalonFiestas`, `Seguridad`,
`SistContraIncendios`

## Data quality issues found in EDA

[`notebooks/estudio_features.ipynb`](../notebooks/estudio_features.ipynb) documents these in detail. The main ones:

- **Negative values** in surface and count columns — treated as sign-entry errors and mapped to their absolute value.
- **Implausible ranges.** `STotalM2` spans 0 to >100,000. Valid ranges were fixed at `STotalM2`/`SConstrM2` ∈ [20, 300], `Banos` ∈ [0, 10], `Cocheras` ∈ [0, 5].
- **`Antiguedad` is not numeric.** Entries mix integers, floats, free text such as `"años"`, and — frequently — a *construction year* rather than an age. Values above 200 but not in the future are reinterpreted as years and converted.
- **Binary columns are inconsistently encoded**, mixing `No`/`Sí`, `0`/`1`, `0.0`/`1.0` and whitespace-padded variants. `NaN` in these columns was shown to follow the same price distribution as `0`, so it is imputed as `0`.
- **`ITE_ADD_NEIGHBORHOOD_NAME`** has too many missing values across 497 categories to be usable, and is dropped.
- **`TIPOPROPIEDAD`** is constant (all apartments) and carries no signal.

## Extension data

`data_extension/extra_data/` holds the geospatial inputs for the regional models:

| File | Contents |
|---|---|
| `polygons.geojson` | The four region polygons — Capital, Norte, Oeste, Sur |
| `estaciones-de-ferrocarril.csv` | Rail station coordinates |
| `estaciones-de-subte.csv` | Subway station coordinates |
| `trenes_por_region.csv` | Rail stations grouped by region |
| `subtes.csv` | Subway station coordinates, cleaned |
| `centroids.csv` | Per-city centroids, used for mean encoding fallback |
