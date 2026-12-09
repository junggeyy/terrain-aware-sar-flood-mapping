# Terrain-Aware SAR Flood Mapping

This project evaluates whether DEM-derived flow accumulation and SAR viewing geometry improve optical–radar flood mapping in a steep, confined river valley. Five controlled Random Forest models were compared on a buffered spatial holdout for the **July 14–15, 2021 Ahr Valley flood** (Copernicus EMSR517, AOI15 Bad Neuenahr-Ahrweiler).

## Problem & Objective

Optical imagery (Sentinel-2) captures post-flood vegetation and surface-moisture disruption well, while radar backscatter (Sentinel-1) penetrates cloud cover but is sensitive to steep terrain and viewing geometry. In incised valleys like the Ahr, hillslopes can trigger SAR false alarms and foreshortening/grazing angles can distort backscatter.

This project isolates the incremental value of each data modality on an identical pixel grid and spatial holdout:
- **M1 (Optical):** 9 Sentinel-2 predictors (`NDVI`, `NDWI`, `NBR` for pre, post, and post-minus-pre change)
- **M2 (SAR):** 6 Sentinel-1 predictors (`VV`, `VH` for pre, post, and change)
- **M3 (Fusion):** 15 predictors (`M1 + M2`)
- **M3.1 (+ Hydrology):** 16 predictors (`M3 + log1p_flow`)
- **M4 (+ SAR Geometry):** 17 predictors (`M3.1 + LIA_post_deg`)

The positive target is EMSR517-mapped flood impact on assessed land, combining **flooded area** and **flood trace** polygons.

## Key Results

All five models were trained on the same **62,465** training pixels (46 blocks) and evaluated once on **15,801** held-out pixels (11 spatial blocks, including 2,840 mapped flood pixels) at a fixed **0.50** decision threshold.

| Model | Features | Precision | Recall | F1 | IoU | PR-AUC | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1 (Optical)** | 9 | 0.7062 | 0.7514 | 0.7281 | 0.5724 | 0.7771 | 0.9435 |
| **M2 (SAR)** | 6 | 0.6770 | 0.4134 | 0.5133 | 0.3453 | 0.5912 | 0.8410 |
| **M3 (Optical + SAR)** | 15 | 0.7333 | 0.7454 | 0.7393 | 0.5864 | 0.7934 | 0.9495 |
| **M3.1 (M3 + Flow)** | 16 | 0.7340 | 0.7444 | 0.7392 | 0.5862 | 0.7960 | 0.9497 |
| **M4  (M3.1 + LIA)** | 17 | 0.7351 | 0.7465 | 0.7407 | 0.5882 | 0.8001 | 0.9509 |


### Main Findings

- **Sensor fusion delivers the primary gain:** Combining Sentinel-2 and Sentinel-1 (`M3`) raised flood F1 from `0.7281` (optical alone) and `0.5133` (SAR alone) to `0.7393`, correcting 397 M1 errors while introducing 296 new errors (+101 net pixels, exact McNemar `p = 0.0001`). Optical alone had the highest recall (`0.7514`), whereas fusion improved precision (`0.7062 → 0.7333`).
- **Flow and LIA yield modest global gains but steady ranking improvements:** At the fixed `0.50` threshold, `M3 → M3.1` removed a net 4 false alarms and lost 3 flood detections (+1 net pixel, `p = 1.000`), while `M3.1 → M4` recovered a net 6 flood detections and removed 2 more false alarms (+8 net pixels, `p = 0.536`). Overall, `M4` improved on `M3` by 9 net pixels (100 corrected vs. 91 new errors, `p = 0.563`), while threshold-free **PR-AUC increased monotonically** (`0.7934 → 0.7960 → 0.8001`).
- **Flooded areas are detected more reliably than flood traces:** On the holdout set, `M3` detected `85.6%` of flooded-area pixels (`n = 542`) versus `71.9%` of flood-trace pixels (`n = 2,298`). Relative to `M3`, `M4` detected 8 more flood-trace pixels and 5 fewer flooded-area pixels (+3 net flood detections).

- **Terrain and viewing-geometry effects are localized:** False positives concentrated on gentle valley floors (`≤5°` slope, where FPR rose slightly from `19.77%` in `M3` to `20.16%` in `M4`). On steep hillslopes (`>15°`), `M4` reduced FPR from `0.68%` to `0.51%`. At extreme viewing angles, adding LIA cut FPR from `0.68%` to `0.41%` for `LIA ≤25°` and from `0.86%` to `0.69%` for `LIA >45°` (7 fewer false alarms, 1 fewer flood detection out of 13 flood pixels).

![Held-out pixels in block 74 over hillshade, showing each model's flood classification](outputs/results/block_74_classification_errors.png)

*Held-out Block 74 (mean slope = 16.51°) overlaid on DEM hillshade. SAR alone (M2, F1 = 0.537) misses much of the flood corridor and triggers scattered hillslope false alarms, while optical–SAR fusion (M3, F1 = 0.801) sharply reduces those errors. Adding flow accumulation and post-event LIA (M4) further nudges F1 to 0.805. Compared with M3, M4's net FP removed: +8 (10 removed, 2 added).*

## Input Data & GIS Preprocessing

All prepared inputs live under `data/` and are ready to run directly in the notebooks.

| Path under `data/` | Contents |
| :--- | :--- |
| `optical/` | Sentinel-2 L2A 5-band stacks (`B03, B04, B08, B11, B12`) and `SCL` masks for `2021-06-13` (pre) and `2021-07-21` (post) |
| `sar/` | Sentinel-1 HyP3 RTC `VV`, `VH` (linear Gamma0 power) and `LS` layover/shadow masks for `2021-07-03` (pre) and `2021-07-15` (post), plus `2021-07-15` `LIA` (radians) |
| `hydro/` | AOI-aligned D8 flow accumulation (`Ahr_flowAccumulation_AO15.tif`) and native-grid filled Copernicus GLO-30 DEM (`Ahr_DEM_filled.tif`) |
| `EMSR517_AOI15_reference.gpkg` | Vector layers in `EPSG:32631`: `aoi15`, `flood_reference`, `image_footprint`, and `hydrography_reference` |

<details>
<summary><strong>Data sources and GIS preprocessing workflow</strong></summary>

Before running the Python notebooks, raw satellite scenes, elevation data, and Copernicus reference vectors were downloaded and harmonized to a common 30 m analysis grid (`EPSG:32631`, origin `(768240, 5610360)`, `800 × 1,181` pixels):

1. **Sentinel-2 L2A Optical Imagery (Copernicus Data Space / QGIS)**
   - **Sources:** Pre-event (`2021-06-13`) and post-event (`2021-07-21`) Level-2A products covering tiles `T31UGR` and `T31UGS` (BOA offset `-1000`, quantification value `10000`).
   - **Preprocessing:** Mosaicked adjacent tiles per date, stacked bands in the fixed order `B03, B04, B08, B11, B12`, reprojected/resampled to the 30 m `EPSG:32631` grid, and clipped to AOI15. Corresponding Scene Classification Layer (`SCL`) rasters were aligned with nearest-neighbor resampling to preserve discrete class codes. Reflectance calibration and cloud/shadow masking (`SCL ∈ {4, 5, 6}`) are performed in Notebook `02`.

2. **Sentinel-1 RTC SAR Imagery (Alaska Satellite Facility HyP3 / QGIS)**
   - **Sources:** Pre-event (`2021-07-03`) and post-event (`2021-07-15`) Sentinel-1 IW acquisitions processed via ASF HyP3 GAMMA 30 m Radiometric Terrain Correction (RTC) in linear Gamma0 power scale.
   - **Preprocessing:** Exported `VV`, `VH`, layover/shadow (`LS`) masks, and post-event local incidence angle (`LIA`, radians), then reprojected, grid-snapped, and clipped to the 30 m `EPSG:32631` AOI15 grid (nearest-neighbor for categorical `LS`). Conversion to dB and clear-geometry screening (`LS = 1`) happen in Notebook `02`.

3. **DEM & Hydrological Conditioning (Copernicus GLO-30 / ArcGIS Pro)**
   - **Sources:** Copernicus DEM GLO-30 covering the Ahr catchment.
   - **Preprocessing:** Projected to `EPSG:32632` (meters), hydrologically conditioned via sink filling (`Ahr_DEM_filled.tif`, `1,404 × 1,717` cells), and processed to D8 flow direction and D8 flow accumulation (contributing cell count). The flow accumulation raster was clipped and aligned to the 30 m `EPSG:32631` analysis grid (`Ahr_flowAccumulation_AO15.tif`). The filled DEM is kept in its native `EPSG:32632` grid so Notebook `05` computes Horn slope and hillshade before bilinear alignment to `EPSG:32631`, avoiding reprojection striping.

4. **Flood Reference Data ([Copernicus EMSR517](https://mapping.emergency.copernicus.eu/activations/EMSR517/) / QGIS)**
   - **Sources:** Rapid Mapping activation `EMSR517`, `AOI15` (`MONIT01 v3`), combining post-event Pléiades (`2021-07-20`, source ID `6`) and aerial imagery (`2021-07-16`, source ID `7`).
   - **Preprocessing:** Reprojected to `EPSG:32631`, validated geometries, and consolidated into a single GeoPackage (`EMSR517_AOI15_reference.gpkg`) containing `aoi15`, `flood_reference`, `image_footprint`, and `hydrography_reference`.

</details>

<details>
<summary><strong>Methodology Design</strong></summary>
   
```mermaid
flowchart TD
    A["July 14–15, 2021 Flood<br/>Ahr Valley, Germany"] --> B["AOI15: Bad Neuenahr-Ahrweiler"]
    B --> C["Data Audit<br/>Dates, 30 m grid alignment, coverage & reference quality"]

    C --> S2["Sentinel-2 L2A<br/>Pre (Jun 13) & Post (Jul 21)"]
    C --> S1["Sentinel-1 HyP3 RTC<br/>Pre (Jul 3) & Post (Jul 15)"]
    C --> DEM["Copernicus GLO-30 DEM<br/>(Native EPSG:32632)"]
    C --> REF["Copernicus EMSR517<br/>AOI15 MONIT01 v3"]

    S2 --> SCL["Cloud / Shadow Mask<br/>(SCL 4, 5, 6)"]
    SCL --> MASK["Common Valid-Pixel Mask<br/>(120,149 px)"]
    SCL --> OPT["Optical Features (9)<br/>NDVI, NDWI, NBR<br/>Pre, Post & Change"]

    S1 --> LS["Layover / Shadow &<br/>NoData Mask (LS = 1)"]
    LS --> MASK
    S1 --> SAR["SAR Backscatter (6)<br/>VV & VH (dB)<br/>Pre, Post & Change"]
    S1 --> LIA["Post-Event Local<br/>Incidence Angle (1)"]

    DEM --> HYDRO["Hydrological Conditioning<br/>Sink Fill & D8 Flow Direction"]
    HYDRO --> FLOW["Flow Accumulation (1)<br/>log1p(flow), aligned to 30 m"]

    OPT --> STACK["Aligned 17-Band Feature Stack<br/>(30 m EPSG:32631)"]
    SAR --> STACK
    LIA --> STACK
    FLOW --> STACK

    REF --> LABELS["Binary Reference Labels<br/>Flooded Area + Trace vs. Proxy Unaffected<br/>(Exclude Not Analysed & Hydrography)"]

    MASK --> ELIG["Eligible Pixels<br/>(84,916 assessed land px)"]
    STACK --> ELIG
    LABELS --> ELIG

    ELIG --> SPLIT["Spatial Train / Test Split<br/>2.1 km blocks (20% holdout) + 300 m buffer<br/>Train: 62,465 px | Test: 15,801 px"]

    SPLIT --> M1["M1: Optical (9)"]
    SPLIT --> M2["M2: SAR (6)"]
    SPLIT --> M3["M3: S1 + S2 Fusion (15)"]
    SPLIT --> M31["M3.1: Fusion + Flow (16)"]
    SPLIT --> M4["M4: Fusion + Flow + LIA (17)"]

    M1 & M2 & M3 & M31 & M4 --> EVAL["Held-Out Test Evaluation<br/>(Random Forest, 300 trees, 0.50 threshold)"]
    EVAL --> MET["Metrics & Statistical Tests<br/>Precision, Recall, F1, IoU, PR-AUC,<br/>Subtype Recall & Exact McNemar"]
    MET --> STRAT["Stratified Error & Importance Analysis<br/>Slope, LIA, Flow Accumulation,<br/>Spatial Blocks & Permutation Importance"]
    DEM -. "Horn slope & hillshade<br/>(evaluation only)" .-> STRAT
    STRAT --> COMP["Model Comparison & Mapping<br/>M3 vs. M3.1 vs. M4<br/>Full-AOI Flood Map & Error Previews"]
```
</details>


## Running the Notebooks

Create a virtual environment, install dependencies, and run the notebooks in order (**`02 → 03 → 04 → 05`**; `01` is an optional input verification check):

```bash
git clone https://github.com/junggeyy/terrain-aware-sar-flood-mapping.git
cd terrain-aware-sar-flood-mapping
```
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Notebook | Role | Key outputs |
| :--- | :--- | :--- |
| [01\_input\_check.ipynb](https://www.google.com/search?q=01_input_check.ipynb) | Optional check of raster grid alignment, band counts, vector layers, and DEM units | None |
| [02\_feature\_engineering.ipynb](https://www.google.com/search?q=02_feature_engineering.ipynb) | Calibrates optical/SAR inputs, applies SCL and LS masks, computes indices, changes, flow, and LIA | `outputs/features/predictors.tif`, `common_support.tif`, `model_features.json` |
| [03\_reference\_sampling.ipynb](https://www.google.com/search?q=03_reference_sampling.ipynb) | Rasterizes EMSR517 reference masks and builds the buffered 2.1 km spatial block holdout | `outputs/samples/samples.csv.gz` |
| [04\_random\_forest.ipynb](https://www.google.com/search?q=04_random_forest.ipynb) | Fits M1–M4 on identical splits, scores held-out pixels, and saves metrics and fusion models | `outputs/models/heldout.csv.gz`, `model_metrics.csv`, `experiment.json`, `M3/M3.1/M4.joblib` |
| [05\_results\_and\_maps.ipynb](https://www.google.com/search?q=05_results_and_maps.ipynb) | Runs paired McNemar tests, slope/LIA/flow/block breakdowns, M4 full-AOI mapping, and permutation importance | `outputs/results/M4_flood_impact.tif` and summary PNG figures |


## Attribution & Data Sources

- **Satellite Imagery:** Copernicus Sentinel-1 and Sentinel-2 data (2021); Sentinel-1 RTC products generated via Alaska Satellite Facility (ASF) HyP3.
- **Elevation:** Copernicus DEM GLO-30.
- **Flood Reference:** Copernicus Emergency Management Service Rapid Mapping (EMSR517, AOI15 Bad Neuenahr-Ahrweiler, MONIT01 v3).
