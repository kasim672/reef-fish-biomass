# Data card: survey and covariate tables

This card describes the site table (`src/surveys/load.py`) and the covariate table (`src/covariates/build.py`).
No model results are reported here. Raw files stay under `data/raw/` (git-ignored). Derived tables are in `data/derived/`.

## 1. Reef fish surveys

**Source.** Reef Life Survey (RLS) and Australian Temperate Reef Collaboration records, dataset "IMOS - National Reef
Monitoring Network Sub-Facility - Global reef fish abundance and biomass" (Method 1 fish and elasmobranch transects),
served by the Australian Ocean Data Network (AODN) WFS service at `https://geoserver-portal.aodn.org.au/geoserver/ows`
(layers `imos:ep_m1_public_data` and `imos:ep_survey_list_public_data`). Catalogue record UUID
`b273fafa-03d6-4fc2-9acf-39d8c06581e5`. No login is needed.

**Licence.** Creative Commons Attribution 4.0 International (stated in the catalogue record).

**Citation (from the catalogue record).** Reef Life Survey (RLS); Institute for Marine and Antarctic Studies (IMAS);
Parks Victoria; Department of Primary Industries (DPI), New South Wales Government; Parks and Wildlife Tasmania;
Department for Environment and Water (DEWNR), South Australia; Integrated Marine Observing System (IMOS).
IMOS - National Reef Monitoring Network Sub-Facility - Global reef fish abundance and biomass. Data downloaded
2026-11-30. Method paper: Edgar, G.J. and Stuart-Smith, R.D. (2014), Systematic global assessment of reef fish
communities by the Reef Life Survey program, Scientific Data, doi:10.1038/sdata.2014.7.

**Subset.** Surveys inside 32 to 180 E and 25 S to 30 N, depth 0 to 30 m, Method 1 only. Downloaded as two CSV
files (survey list 10.5 MB, fish records 240.6 MB; 664,112 records).

**Transect geometry.** One Method 1 transect has two blocks, each 50 m x 5 m, so 500 m2. Transects with no fish
records are kept with zero biomass. A block with no records cannot be told apart from a block that was not surveyed;
8 transects have records in only one block and are still scaled to 500 m2.

**Biomass.** For each record (species, size class L in cm, count N):

    W = a * L^b          (grams, L = total length in cm)
    biomass_kg = N * W / 1000
    biomass_kg_ha = sum(biomass_kg over records of the transect) / 500 m2 * 10,000 m2/ha

`a` and `b` come from the FishBase `estimate` table (snapshot v25.04, Hugging Face dataset `cboettig/fishbase`,
CC BY-NC 4.0; Froese, R. and Pauly, D. (eds.), FishBase, www.fishbase.org). The table gives species-level values and
fills species without their own relationship from genus or (sub)family body-shape groups (`Method_ab` column).
Records of species not in the table (including "Genus sp." names) take the median `a` and `b` of the genus; records
with no genus match are excluded from biomass. Size classes are used at their class value, not at class midpoints
of the underlying bins. The length type of every FishBase pair is assumed to be total length (UNVERIFIED per species).

**Site table.** `data/derived/sites.csv`, one row per site and survey date. Transects of the same site and date are
averaged (`n_transects` counts them). `site_id` is the RLS site code. Columns: `site_id, lat, lon, survey_date,
depth_m, biomass_kg_ha, n_transects, source`, then `country, area, ecoregion, realm, n_species,
rls_biomass_kg_ha, in_red_sea`. `in_red_sea` is a bounding box test (32 to 44 E, 12 to 30 N) that includes the Gulf
of Aqaba. `load_sites(level="site")` returns one row per site (mean over dates).

**Comparison with the biomass column supplied by the source.** The source also supplies a per-record `biomass` value (grams). The column `rls_biomass_kg_ha` holds the site-level value computed from it. At site level, `biomass_kg_ha / rls_biomass_kg_ha` has median 0.77 (range 0.24 to 1.26). The supplied weights follow the FishBase exponent but use a length that is a size-dependent multiple of the size-class label (section 5). Analyses should state which of the two columns they use.

**Known limits.**
- Coordinates are rounded to 0.01 degrees (about 1 km), so a site and its covariate pixel can differ in habitat.
- The subset is dominated by Australia (1,022 of 1,376 sites). Red Sea coverage is small (29 sites, see section 3).
- The MODIS series end in 2021 (SST) and 2022 (chlorophyll-a); surveys run to 2026.
- Observers are volunteers; the data are visual census counts with observer size estimates.
- Large schools produce very high values (maximum site-date value 71,427 kg/ha; maximum site mean over dates 36,072 kg/ha). Use log biomass for modelling.
- The FishBase licence is non-commercial. `sites.csv` contains values computed with those parameters.

## 2. Covariates

`data/derived/covariates.csv` is indexed by `site_id`, one row per site. `data/derived/covariates_units.csv` lists units and
descriptions. SST, chlorophyll-a and GEBCO values are sampled from bulk grids downloaded with `scripts/download_grids.py`
(`src/covariates/grids.py`); a site on a masked cell takes the nearest cell with valid data within 30 km. The first
version of the table used one ERDDAP request per site; those values are kept in `data/derived/covariates_point_cache.csv`
for 197 sites. The models do not use them; `scripts/validate_grid_covariates.py` reads the file as a cross-check of the grid-based values, so it is kept to avoid repeating the slow per-point queries. Coverage is in section 3.

| Column | Unit | Source and definition |
|---|---|---|
| `sst_mean_c` | degree C | NOAA CoastWatch ERDDAP `erdMH1sstdmdayR20190SQ` (MODIS Aqua monthly SST, 4 km), sub-sampled to 0.125 degrees, every 5th month from 2003-01 to 2021 (46 composites): mean |
| `sst_sd_c` | degree C | standard deviation of the 46 composites (includes the seasonal cycle) |
| `sst_seasonal_range_c` | degree C | maximum minus minimum of the calendar-month means of the sampled composites |
| `chl_mean_mg_m3` | mg m-3 | ERDDAP `erdMH1chlamday` (MODIS Aqua monthly chlorophyll-a, 4 km), sub-sampled to 0.125 degrees, every 5th month 2003 to 2022 (46 composites): mean |
| `chl_sd_mg_m3` | mg m-3 | standard deviation of the sampled composites |
| `gebco_depth_m` | m, positive down | ERDDAP `GEBCO_2020`, sub-sampled to 0.025 degrees (every 6th 15 arc-second cell), nearest cell. Negative values mean the cell is land (180 sites, 8 in the Red Sea). The survey depth `depth_m` in `sites.csv` is the better depth for each site |
| `gebco_rugosity_m` | m | standard deviation of GEBCO elevation in the 3 x 3 cell window around the site |
| `dist_coast_km` | km | distance to the nearest edge of Natural Earth 10 m land or minor island polygons (azimuthal equidistant projection per site); 0 if the point is inside a polygon |
| `sst_cell_distance_km`, `chl_cell_distance_km` | km | distance to the grid cell used (diagnostics, excluded from the models) |
| `pop_50km` | people | WorldPop 2020, 1 km, country files: sum of cells within 50 km. Cells in neighbouring countries are not included. |
| `pop_gravity_100km` | people km-2 | sum over cells within 100 km of population / max(distance in km, 1)^2, same country file |
| `s2_b02`, `s2_b03`, `s2_b04`, `s2_b08` | reflectance | Sentinel-2 L2A via Microsoft Planetary Computer, median over valid water pixels in a 1 km box (500 m buffer), up to 2 scenes with under 10 % cloud, 2019 to 2024 |
| `s2_ndwi` | index | (B03 - B08) / (B03 + B08) over water pixels |
| `s2_glcm_contrast_b03` | unitless | grey-level co-occurrence contrast of the green band (16 levels, distance 1, four angles) |
| `s2_water_fraction` | fraction | valid water pixels over valid pixels |
| `s2_n_scenes` | count | scenes with usable pixels |

Sentinel-2 processing: pixels flagged as no data, saturated, shadow, cloud (medium or high), cirrus or snow in the scene
classification layer are masked. Pixels with B08 reflectance above 0.08 are treated as land or surf and excluded.
Reflectance is (DN - 1000) / 10000 for processing baseline 04.00 or later and DN / 10000 otherwise. No atmospheric
glint or depth correction is applied, so values are not benthic reflectance.

Time windows differ from survey dates (surveys 2008 to 2026, climatologies 2003 to 2022). The covariates are
long-term site descriptors, not matched to the survey year.

**Sources, licences and citations.**
- MODIS Aqua ocean colour and SST, NASA Ocean Biology Processing Group, served by NOAA NMFS SWFSC ERD ERDDAP. The server
  states that the data may be used and redistributed for free and carries no warranty. Cite the dataset IDs above.
- GEBCO_2020 grid, GEBCO Compilation Group, doi:10.5285/a29c5465-b138-234d-e053-6c86abc040b9. The DOI resolves through doi.org to the British Oceanographic Data Centre (BODC) catalogue and DataCite lists it as "The GEBCO_2020 Grid - a continuous terrain model of the global oceans and land" (checked 2026-11-30). The GEBCO_2023 grid is doi:10.5285/f98b053b-0cbc-6c23-e053-6c86abc0af7b, also resolving to BODC and listed by DataCite as "The GEBCO_2023 Grid - a continuous terrain model of the global oceans and land" (2023, published by the NERC EDS British Oceanographic Data Centre NOC; checked 2026-11-30). The data in use are GEBCO_2020. DataCite names the rights as the "gebco 2018 licence" (https://www.bodc.ac.uk/data/documents/nodb/599364/); its terms were not read here, so the licence column of the README says see this card and the terms are UNVERIFIED.
- Natural Earth 10 m physical vectors (land, minor islands), public domain (naturalearthdata.com terms of use).
- WorldPop (www.worldpop.org), University of Southampton, 2020 1 km country rasters, CC BY 4.0
  (hub.worldpop.org licence page). Dataset DOI for this product: UNVERIFIED.
- Sentinel-2 L2A, Copernicus programme, accessed through the Microsoft Planetary Computer STAC API without login.

## 3. Coverage

Surveys (`sites.csv`): 2,877 site-date rows, 1,376 sites, 5,417 transects, survey years 2008 to 2026 (19 distinct
years), 20 countries, 4 biogeographic realms (RLS `realm` field). Red Sea box: 30 site-date rows at 29 sites
(Egypt 13 sites, Saudi Arabia 12 sites, Israel 4 sites; Israel has 5 site-date rows), surveyed in 2011, 2014, 2022 and 2025.

Covariates (`covariates.csv`, `results/data/covariate_coverage.json`): 1,376 of 1,376 sites for SST (3 columns),
chlorophyll-a (2), GEBCO depth and rugosity and distance to coast; 1,374 for population (2 sites lie in countries without a
WorldPop file); Sentinel-2 summaries for 34 sites (28 of the 29 Red Sea sites); `s2_n_scenes` is recorded for 40 sites, 6 of which had
no usable scene. Distances from a site to the grid cell used: median 5.4 km (SST) and 6.1 km (chlorophyll-a), maximum 11.5 km and 22.9 km.
Agreement with the earlier per-point values at the 197 sites that have both (Spearman correlation): SST mean 0.994, SST SD 0.976,
SST seasonal range 0.963, chlorophyll-a mean 0.906, GEBCO rugosity 0.965, GEBCO depth 0.604 (median absolute difference 8 m).
Only 10 covariates pass the 70 % coverage rule of the model code; the Sentinel-2 columns are dropped at 1,376 sites.

### Prediction grid covariates

`data/derived/grid_covariates.csv.gz` (0.77 MB, 14,118 cells of `saudi_red_sea_grid_extent.csv.gz`, 12 columns) is built by `python scripts/build_grid_covariates.py` from the same rasters and functions as `covariates.csv`; method in `docs/methodology.md`, section 8. It has no missing values. Coverage and ranges against the 1,376 sites are in `results/data/grid_covariate_coverage.json`. Sentinel-2 columns are not built for the grid (34 of 1,376 sites have them, so the models do not use them). Population uses the WorldPop 2020 Saudi Arabia raster only (CC BY 4.0, already in the data table), so people in neighbouring countries are not counted, as at the sites. Remaining points:

- 709 of 14,118 cells (5.0 %) have a negative `gebco_depth_m`, because the 0.025 degree GEBCO cell used for the site definition is land. The same happens at 180 of 1,376 sites. The mask depth `depth_m` in the grid extent file (0.0125 degrees) is positive for all cells.
- Chlorophyll-a cell distance is above 20 km for 110 cells (maximum 29.9 km, the 30 km limit); SST maximum is 15.4 km. Site maxima are 22.9 km and 11.5 km.
- Ranges: every cell lies inside the site range for SST, chlorophyll-a, GEBCO depth and rugosity, distance to coast and `pop_50km`. The share outside the site range is 0.2 % for `pop_gravity_100km`, 0.2 % for the SST cell distance and 0.3 % for the chlorophyll-a cell distance. The medians differ from the site medians (population within 50 km: 60,046 against 140; chlorophyll-a mean 0.75 against 0.36 mg m-3; SST mean 29.3 against 27.2 degrees C), so grid cells are covered one variable at a time, and joint coverage is judged by the area of applicability, not by this table.
- Licences: GEBCO terms are UNVERIFIED (section 2), so the redistribution of GEBCO-derived columns in this file rests on the same assumption as for `covariates.csv`. WorldPop is CC BY 4.0; Natural Earth is public domain; the MODIS products are free to use according to the server. If the GEBCO terms do not allow it, delete the file and rebuild it locally with the command above.

## 4. FishBase length-weight parameters

Snapshot v25.04 of the FishBase `estimate` and `species` tables, read from the Hugging Face dataset `cboettig/fishbase` (7.9 MB, downloaded with `scripts/download_surveys.py` through `huggingface_hub`). Licence CC BY-NC 4.0. Citation: Froese, R. and Pauly, D. (eds.), FishBase, www.fishbase.org. The derived `sites.csv` contains values computed with these parameters and is therefore for non-commercial use; this repository does not grant a wider licence for it. The licence of the Hugging Face mirror itself was not checked separately (UNVERIFIED).

## 5. Biomass mismatch investigation

The source supplies a per-record biomass in grams. Site-level ratio recomputed / supplied: median 0.77, mean 0.79, interquartile range 0.69 to 0.87, range 0.24 to 1.26 over 2,877 site-date rows. Investigation (`scripts/investigate_biomass_columns.py`, output `data/derived/biomass_column_comparison.csv`, 645,448 species-level records of 664,112):

- The supplied per-record weight follows W = a L^b with the same exponent b as FishBase (the slope between size classes equals b to four digits). The length-weight parameters and the transect area are therefore not the cause.
- The supplied weight corresponds to a length of k times the size-class label, where k depends on the size class only and is identical across species (interquartile range of k within a class 0.0001 to 0.0002). k = 1.200 for classes 2.5 to 15 cm, 1.165 (20 cm), 1.072 (25), 1.013 (30), 0.969 (35), 0.918 (40), and 0.920 to 0.924 for classes of 50 cm and above. The recomputed column uses k = 1 (the size-class label taken as total length).
- Why the source applies this factor is UNVERIFIED. A correction for visual size-estimation bias is a possible reason, but no source document was checked.
- Decision: both columns stay in the table. `biomass_kg_ha` (k = 1, public FishBase parameters, reproducible from public inputs) is the model target. `rls_biomass_kg_ha` is a sensitivity target. The size-class convention of the source and the length type of each FishBase relation remain UNVERIFIED. Nothing has been fitted with either column.

## 6. Detection dataset

**Brackish dataset** (Pedersen, Haurum, Gade, Moeslund and Madsen, CVPR Workshops 2019; `Pedersen2019_brackish`). Underwater images of fish, crabs, starfish, jellyfish and other animals from permanently mounted cameras in a Danish brackish-water strait (Limfjorden); the source paper describes it as the first annotated underwater image dataset captured in temperate brackish waters. It is not a coral reef dataset.

- Copy used: Hugging Face mirror `moondream/brackish_underwater` (parquet; images counted by code, `results/data/brackish_counts.json`: train 9,967, validation 1,238, test 1,239). Downloaded size 537,360,068 bytes with `scripts/download_video_data.py`. Boxes are stored as fractions of image width and height.
- Licence: CC BY 4.0, as stated on the Hugging Face dataset card of the mirror (`moondream/brackish_underwater`, checked 2026-11-30). The mirror is not the original distributor. A second redistribution (`dronefreak/Brackish`) states that Aalborg University's own dataset page and research-portal entry give no explicit licence and that CC BY 4.0 is the licence stated by the Roboflow export it was taken from; this was not independently confirmed. The licence of the original release is therefore UNVERIFIED and CC BY 4.0 is the best available evidence.
- Boxes in the files (fish plus small_fish): train 11,364, validation 1,470, test 1,286; images with at least one fish 4,697, 581 and 568; at most 20 fish per image. Other classes: crab, starfish, jellyfish, shrimp.
- Task here: single class `fish` (classes `fish` and `small_fish` merged, `configs/video.yaml`). Other animal classes are ignored.
- Split: the source paper states that the dataset was split randomly into 80 % training, 10 % validation and 10 % test data (Pedersen et al. 2019, section on the baseline evaluation), that is at frame level. The file names carry the recording interval and a frame number, for example `2019-02-22_22-21-31to2019-02-22_22-21-44_1-0062_jpg.rf.<hash>.jpg`; the part before the frame number identifies the video sequence. In the supplied shards there are 89 sequences in train, 89 in validation and 88 in test, and every sequence of the validation and test splits also occurs in train (all 1,238 validation and all 1,239 test images). The supplied split therefore leaks near-duplicate frames and test scores on it would be optimistic. `BrackishParquet(..., split_by="sequence")` pools the three shards and assigns whole sequences to splits (80/10/10 of frames, seed 0): train 9,943 images in 73 sequences, validation 1,243 in 8, test 1,258 in 8, with no shared sequence. `configs/video.yaml` uses this split by default (`dataset.split_by`). Sequences are few and unequal in length, so scores on 8 test sequences are noisy. Images carry a Roboflow suffix (`.rf.<hash>`), so some images may be augmented copies; this was not checked.
- Domain gap: turbid temperate water, fixed camera, against tropical reef video. Scores on this dataset do not transfer to reef video.

**Detector weights:** torchvision Faster R-CNN ResNet-50 FPN v2 COCO weights (`fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth`, 0.18 GB, BSD-3-Clause per torchvision), downloaded from `download.pytorch.org` with `scripts/download_video_data.py`, which checks the size (175,221,657 bytes) and the SHA-256 checksum.

## 7. Deferred downloads

- DeepFish video dataset: 7.6 GB archive, not downloaded because of its size. It is not required by any script in this repository. To use it, obtain the archive from the dataset authors or from the Hugging Face mirror cited as `DeepFish_hf` in `docs/literature_review.md`, check its licence, and register a loader in `src/video/registry.py`.
