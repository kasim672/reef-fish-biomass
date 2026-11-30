# Literature review: satellite covariates, spatial models and video for reef fish biomass

Review type: scoping review (narrative synthesis, no meta-analysis).
Date of search: 2026-11-30. Sources: Crossref API (record checks and bibliographic queries), PubMed record pages, general web search, publisher and repository pages. The search was not exhaustive and is not a systematic review. Citation keys refer to `docs/references.bib`. Every DOI cited was resolved against its Crossref record on the search date, with the exceptions listed under "Verification status".

## 1. Question

Which satellite-derived habitat, oceanographic and seascape covariates predict reef fish biomass at survey sites, how well do predictions transfer to unsurveyed reefs under spatial cross-validation, and how much uncertainty does upscaling to a Red Sea reef map carry?

## 2. Biomass and productivity

Standing biomass is the quantity most surveys report. It is the mass of fish per unit area at the time of the survey, and it is computed from counts and body lengths. Productivity is the mass of new tissue produced per unit area and time. The two are related but are not the same quantity. Morais, Connolly and Bellwood (2020) combined large-scale empirical data with a modelling approach and report that productivity and biomass respond differently to overexploitation, so that their relationship can decouple under fishing (Morais2020_human). Biomass alone is therefore an incomplete indicator of what a reef can sustain.

Morais and Bellwood set out principles for estimating fish productivity on coral reefs (Morais2020_principles). The R package `rfishprod` by the same first author implements individual-level estimates and combines von Bertalanffy growth estimates with deterministic or stochastic mortality rates (Morais_rfishprod; MIT licence stated in the package DESCRIPTION file). Related work covers global drivers of reef fish growth (Morais2018_global), the contribution of pelagic subsidies to production on a degraded reef (Morais2019_pelagic), a shift in energetic dynamics after severe coral loss (Morais2020_severe), and plankton subsidies delivered by planktivorous fishes to coral reefs at large scale (Morais2021_spatial). A further paper is titled "Sustained productivity and the persistence of coral reef fisheries" (Morais2023_sustained); its abstract was not available through Crossref and its content is not summarised here. An earlier paper describes spatial patterns of standing biomass across Brazilian reefs (Morais2017_spatial). A paper on small reef fishes is titled "Small coral reef fishes with large ecological footprints" (Collins2024_small); it is listed because small fishes are poorly sampled by standard transects, which is an inference and not a statement from that paper.

This repository estimates standing biomass only. Productivity is outside the scope of the first experiments. A productivity layer would need growth and mortality parameters per species, which survey data do not contain.

## 3. Length-weight relationships

Survey programmes record counts by length class. Biomass follows from a length-weight relationship of the form W = a L^b, where W is mass, L is length, and a and b are species-specific parameters. Froese (2006) reviews the cube law, condition factor and length-weight relationships and makes recommendations for their use (Froese2006_cube). Froese, Thorson and Reyes (2014) describe a Bayesian approach for estimating length-weight parameters of species with few or no direct estimates (Froese2014_a). FishBase is the usual source of the parameters; the version, the access date and the fallback rule for species without parameters must be recorded with the data (FishBase use is not cited here and its current licence is UNVERIFIED). The conversion step is a source of error that is independent of the satellite model, and the experimental protocol treats it as one.

## 4. Open survey programmes

Reef Life Survey (RLS) is a diver-based programme that uses standardised transects. The data descriptor reports 134,759 abundance records of 2,367 fish taxa from 1,879 sites on coral and rocky reefs worldwide (Edgar2014_systematic). Two further papers by RLS-affiliated authors report continent-wide declines in shallow reef life over a decade of ocean warming (Edgar2023_continentwide) and global hotspots of fish diversity from abundance and functional traits (StuartSmith2013_integrating). Their data sources were not checked. RLS records are now hosted in the AODN data portal according to the programme website. Three points are UNVERIFIED and must be checked before any download: the licence of the current data files (the 2014 article is licensed CC BY-NC-SA 3.0, which does not settle the data licence), whether the portal needs a login, and whether any RLS sites lie in the Red Sea.

Other sources are regional. Global analyses of reef fish biomass include the bright-spots study (Cinner2016_bright) and the recovery-potential study (MacNeil2015_recovery). Whether their site-level tables are open without a request is UNVERIFIED. Red Sea site data appear in published studies (Section 8), and the data availability statement of each paper must be read before reuse.

## 5. Remote-sensing and gridded predictors of reef fish biomass

Human influence is the best-documented predictor. Cinner and colleagues report that fish biomass inside marine reserves declined along a gradient of human impact in the surrounding area (Cinner2018_gravity). Maire and colleagues estimate accessibility from travel time to the nearest settlement or market and report that 58% of coral reefs lie less than 30 min from a settlement (Maire2016_how). McClanahan and colleagues modelled biomass across the western Indian Ocean from 337 sites. The resulting map ranges from about 15 to 2,900 kg/ha and was driven mainly by human population, distance to markets and fisheries management restrictions (McClanahan2016_modeling).

Oceanographic and habitat covariates add to this. Williams and colleagues relate Pacific reef fish assemblages to human, oceanographic and habitat drivers (Williams2015_human). Yeager and colleagues provide queryable global layers of environmental and anthropogenic variables for marine studies (Yeager2017_marine). Sea-surface temperature and chlorophyll-a are standard layers; the ocean-colour climate time series is one source of the latter (Sathyendranath2019_an). Bathymetry comes from the GEBCO grid (GEBCO2023; DOI UNVERIFIED, see below).

Habitat mapping from imagery is mature. Hedley and colleagues review remote sensing of coral reefs for monitoring and management (Hedley2016_remote). The global multiscale framework of Lyons and colleagues maps reef habitats from individual reefs to ocean basins (Lyons2020_mapping). At the seascape scale, Pittman and Brown describe a multi-scale approach for predicting fish distributions across reef seascapes (Pittman2011_multiscale). Knudby and colleagues predicted fish community variables from high-resolution satellite data in Fiji with object-based analysis and found that random forest models outperformed five other model types (Knudby2011_mapping).

Two limits apply. First, none of the studies above was run on Red Sea data as far as this search found. Second, coastal human-pressure variables describe fishing pressure only indirectly, and in the Red Sea their effect may differ from that in the Indo-Pacific. The latter is an inference, not a finding in the literature reviewed.

## 6. Spatial upscaling and spatial cross-validation

Random k-fold cross-validation on spatially clustered survey sites leaves the test sites close to training sites, so the error estimate is too optimistic when residuals are autocorrelated. Roberts and colleagues show this for data with spatial, temporal, hierarchical or phylogenetic structure and recommend blocked schemes (Roberts2017_crossvalidation). Ploton and colleagues show the same effect in large-scale forest biomass mapping, where ignoring spatial autocorrelation led to overoptimistic assessments of a random forest model (Ploton2020_spatial). The `blockCV` package provides spatial and environmental fold construction for this purpose (Valavi2019_block). Meyer and colleagues combine target-oriented validation with forward feature selection (Meyer2018_improving).

There is a counter-position. Wadoux and colleagues argue in a paper titled "Spatial cross-validation is not the right way to evaluate map accuracy" (Wadoux2021_spatial; only the title and bibliographic record were read). The inference drawn here is that the target of inference must be stated. Site-level transfer to unsurveyed reefs is one target, and accuracy over a full prediction grid is another. Survey sites are not a probability sample of the reef map, so the second target cannot be estimated without further design information.

Prediction outside the training range is a separate problem. Meyer and Pebesma define an area of applicability for spatial prediction models, which marks grid cells whose covariates are too different from the training data for a reliable prediction (Meyer2021_predicting). For prediction intervals, split-conformal methods give distribution-free coverage under exchangeability (Lei2018_distributionfree; Angelopoulos2023_conformal). Spatially clustered sites break exchangeability, so the coverage of conformal and quantile-based intervals must be measured under spatial cross-validation and not assumed. Random forests (Breiman2001_random) and gradient boosting (Chen2016_xgboost) are the tree-based learners used in the protocol.

## 7. Underwater video and BRUVS automation

Baited remote underwater video is widely used for fish assemblages, and Whitmarsh and colleagues review its methods and uses (Whitmarsh2017_what). Manual annotation is the bottleneck. Connolly and colleagues report deep-learning models for automated fish counting in baited video for stock assessment (Connolly2021_improved). Marrable and colleagues describe a generalised deep-learning model for semi-automated length measurement in stereo baited video (Marrable2023_generalised). Jalal and colleagues combine temporal information with deep learning for fish detection and species classification (Jalal2020_fish).

DeepFish contains about 40,000 frames from 20 habitats in tropical Australia, with classification, point-level and segmentation labels (Saleh2020_a). The repository README lists the tasks localisation and counting from points, segmentation, classification and count regression. No bounding-box task is listed, so boxes would have to be derived from segmentation masks. UNVERIFIED until the archive is inspected. The Hugging Face mirror lists the CC BY 4.0 licence and a single archive of 7,621,627,392 bytes (DeepFish_hf), which exceeds the 3 GB download cap of this project. The full archive is therefore deferred. Counts from video are relative abundance, and converting them to biomass needs length estimates and the length-weight step of Section 3. The video component here is a counting and detection baseline and does not feed the biomass model.

## 8. Red Sea context

Berumen and colleagues review coral reef ecology research in the Red Sea (Berumen2013_the). Reef fish surveys in the central Saudi Arabian Red Sea found that biomass increased with distance from shore and was generally low compared with reefs under minimal human influence (Khalil2017_spatial). Kattan and colleagues report evidence of asymmetrical fishing pressure on central Red Sea reef fish communities (Kattan2017_reef). Coker and colleagues built biomass and trait indices from 94 reefs along about 2,000 km of Red Sea latitude (Coker2025_spatial; the 94 reefs and 2,000 km figures come from the abstract on the PubMed record). Fish market assessments indicate high species diversity and potential overexploitation (Shellem2021_red). A multidisciplinary evaluation of the sustainability of Red Sea fisheries used the Rapfish method (Tesfamichael2006_multidisciplinary).

This review did not locate a public, site-level table of Red Sea reef fish biomass. That table is the main data risk for the project and is addressed in the protocol as a stated fallback.

## 9. Gap

Within the scope of this search, the literature contains the following parts separately: regional reef fish biomass maps built from human-pressure and environmental covariates (McClanahan2016_modeling), satellite habitat mapping (Lyons2020_mapping), Red Sea survey studies at tens of reefs (Khalil2017_spatial; Coker2025_spatial), spatial validation methods (Roberts2017_crossvalidation; Meyer2021_predicting) and video-based fish counting (Connolly2021_improved). No study found here combines (i) open, site-level Red Sea reef fish biomass, (ii) covariates that are all open and need no login, (iii) spatial block cross-validation with measured prediction-interval coverage, and (iv) an area-of-applicability mask on the prediction grid. This repository tests that combination. Because the search was a scoping search, the absence of such a study is a statement about this search and not a proven fact.

## 10. Verification status

- Resolved against Crossref on 2026-11-30: every `@article` entry in `references.bib`.
- `Morais_rfishprod`: GitHub API and DESCRIPTION file read on 2026-11-30.
- `DeepFish_hf`: dataset card licence and `content-length` header read on 2026-11-30. The file was not downloaded.
- `GEBCO2023`: the DOI resolves through doi.org to the BODC catalogue and DataCite lists it as the GEBCO_2023 Grid (checked 2026-11-30). The GEBCO_2020 grid used for the covariates has its own DOI (`docs/data_card.md`).
- Claims taken from search snippets or abstracts and not from the full text are marked in the text. The full text of most papers was not read. Statements are limited to titles and abstracts.
- Not verified: RLS data licence, RLS Red Sea coverage, FishBase licence, the existence of any open Red Sea site-level biomass table.

## 11. Search log

| Source | Date | Query (abridged) | Result |
| --- | --- | --- | --- |
| Crossref | 2026-11-30 | author "Morais", terms: reef fish productivity biomass | 8 records, 6 relevant |
| Crossref | 2026-11-30 | author "Morais", terms: sustained productivity, ocean currents, energetics | relevant records identified |
| Crossref | 2026-11-30 | author Kattan, Edgar, Whitmarsh, Tesfamichael; Red Sea and BRUVS terms | 4 records kept |
| Crossref | 2026-11-30 | title query for Coker 2025 | DOI retrieved |
| Web search | 2026-11-30 | Red Sea reef fish biomass Saudi Arabia fishing pressure | 3 Red Sea studies kept |
| Web search | 2026-11-30 | predicting reef fish biomass satellite covariates random forest | 2 records kept |
| Web search | 2026-11-30 | DeepFish dataset licence download | repository and mirror located |
| Web search | 2026-11-30 | Reef Life Survey data access licence | programme site, AODN note |
| doi.org and DataCite | 2026-11-30 | GEBCO 2023 DOI | resolves to BODC; DataCite title and year match |
| Web search | 2026-11-30 | Meyer and Pebesma 2021 | volume 12, pages 1620 to 1633, doi 10.1111/2041-210X.13650 on the publisher page |

Records screened: not counted. Bibliography entries kept: 50 (47 journal articles, 3 miscellaneous entries). Duplicates were removed by DOI.
