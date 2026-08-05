# Thesis Draft — Narrative Spine, Methodology, and Evaluation Design

> **Status legend**
> - `[VERIFY: results/<file>]` — a number/claim that must be traced to an actual result file before submission. Do not submit with a guessed value.
> - `[CITATION NEEDED: ...]` — supply a real reference; I have not invented citations.
> - `[DEFERRED]` — Results, Discussion, Summary, Conclusions to be written later (per your instruction).
>
> Drafted here: Chapter 1 (full), Chapter 2 (Concept + Definition of Terms full; RRL as a structured skeleton), Chapter 3 (full). Chapters 4–5 are stubbed.

---

# Abstract

`[DRAFT — finalize after Results]` Accurate identification of bamboo species is constrained by the scarcity of expert taxonomists and the limited number of reference images available per species, conditions under which conventional deep-learning classifiers — which require large, balanced, per-class training sets and retraining to admit new classes — are ill-suited. This study develops an offline, few-shot bamboo species identification system deployable on a Raspberry Pi 5, in which an authorized expert registers reference images for a species and non-expert users subsequently identify field specimens against that registered gallery, without any model retraining. The system pairs a self-supervised DINO ViT-S/16 feature extractor with a lightweight classifier head, multi-image embedding aggregation, and an open-set reject gate that reports a query as unidentifiable — rather than forcing a false positive — when its closest registered match is too uncertain. The approach is evaluated on a dataset of 13 bamboo species (2,112 images across 37 collection locations) through a staged model-selection benchmark, an open-set rejection evaluation with calibrated false-reject control, a leave-one-location-out (LOLO) cross-site robustness analysis, and an on-device latency benchmark. `[VERIFY: headline accuracy and latency figures]` Results indicate that the system attains [≈95%] identification accuracy under site-local registration while remaining within the real-time latency budget on the target device, and characterize the accuracy obtained when querying a location absent from the registered gallery as a lower bound that incremental registration is designed to close. `[DEFERRED: tighten once 4.1 is final]`

---

# Chapter 1: Introduction

## 1.1 Background

Bamboo is an ecologically and economically significant plant group in the Philippines, used in construction, handicraft, food, and erosion control, and increasingly studied for its role in carbon sequestration and sustainable materials. Correct identification of bamboo to the species level is a prerequisite for propagation, conservation, trade regulation, and research. However, species-level identification is difficult: many species are morphologically similar, diagnostic features may be seasonal or require specialist knowledge, and the number of trained bamboo taxonomists is small relative to the demand for identification in the field. `[CITATION NEEDED: bamboo economic/ecological importance in PH; difficulty of bamboo taxonomy]`

Computer-vision approaches to plant identification have advanced rapidly, but the dominant paradigm — supervised deep neural networks trained on large, class-balanced image datasets — transfers poorly to this setting. First, per-species image counts for bamboo are small and uneven. Second, the set of species of interest is open: a deployed system must be able to recognize a newly registered species without collecting thousands of images and retraining the network. Third, the intended deployment environment is a low-power, offline edge device suitable for use in the field, away from reliable connectivity or cloud compute. These constraints motivate a **few-shot learning (FSL)** formulation, in which a model learns a general visual representation once and thereafter classifies new categories from only a handful of reference (gallery) examples.

This study adopts a few-shot, metric-/embedding-based identification pipeline built on a self-supervised vision transformer (DINO ViT-S/16) and designed for a specific operational model: an **authorized expert registers** reference images for each bamboo species, building a gallery, and **non-expert users subsequently query** the system with field photographs to obtain an identification. Crucially, registration is **incremental and retraining-free** — the expert may begin with images from a single location and add further images, including from additional locations and conditions, over time, without modifying the underlying model. The system is targeted at offline operation on a Raspberry Pi 5.

This operational model shapes how the system must be evaluated. Identification quality depends not only on raw classifier accuracy but on how well the expert's registered references generalize to the images users actually capture — which may originate from locations, viewpoints, and image compositions not represented in the gallery. The evaluation in this study is therefore designed around two regimes: a **site-local regime**, in which the queried location is represented among the registered references, and a **cross-location (unseen-site) regime**, in which the queried location is absent from the gallery. The gap between these regimes quantifies the residual variance the system has not yet absorbed and motivates the incremental-registration capability that is central to the design.

## 1.2 Objectives

**General Objective.** To design, implement, and evaluate an offline, few-shot bamboo species identification system, deployable on a Raspberry Pi 5, that allows an authorized expert to register bamboo species from reference images and non-expert users to identify field specimens against that registered gallery, without retraining the model.

**Specific Objectives.** The study aims to:

1. Develop a few-shot identification pipeline that extracts image embeddings using a self-supervised vision backbone and classifies a query against a small set of registered reference images per species.
2. Select, through a staged benchmark, the backbone–classifier combination and the operating parameters (number of shots per species, number of classes, number of query images) that maximize identification accuracy under the deployment constraints.
3. Enable registration of new species and additional reference images **without retraining** the underlying model.
4. Evaluate the system's identification accuracy, targeting **90–95%** accuracy under site-local registration.
5. **Reject unregistered species** — report a query as "cannot identify" when its closest registered match is too uncertain to trust, rather than forcing a false-positive identification, with a controlled false-reject rate on genuine registered species.
6. Characterize the system's robustness to cross-location variation through a leave-one-location-out (LOLO) evaluation, quantifying the accuracy gap between the site-local and unseen-location regimes.
7. Verify that the system operates **offline** on a Raspberry Pi 5 within a real-time latency budget suitable for field use.

## 1.3 Significance of the Study

- **For field practitioners and non-experts.** The system places a portable, offline identification aid in the hands of users who are not trained taxonomists, lowering the expertise barrier to correct bamboo identification.
- **For experts and institutions.** Because species are registered rather than baked into a trained model, an expert can extend the system to new species or improve coverage of existing ones simply by adding images — without ML expertise, retraining, or cloud infrastructure.
- **For conservation, propagation, and trade.** Reliable species-level identification supports nursery management, biodiversity inventory, and regulation of bamboo trade.
- **For the research community.** The study contributes an empirical characterization of how a self-supervised few-shot pipeline behaves under realistic, uncontrolled image capture and cross-location deployment — including an honest account of where and why accuracy degrades — rather than reporting only a single best-case benchmark number.

## 1.4 Scope and Delimitations

**Scope.**
- The system identifies among **13 bamboo species** represented in the study dataset (2,112 images collected across 37 locations). `[VERIFY: final species and image counts vs dataset/bamboo.yaml]`
- Identification is **image-based**, using ordinary photographs; no specialized imaging equipment is required at registration or inference.
- The target deployment platform is a **Raspberry Pi 5 operating offline**.
- Registration is performed by an **authorized expert**; inference is performed by **non-expert users**.
- The system performs **open-set recognition**: in addition to identifying among registered species, it rejects queries whose closest match is too uncertain, reporting them as unidentifiable rather than producing a false positive.

**Delimitations.**
- The open-set reject mechanism is **calibrated and validated for the study's catalog of up to 13 registered species.** Its score (MSP) is known to drift as the number of registered species grows; beyond roughly 20–25 species the threshold calibration would need to be re-validated (a count-invariant scoring backstop is identified but not implemented here).
- The system **identifies** only among registered species; it does **not** name or describe an unregistered specimen — it only flags that the specimen is not in the gallery (and offers to register it).
- Image **capture is unconstrained**: the system does not require or enforce a controlled morphological-part capture protocol (e.g., mandatory culm, sheath, node, or leaf views). Diagnostic analyses of morphological parts in this study are **exploratory**, owing to coarse, non-protocol part annotations, and are not deployed as a registration protocol.
- The dataset was collected **opportunistically**; it does not guarantee balanced coverage of locations, seasons, conditions, or morphological parts per species. Some species are represented at a single location and therefore cannot participate in cross-location analysis.
- Diagnostic features that the bamboo-taxonomy literature considers highly reliable but that are not consistently present in the dataset (e.g., culm sheaths) are outside the present scope and are noted as future work. `[CITATION NEEDED: reliable diagnostic features in bamboo taxonomy]`
- The study does not address physical hardware enclosure design, power-supply engineering, or long-term field durability beyond what is necessary to demonstrate offline on-device operation.

---

# Chapter 2: Theoretical Framework

## 2.1 Review of Related Literature `[SKELETON — citations to be supplied]`

> I have laid out the sections and the claim each paragraph must support, but I have **not invented references**. Fill each `[CITATION NEEDED]` with a real source.

**2.1.1 Bamboo identification and taxonomy.** Importance of bamboo; difficulty of species-level identification; the diagnostic features used by taxonomists (culm, sheath, node, internode, branching, leaf characters) and their relative reliability and seasonality; the scarcity of expert taxonomists. `[CITATION NEEDED]`

**2.1.2 Automated plant and species identification with deep learning.** Convolutional and transformer-based approaches to plant/leaf/species identification; their reliance on large, balanced, labeled datasets; the retraining cost of adding new classes; representative plant-ID systems and benchmarks. `[CITATION NEEDED]`

**2.1.3 Few-shot learning (FSL).** Problem formulation (support/query, N-way K-shot episodes); families of approaches — metric/embedding-based (e.g., prototype and nearest-neighbor methods such as SimpleShot), optimization-based, and transfer/linear-probing on frozen features; why FSL suits open-set, low-data, no-retraining deployment. `[CITATION NEEDED]`

**2.1.4 Self-supervised visual representations (DINO / vision transformers).** Self-supervised pretraining; the DINO method and ViT architectures; evidence that DINO features are strong, transferable, and robust to viewpoint/composition, and perform well as frozen features under linear probing and nearest-neighbor evaluation. `[CITATION NEEDED]`

**2.1.5 Open-set recognition and out-of-distribution detection.** The closed-set assumption and its failure on inputs from unseen classes; open-set recognition and few-shot open-set recognition (FSOSR); post-hoc OOD scores (maximum softmax probability, energy, Mahalanobis, kNN); threshold calibration and the conformal framing for controlling false-reject rate. `[CITATION NEEDED: Hendrycks & Gimpel MSP; energy-based OOD; open-set recognition; FSOSR; Angelopoulos & Bates conformal]`

**2.1.6 Edge / on-device inference.** Deploying neural networks on resource-constrained devices (Raspberry Pi class); offline inference; latency and thermal/power constraints; model-size vs. accuracy trade-offs. `[CITATION NEEDED]`

**2.1.7 Robustness and dataset shift in deployed vision systems.** Cross-domain / cross-location generalization; the role of reference-set coverage; multi-image aggregation and test-time pooling for variance reduction. `[CITATION NEEDED]`

**2.1.8 Synthesis / research gap.** Existing plant-ID systems are predominantly closed-set, large-data, retraining-bound, and cloud-oriented; few works address an expert-registers / non-expert-queries, incremental, retraining-free, fully-offline edge deployment for a morphologically difficult group such as bamboo — the gap this study addresses. `[CITATION NEEDED]`

## 2.2 Concept of the Study

The study conceptualizes bamboo identification as a **few-shot retrieval-and-classification** problem decoupled into two reusable parts: a **fixed, general-purpose feature extractor** learned once, and a **lightweight, replaceable classifier** defined entirely by the currently registered reference images.

```
                         ┌──────────────────────────────────────────────┐
                         │              ONE-TIME (offline)               │
                         │  Self-supervised DINO ViT-S/16 backbone        │
                         │  → general bamboo-image embedding space        │
                         └──────────────────────────────────────────────┘
                                            │  (frozen)
        ┌───────────────────────────────────┼───────────────────────────────────┐
        ▼                                                                          ▼
┌───────────────────────────┐                                      ┌───────────────────────────┐
│  REGISTRATION (expert)     │                                      │  INFERENCE (non-expert)    │
│  capture reference images  │                                      │  capture query image(s)    │
│  → embed → store per       │                                      │  → embed → aggregate →     │
│    species (gallery)       │                                      │    classify vs. gallery →  │
│  incremental, no retraining│                                      │    open-set reject gate    │
└───────────────────────────┘                                      │  → species + confidence,   │
                                                                    │    or "cannot identify"    │
                                                                    └───────────────────────────┘
```

The central ideas are:

1. **Representation–decision separation.** A self-supervised backbone maps any bamboo image into an embedding space in which same-species images cluster. Because the backbone is frozen, the *decision boundary* is determined only by the registered references (via a prototype/nearest-neighbor rule or a lightweight linear-probe head fit on the embeddings). Adding a species or more references therefore requires **no backbone retraining** — it changes only the small set of stored embeddings or the lightweight head.

2. **Expert-registers / non-expert-queries operational model.** The quality of identification is governed by how representative the expert's registered gallery is of the images users capture. This is an explicit, evaluable property — not an assumption.

3. **Variance absorption rather than variance control.** Because capture is unconstrained, intra-class and composition variance are absorbed by (a) a viewpoint-robust self-supervised representation, (b) **multi-image embedding aggregation** at both registration and inference, and (c) **incremental registration** that grows the gallery toward the deployed query distribution — rather than by imposing a capture protocol.

4. **Open-set recognition (knowing what it doesn't know).** Because users will inevitably photograph species not in the gallery, the classifier's output is passed through a **reject gate**: if the most confident match is still too uncertain, the system answers "cannot identify" instead of forcing the query into the nearest registered species. The gate's threshold is calibrated to a controlled false-reject rate on the registered species themselves — so the rate at which genuine plants are wrongly rejected is *chosen*, while the rate at which unregistered species are correctly rejected is *measured*. This makes "is this species even registered?" a first-class answer, not an unhandled failure mode.

5. **Two evaluation regimes.** *Site-local* (queried location represented in the gallery) gives the system's ceiling; *cross-location / unseen-site* (queried location absent from the gallery) gives a lower bound. The difference is the residual variance the incremental-registration design is intended to close.

## 2.3 Definition of Terms

- **Few-shot learning (FSL).** A learning setting in which a model classifies new categories from only a few labeled reference examples per category, without per-category large-scale training.
- **Backbone / feature extractor.** The neural network (here, DINO ViT-S/16) that converts an image into a fixed-length embedding vector. Frozen after pretraining.
- **DINO.** A self-supervised training method that learns visual representations without labels; used here to pretrain the vision-transformer backbone.
- **ViT-S/16.** A "small" Vision Transformer operating on 16×16 image patches; the specific backbone architecture used.
- **Embedding.** The fixed-length numerical vector representing an image in the backbone's feature space; similarity in this space approximates visual/semantic similarity.
- **Gallery / reference set / support set.** The set of registered images (and their embeddings) per species against which queries are matched.
- **Query.** The image(s) a user submits for identification.
- **Linear Probe (LP).** A lightweight linear classifier trained on top of frozen embeddings; one of the evaluated classifier heads.
- **SimpleShot / prototype classifier.** A metric-based classifier that represents each species by the mean (prototype) of its reference embeddings and assigns a query to the nearest prototype.
- **Multi-image aggregation.** Combining several images of the same specimen by averaging their embeddings into a single representation, reducing per-image noise. Applied at registration and at inference.
- **K-shot.** The number of reference images per species used to define the classifier.
- **N-way.** The number of candidate species among which a query is classified.
- **Registration.** The expert action of adding reference images for a species to the gallery; incremental and retraining-free.
- **Inference / identification.** Classifying a user's query image(s) against the registered gallery.
- **LOLO (Leave-One-Location-Out).** A cross-location evaluation in which all images from one collection location of a species are withheld to serve as the **query**, while the gallery is built from that species' **other** locations; isolates cross-site generalization.
- **Site-local regime.** Evaluation/deployment in which the queried location is represented in the gallery (system ceiling).
- **Unseen-location regime.** Evaluation/deployment in which the queried location is absent from the gallery (system lower bound; the regime LOLO measures).
- **Morphological part.** A coarse label for the dominant content of an image (leaf, internode cluster, node, whole plant); used only for diagnostic analysis in this study.
- **Intra-class variance.** Variation among images of the same species (due to location, viewpoint, composition, lighting, specimen, etc.).
- **Open-set recognition / FSOSR (Few-Shot Open-Set Recognition).** The task of, in addition to classifying among registered species, detecting and rejecting queries that belong to no registered species.
- **Reject gate.** The decision rule that, after the classifier ranks the registered species, either accepts the top match or returns "cannot identify."
- **MSP (Maximum Softmax Probability) / OOD score.** The uncertainty score used by the reject gate: `MSP-score = 1 − max(softmax probability)`; a higher value means the query is more likely out-of-distribution (not a registered species).
- **τ (tau) / reject threshold.** The cutoff applied to the OOD score; a query is rejected when its score ≥ τ. Calibrated from the registered species' own images and recomputed whenever the registered set changes.
- **False-reject rate / budget.** The fraction of genuine, registered-species queries that the gate wrongly rejects. τ is set so this rate matches a chosen budget (default 5%); the complementary **rejection recall** (fraction of unregistered species correctly rejected) is then measured. This is the conformal calibration framing. `[CITATION NEEDED: Angelopoulos & Bates, 2021, conformal prediction]`
- **Edge / offline deployment.** Running the full pipeline on a local low-power device (Raspberry Pi 5) without network connectivity or cloud compute.

---

# Chapter 3: Operational Framework

## 3.1 Resources

### 3.1.1 Software

- **Programming language:** Python 3.x.
- **Deep-learning framework:** PyTorch (model definition, embedding extraction, classifier heads). `[VERIFY: exact version]`
- **Backbone:** DINO-pretrained ViT-S/16 (self-supervised vision transformer). `[VERIFY: source/weights and version]`
- **Configuration management:** Hydra + OmegaConf (all experiments are config-driven for reproducibility).
- **Annotation tooling:** Label Studio, served over HTTP, used to tag images (including morphological-part and data-quality flags) for diagnostic analyses. `[cross-ref: annotation schema]`
- **Numerical / data / plotting:** NumPy, and Plotly/Matplotlib for figures. `[VERIFY: exact libraries used in scripts]`
- **Deployment application:** the on-device identification application ("BamboID") providing registration and inference workflows on the Raspberry Pi, including an embedding cache and lightweight classifier-head cache so that repeated identification within a session scales linearly rather than quadratically. `[VERIFY: app component names]`
- **Operating systems:** development on Windows; deployment on Raspberry Pi OS (Linux, ARM). `[VERIFY: Pi OS version]`

### 3.1.2 Hardware

- **Development / training machine:** workstation/server used for backbone embedding extraction, benchmark experiments, and evaluation. `[VERIFY: CPU/GPU/RAM spec of the server]`
- **Target deployment device:** Raspberry Pi 5 (ARM, operating **offline**), running the identification application within a real-time latency budget. `[VERIFY: Pi 5 RAM variant]`
- **Peripherals (deployment):** touchscreen display and camera/image input for field registration and identification. `[VERIFY: exact peripherals]`
- **Image cache storage:** local disk on the deployment device and development machine for precomputed embedding/tensor caches. `[VERIFY: storage medium]`

> **On-device operating note.** During sustained inference the deployment device's CPU clock is capped (to mitigate power brown-out under load on the target power supply); this is part of the deployment configuration and is relevant to the reported on-device latency. `[VERIFY: exact cap and rationale wording vs. start script]`

## 3.2 Methods

The system is built as a **frozen self-supervised backbone + lightweight registered classifier** pipeline (Section 2.2). The methodology proceeds in three movements: (i) constructing the dataset and the embedding pipeline; (ii) a **staged model-selection benchmark** that fixes the backbone, classifier, and operating parameters; and (iii) a set of **evaluations** that test each objective, culminating in on-device verification.

### Dataset and preprocessing

The dataset comprises **13 bamboo species**, **2,112 images** collected across **37 locations**, with per-species counts ranging from ~41 to ~325 images and per-species location counts ranging from 1 to 7. `[VERIFY: all counts vs dataset/bamboo.yaml]` Images are resized (short side) and center-cropped to 224×224 prior to embedding. Two caches support efficiency and reproducibility: an in-memory image cache for augmentation-friendly pipelines, and a **precomputed on-disk embedding/tensor cache** for augmentation-free evaluation, guarded by a transform-version invariant so that stale caches fail loudly. `[cross-ref: image cache architecture]` For diagnostic analyses, images carry a coarse **morphological-part** tag (leaf / internode cluster / node / whole) and a **data-quality flag** (used to exclude suspected mislabels); these tags are **not** inputs to the production identification pipeline.

### 3.2.1 Experimental Design

#### 3.2.1.1 Software

The identification pipeline and all experiments are implemented as configuration-driven Python programs. The pipeline:

1. **Embedding extraction.** Each image is passed once through the frozen DINO ViT-S/16 backbone to produce an embedding; embeddings are cached.
2. **Registration (gallery construction).** For each species, K reference embeddings define that species' representation — either as a **prototype** (mean embedding, SimpleShot-style) or via a **linear-probe (LP)** head fit on the gallery embeddings. Registration is incremental: adding images or species updates only the gallery/head, never the backbone.
3. **Multi-image aggregation.** When multiple images of a specimen are available, their embeddings are **averaged** into a single representation, at both registration and inference (mirroring the deployed `predict_aggregated` behavior).
4. **Inference.** A query (single or aggregated) is classified against the registered species (LP head), producing per-species softmax confidences.
5. **Open-set reject gate.** Before returning a result, the top match's uncertainty score (MSP = 1 − max softmax) is compared against a calibrated threshold τ. If the score is below τ, the system returns the top species and its confidence; otherwise it returns "cannot identify." τ is calibrated by **cross-fit (leave-fold-out) estimation on the registered species' own support embeddings** to a target false-reject budget (default 5%), and is **recomputed whenever the registered set changes** (a species is added or removed). Cross-fit calibration ensures τ is never estimated from images the scoring head trained on, which would otherwise collapse the threshold toward over-rejecting genuine plants.

**Staged model-selection benchmark.** To fix the system configuration before robustness testing, a staged benchmark was conducted:

- **Step A — Backbone × classifier selection.** Candidate backbones (including DINO ViT-S/16 and an EfficientNet-B0 baseline) were paired with classifier heads (linear probe, prototype/SimpleShot) and ranked by accuracy.
- **Step B–D — Operating-parameter sweeps.** Using the leading configuration, sweeps over **K-shot**, **N-way**, and **number of query images** identified the operating point (e.g., a K-shot "sweet spot" and the benefit of query aggregation). `[VERIFY: exact sweep ranges and winning values]`
- **Step E — On-device latency tiebreak.** Surviving candidates were benchmarked on the Raspberry Pi 5 to confirm the real-time budget and break accuracy ties on latency. `[VERIFY: per-model latencies]`

The benchmark fixed the canonical configuration used in all subsequent evaluations: **DINO ViT-S/16 backbone + linear-probe classifier, with multi-image query aggregation.** `[VERIFY: restate exact canonical config — k, n-way, q]`

#### 3.2.1.2 Hardware

Embedding extraction and the benchmark/robustness experiments were executed on the development server; final latency verification and the offline deployment were performed on the **Raspberry Pi 5**. The on-device benchmark measured end-to-end identification latency (embedding + aggregation + classification) under the deployment CPU-clock configuration, against a real-time budget for field use (target well under 2 seconds per identification). `[VERIFY: budget definition and measured values]`

### Evaluations conducted (mapping experiments to objectives)

This study conducts the set of evaluations **required to substantiate the stated objectives** — not every analysis explored during development. Each evaluation below maps to one or more objectives.

1. **Staged model-selection benchmark (→ Obj. 1, 2, 4).**
   *Design:* the staged benchmark described above — backbone × classifier selection (Step A), then K-shot / N-way / query-count sweeps (Steps B–D) — reporting identification accuracy under the **site-local** regime. The query-count sweep also isolates the contribution of **multi-image aggregation** (its curve shape differs from the K-shot curve, showing the gain is from aggregation, not merely more data). *Proves:* the pipeline works (Obj. 1), the configuration is justified (Obj. 2), and the system meets the **90–95%** accuracy target under intended registered-coverage use (Obj. 4). `[VERIFY: baseline ≈95%; aggregated ≈98.4%; sweep ranges/winners]`

2. **Retraining-free incremental registration (→ Obj. 3).**
   *Design:* demonstrate that registering a new species, or adding reference images to an existing one, updates only the stored embeddings and the lightweight head — never the frozen backbone — and changes predictions accordingly; this same mechanism builds the gallery in every other evaluation. *Proves:* the no-retraining registration requirement.

3. **Open-set rejection evaluation (→ Obj. 5).**
   *Design:* using a leave-out-species protocol, registered ("known") species are split so that held-out species contribute to neither head-fitting nor threshold calibration. τ is calibrated **only from known-species scores** to a chosen false-reject budget; the realized false-reject rate and the **rejection recall** (fraction of held-out, unregistered species correctly rejected) are then measured on aggregated multi-shot queries — the deployment path. The study also tests (a) whether a single τ can be fixed at build time or must be **recalibrated as species are registered** (static vs. dynamic), and (b) how τ **drifts as the registered-species count grows**, motivating recalibration on every registration. *Proves:* the system rejects unregistered species at a controlled false-reject rate rather than emitting false positives. `[VERIFY: AUROC of the score (~0.97), realized FRR vs budget, rejection recall, τ-vs-count trend]`

4. **Leave-One-Location-Out (LOLO) cross-location evaluation (→ Obj. 6).**
   *Design:* for each species with ≥2 locations, withhold one location's images as the **query** and build the gallery from that species' **other** locations; average over folds and gallery seeds. This isolates the **unseen-location** regime (the queried site is absent from the gallery). *Proves:* the system's cross-site **lower bound**, and — contrasted with the site-local benchmark — quantifies the accuracy gap that incremental registration is designed to close. `[VERIFY: canonical LOLO ≈75.65% at k50/q10]`

5. **On-device latency benchmark (→ Obj. 7).**
   *Design:* measure end-to-end identification latency on the Raspberry Pi 5, offline, under the deployment CPU-clock configuration (DINO forward + LP fit/cache + reject gate). *Proves:* real-time, offline operability on the target device. `[VERIFY: measured latency ≈200 ms vs <2 s budget]`

6. **Inference scalability validation — 100-species / 300-image-per-species target (→ Obj. 3, 7).**
   *Design:* a synthetic benchmark that isolates and measures the two pipeline components whose cost grows with the registered catalog: (a) the **LP classifier forward pass**, whose cost is *O*(*d* · *C*) (one matrix–vector multiply with weight matrix of shape *d* × *C*, where *d* = 384 is the DINO embedding dimension and *C* is the number of registered species), and (b) the **gallery nearest-neighbor scan**, whose cost is *O*(*N* · *d*) (a dot product of the query vector against all *N* stored embeddings, where *N* = *C* × *k* for *k* images per species). Because the frozen DINO backbone is the only computationally expensive step at inference and its cost is **strictly constant regardless of catalog size**, only the post-backbone operations need be measured for the scalability claim.

   The benchmark uses randomly sampled unit-sphere vectors of dimension *d* = 384 in place of real DINO embeddings; this is valid because both operations are data-agnostic matrix computations. The LP sweep covers *C* ∈ {13, 25, 50, 100, 200, 500, 1000} species; the gallery sweep covers *N* ∈ {130, 300, 1 000, 3 000, 10 000, 30 000, 100 000, 300 000} embeddings. Each condition is measured over 300 iterations after 20 warm-up iterations (CPU, `torch.no_grad()`), and median and 95th-percentile latencies are reported. The **target operating point** is *C* = 100 species, *N* = 30 000 embeddings (100 species × 300 images/species), corresponding to the fully-populated deployment catalog.

   A critical architectural detail is that the deployed rejection gate uses the **MSP score** (1 − max softmax), which is derived directly from the LP output with zero additional computation; there is no separate per-query scan over all *N* individual gallery embeddings. The *O*(*N* · *d*) gallery scan is therefore a **worst-case upper bound** (applicable only if a full nearest-neighbor retrieval is performed) rather than the deployed code path. Both paths are benchmarked to bracket the performance envelope.

   *Proves:* that registering a 100-species catalog with 300 images per species does not materially increase per-query inference latency relative to the 13-species baseline, confirming that the retraining-free incremental registration design (Obj. 3) remains within the real-time latency budget (Obj. 7) at the stated scale.

### 3.2.2 Procedures for the Different Phases (Gantt Chart)

`[FILL IN DATES — insert your institutional Gantt chart. Phase structure below reflects the staged plan; map to your timeline.]`

| Phase | Activities | Output |
|---|---|---|
| 1. Dataset construction | Image collection across locations; cleaning; annotation in Label Studio (part + quality flags); cache building | Curated 13-species dataset + embedding caches |
| 2. Pipeline implementation | Frozen-backbone embedding pipeline; prototype + linear-probe heads; multi-image aggregation; config system | Working FSL identification pipeline |
| 3. Model-selection benchmark | Step A (backbone×classifier), Steps B–D (k/n-way/query sweeps), Step E (on-device tiebreak); reject-gate score selection | Locked canonical configuration |
| 4. Open-set & robustness evaluation | Open-set rejection (τ calibration, static-vs-dynamic, count drift); LOLO cross-location | Reject-gate validation + cross-location characterization |
| 5. On-device deployment | Port to Raspberry Pi 5; registration / inference / reject-gate app; latency benchmark; offline operation | Deployed offline system + latency results |
| 6. Analysis & writing | Results, discussion, defense | Thesis manuscript |

---

# Chapter 4: Results and Discussion `[DEFERRED — sections below are partly filled; complete remaining [DEFERRED] stubs]`

## 4.1 Results (per experiment) `[DEFERRED — fill remaining experiments from result JSONs; Experiment G below is complete]`

## 4.2 Discussion `[DEFERRED — site-local vs unseen-location framing; variance-absorption account; open-set false-reject/recall trade-off & τ-drift; reject-gate scale limit beyond ~13 species]`

---

## 4.G Inference Scalability Validation

### 4.G.1 LP Classifier Latency vs. Registered Species Count

Table 4.G.1 reports the median and 95th-percentile forward-pass latency of the LP classifier as the number of registered species *C* increases from the current 13-species baseline to 1 000 species. All measurements are CPU-only (`torch.no_grad()`), 300 iterations after 20 warm-up, using random unit-sphere vectors of dimension *d* = 384.

**Table 4.G.1. LP classifier forward-pass latency vs. registered species count** *(d = 384, CPU, n = 300)*

| Registered species (*C*) | Median (ms) | p95 (ms) | Ratio vs. 13 sp. (median) |
|---|---|---|---|
| **13** (current baseline) | 0.009 | 0.013 | 1.0× |
| 25 | 0.009 | 0.009 | 1.0× |
| 50 | 0.009 | 0.014 | 1.1× |
| **100** *(target)* | **0.022** | **0.059** | **2.5×** |
| 200 | 0.030 | 0.071 | 3.5× |
| 500 | 0.032 | 0.043 | 3.7× |
| 1 000 | 0.033 | 0.038 | 3.9× |

The LP forward pass grows sub-linearly beyond *C* = 100 due to CPU vectorization efficiency; even at 1 000 species the median cost is 0.033 ms — three orders of magnitude below the 158 ms backbone forward pass measured on the Raspberry Pi 5. At the **100-species target**, the LP step costs 0.022 ms median, representing a **0.014%** share of the per-query wall time.

### 4.G.2 Gallery Nearest-Neighbor Scan Latency vs. Total Embeddings

Table 4.G.2 reports the worst-case nearest-neighbor lookup latency — a full cosine-similarity scan of the query embedding against all *N* stored gallery embeddings — as *N* increases from the current 130-embedding baseline (13 species × 10 images) to 300 000 embeddings. This represents the worst case: in the deployed pipeline the rejection gate uses the MSP score (maximum softmax of the LP output) and requires no additional scan; the NN lookup would only be invoked as an optional retrieval fallback.

**Table 4.G.2. Gallery NN scan latency vs. total registered embeddings** *(d = 384, CPU, n = 300)*

| Total embeddings (*N*) | Equiv. catalog | Median (ms) | p95 (ms) | Ratio vs. 130 (median) |
|---|---|---|---|---|
| **130** (current, 13 sp. × 10) | 13 sp. | 0.028 | 0.036 | 1.0× |
| 300 | 13 sp. × 23 | 0.031 | 0.076 | 1.1× |
| 1 000 | 13 sp. × 77 | 0.034 | 0.042 | 1.2× |
| 3 000 | 50 sp. × 60 | 0.060 | 0.126 | 2.1× |
| 10 000 | 100 sp. × 100 | 0.547 | 1.145 | 19× |
| **30 000** *(100 sp. × 300)* | **target** | **2.424** | **3.095** | **86×** |
| 100 000 | 333 sp. × 300 | 8.411 | 10.236 | 299× |
| 300 000 | 1 000 sp. × 300 | 25.002 | 29.899 | 888× |

At the **100-species × 300-image target** (*N* = 30 000), the full NN scan costs 2.4 ms median (p95: 3.1 ms). Although this is an 86× increase over the 130-embedding baseline in absolute scan terms, it remains **1.5% of the 158 ms backbone constant** when added to the full query pipeline. The total per-query inference time at the target catalog size — backbone (158 ms) + LP forward (0.022 ms) + worst-case NN scan (2.4 ms) — is approximately **160 ms**, still 12× below the 2-second real-time budget.

### 4.G.3 Deployed Path: LP + MSP Gate

In the deployed pipeline the rejection gate derives the MSP score directly from the LP softmax output and introduces **no additional computation beyond the LP forward pass itself**. Table 4.G.3 summarizes the end-to-end inference overhead above the constant backbone for the deployed code path.

**Table 4.G.3. Deployed inference overhead at the 100-species / 300-image target**

| Component | Cost | Notes |
|---|---|---|
| DINO ViT-S/16 backbone | **158 ms** | Constant; measured on RPi 5 at 1.8 GHz cap |
| LP classifier forward | **0.022 ms** | O(d·C); C=100, d=384 |
| MSP rejection gate | **0 ms** | max(softmax) derived from LP output |
| **Total per-query** | **≈158 ms** | 12× under 2 s budget |

The backbone forward pass dominates total query latency at all catalog sizes tested. Classifier and rejection-gate overhead account for less than 0.02% of total inference time at the 100-species / 300-image target, confirming that the retraining-free registration model scales to the stated catalog size within the real-time latency budget on the Raspberry Pi 5.

### 4.G.4 Scalability Figure

![Inference Scalability](results/inference_scalability/scalability.png)

*Figure 4.G.1.* Inference scalability of the DINO ViT-S/16 LP pipeline. **Left:** LP classifier forward-pass latency vs. registered species count (*C*); the dashed vertical line marks the 100-species target. **Right:** Gallery NN-scan latency vs. total registered embeddings (*N*); the dashed vertical line marks the 30 000-embedding target (100 sp. × 300 images). Both axes are log-scaled. The shaded backbone constant (158 ms, RPi 5) is not shown but exceeds the entire visible axis range on both panels, illustrating that classifier/scan overhead is negligible at all tested scales.

---

# Chapter 5: Summary, Conclusions, and Recommendations `[DEFERRED]`

## 5.1 Summary `[DEFERRED]`

## 5.2 Conclusions `[DEFERRED]`

## 5.3 Recommendations `[DEFERRED — incremental-coverage / multi-location registration guidance; count-invariant reject score (e.g. kNN backstop) for catalogs beyond ~20–25 species; controlled-capture protocol incorporating literature features (e.g. culm sheaths); condition/season robustness]`
