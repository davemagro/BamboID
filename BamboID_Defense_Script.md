# BamboID Thesis Defense — Presenter Script

**Title:** Development of Bamboo Species Recognition System Using Machine Learning  
**Authors:** Magro · Barte · Aguillon · Openio · Tubale  
**University of Antique, College of Engineering and Architecture, 2026**

> **How to use this script:**  
> Each section is labeled with its slide number. The script is written to be spoken naturally — do not read it word for word. Use it as a guide and speak in your own voice. Estimated total delivery time: **18–22 minutes**.  
> Cues in *[italics]* are stage directions, not spoken.

---

## SLIDE 01 — Title

*[Wait for the panel to settle. Stand confidently. Begin only when the room is quiet.]*

Good morning, distinguished panel members, advisers, guests, and colleagues.

We are the research team from the Bachelor of Science in Electronics Engineering program here at the University of Antique. I am Jhetro Dave Magro, and together with my co-researchers Kent James Barte, Jennyvie Aguillon, Jellah Marie Openio, and Lovely Rose Tubale — we present our capstone project:

**"Development of Bamboo Species Recognition System Using Machine Learning."**

We will walk you through the context that motivated this work, the system we built, the experiments we ran to evaluate it, and the conclusions and recommendations that came out of that evaluation.

---

## SLIDE 02 — Section Divider: Introduction

*[Advance slide briefly. Use this as a breath before the next section.]*

We begin with the introduction — the context behind this study and the problem we set out to address.

---

## SLIDE 03 — Introduction

Bamboo is more than a plant. In the Philippines, it is a livelihood, a building material, a craft tradition, and increasingly, a strategic resource for sustainable development.

Here in the Province of Antique specifically, bamboo is abundant, and the local industry around it is growing. The University of Antique has committed to becoming what is called a "Bamboo University" — an institution where bamboo is at the center of instruction, research, extension, and innovation.

But there is a persistent gap. Although bamboo is present everywhere in the province, many people — including farmers, students, and community members — cannot reliably tell one species from another. And that matters, because different bamboo species have very different material properties, growth behaviors, and appropriate uses. Misidentifying a species can lead to using the wrong material for construction, selecting the wrong variety for cultivation, or simply losing the opportunity to make informed decisions about a resource that is right in front of you.

The existing tools for bamboo identification are not designed for this context. General plant identification apps like iNaturalist or PlantNet cover thousands of species but lack the specificity needed for Philippine bamboo. More importantly, they require an internet connection — which is not always available in the forests and farms of Antique where this identification is most needed.

This study addresses both of those gaps.

---

## SLIDE 04 — Problem Statement

We can summarize the challenge in three compounding problems.

**First: visual similarity.** The thirteen bamboo species found in Antique look remarkably alike, especially when photographed in the field. Culm structure, internode texture, and leaf shape often differ only in subtle ways that even trained eyes can miss. For a non-expert user, this is essentially an impossible task without assistance.

**Second: no offline tool.** There is no existing application that works offline, covers Philippine bamboo specifically, and is calibrated for the visual characteristics of the species found in this region. Field workers have no tool they can rely on.

**Third: expert scarcity.** Accurate bamboo identification traditionally requires a botanist or trained taxonomist. There are very few of these in Antique. Every time a farmer or researcher needs a species confirmed, they either wait for an expert visit — which may take days or weeks — or they proceed with uncertainty.

The result of all three: misidentification, inefficient resource use, and a bottleneck that slows the development of the province's bamboo industry.

---

## SLIDE 05 — Research Objectives

Given that context, our study set out to achieve five specific objectives.

**First**, to develop a handheld device — with a camera, touchscreen, and rechargeable battery — that can operate entirely offline in the field.

**Second**, to develop a machine learning model trained on a curated dataset of mature bamboo species collected right here in Antique — not a generic model fine-tuned somewhere else, but one built from data collected in the province.

**Third**, to implement a few-shot learning mechanism that allows the system to register new species in the field without any retraining. An expert takes a few photos, and the system learns to recognize that species immediately.

**Fourth**, to embed a knowledgebase into the device — so that when a species is identified, the user also gets information about its morphology, distinguishing features, and practical uses, right on screen.

**And fifth**, to evaluate the prototype under actual field conditions here on campus, not just in a controlled laboratory setting.

---

## SLIDE 06 — Section Divider: Solution

*[Advance slide.]*

With those objectives in mind, let us walk through the system we designed and built.

---

## SLIDE 07 — BamboID System Overview

The system is called **BamboID**, and it integrates four components into a single, self-contained device.

*[Point to the four pillars on the left, then the device photo placeholder on the right.]*

The **hardware** is built around a Raspberry Pi Compute Module 5 — a credit-card-sized computer — paired with a 12-megapixel camera module, a 5-inch touchscreen, a rechargeable battery, and an acrylic enclosure. The entire assembly fits in one hand and runs with no internet connection.

The **AI pipeline** uses a frozen DINOv3 vision transformer backbone to convert every bamboo photo into a compact numerical representation, and a linear probe classifier to assign a species identity. A rejection gate prevents the system from forcing a wrong answer when it encounters a species it hasn't seen before.

The **few-shot registration mechanism** allows an expert to add a new species in the field by simply taking a set of reference photos. The system embeds those photos and refits its classifier — in seconds, with no retraining, no server, no connection required.

And the **embedded knowledgebase** stores morphological descriptions, distinguishing features, and practical uses for every registered species, retrieved and displayed alongside every identification result.

---

## SLIDE 08 — AI Architecture

*[Refer to the flow diagrams on screen, and the pipeline figure placeholder.]*

Let me walk through how the AI components interact.

There are two phases of system operation.

During **registration**, an expert submits a set of support images. Each image passes through the DINOv3 ViT-S+/16 backbone, which produces a 384-dimensional embedding — a compact numerical fingerprint of what that image looks like. Those embeddings are stored in the on-device SQLite database. Once stored, the linear probe classifier is refitted on the full gallery in a matter of seconds.

During **query time**, a user submits multiple photos of a specimen — typically five. Each photo passes through the same frozen backbone, producing embeddings. Those embeddings are then averaged into a single vector — this is what we call query aggregation — and the classifier makes a species prediction on that averaged vector. Finally, the MSP rejection gate checks whether the system's confidence meets the threshold. If it does, the result is shown. If it does not, the system returns "cannot identify" rather than guessing.

The key design insight here is that the backbone is never retrained or modified. Embeddings are computed once at registration and stored. This means that every query — regardless of how many species are in the gallery — costs the same amount of time. Adding more species does not slow down the system at query time.

---

## SLIDE 09 — Dataset

*[Refer to the stat cards and figure placeholders.]*

The dataset we built for this study consists of 2,111 images of mature, live bamboo specimens, covering 13 species collected across 36 locations in the Province of Antique.

These are not downloaded images — every photo was taken in the field by our team and collaborators, under natural outdoor lighting, using five different consumer-grade devices: the Raspberry Pi Camera Module 3, an iPhone 12, two Redmi phones, and a Samsung Galaxy. This device diversity is intentional: it means the dataset already contains realistic photometric variation from day one.

Each image is annotated with four attributes: species, collection site, capture device, and morphological part type. The four part types are internode, node, leaf, and whole culm segment.

*[Point to the figure placeholders.]*

The distribution charts here show the image count per species and the breakdown by part type. As you can see, internodes and nodes are the most represented part types — and as we will show in our results, those are also the most species-discriminative features.

---

## SLIDE 10 — Section Divider: Results

*[Advance slide.]*

We conducted eight experiments to evaluate the system. Let me give you a high-level overview first, then walk through each one.

---

## SLIDE 11 — Results at a Glance

*[Briefly scan the table for the panel.]*

This table summarizes the primary result from each of the eight experiments.

The top-line numbers are: 95.58% accuracy when the queried location is represented in the gallery; 72.59% when it is not — what we call the LOLO lower bound; 87.72% out-of-distribution rejection recall; and 78.57% accuracy in actual field deployment across 14 sessions on campus.

We will now walk through each experiment in order.

---

## SLIDE 12 — Experiment A: Model Selection

Our first experiment evaluated twelve combinations of backbone architectures and classifier variants, measured both on accuracy and on inference latency on the Raspberry Pi 5.

*[Point to the table, then the scatter plot placeholder.]*

The winner across all twelve combinations is **DINOv3 ViT-S+/16 paired with a linear probe**, at **95.58% accuracy** and 200 milliseconds per image on the device.

The scatter plot figure here shows the accuracy-versus-latency tradeoff clearly. DINOv3 sits in the dominant region — it is more accurate than every other backbone while remaining well within the 2-second real-time budget.

Why does DINOv3 win? Because it was trained through self-supervised learning on a very large and diverse image corpus — without class labels. This produces feature representations that are richer and more transferable to a narrow domain like bamboo identification than representations learned from supervised ImageNet classification. And the linear probe, which learns a discriminative boundary in that feature space, consistently outperforms the SimpleShot centroid-based approach across every backbone we tested.

---

## SLIDE 13 — Experiment B: Baseline Performance

With the canonical pipeline selected, we ran three parameter sweeps to determine the optimal operating point.

**Gallery size**, or k-shot: accuracy starts at 48% with just one image per species and climbs to 95.58% at k=10, with diminishing returns beyond that. Ten images per species is the sweet spot.

**Class count**, or n-way: accuracy only drops 3.25 percentage points going from 3-way to the full 13-way evaluation. The system handles all 13 species with minimal performance loss.

**Query aggregation** is perhaps the most striking result. Without aggregation, adding more query images provides almost zero benefit — accuracy stays flat around 72 to 73 percent regardless of query count. With aggregation — averaging the embeddings of multiple query images into one vector before classifying — accuracy jumps to 95.58% at just 5 query images. That is a gain of nearly 23 percentage points from pooling information coherently.

The takeaway for users is practical: submitting five photos of a specimen from slightly different angles gives substantially better results than submitting one perfect photo.

Our canonical operating point for all subsequent experiments is **13-way, k=10, q=5 aggregated**.

---

## SLIDE 14 — Experiment C: Leave-One-Location-Out (LOLO)

This is the most important evaluation experiment, because it simulates the hardest real-world scenario: a user identifying bamboo at a location the system has never seen before.

In each fold, all images from one collection site are withheld as queries, and images from every other site form the gallery. We ran this across all 36 collection sites.

*[Point to the stat cards, then the per-species bar chart placeholder.]*

The mean accuracy across all 36 folds is **72.59%** — which is our lower bound for deployment performance. The per-species bar chart here shows how that breaks down.

But the number itself is less important than what it explains. The standard deviation across folds is 29.6 percentage points — very high. That variance is not random: it traces back to three specific, identifiable failure modes.

**For Tinik**, the issue is intra-class polymorphism. Thorn-bearing specimens exist only at one site. When that site is held out, the gallery is entirely thornless, and the held-out queries have no matching prototype. The fix is not a model change — it is registering images of both morphological variants.

**For Bangto**, the issue is geographic data concentration. Seventy percent of Bangto images were collected at a single location. The other three folds score between 11 and 38 percent. The fix is collecting images from more sites.

**For Green-Tiring**, one site has bamboo where the internodes are partially covered by leaves — a visual condition absent from all other sites. When that site is held out, its queries look nothing like the gallery. The fix is registering images under that specific condition.

All three failures are identifiable, species-specific, and directly addressable through targeted registration. This is the key message: **LOLO is a lower bound, not a ceiling.**

---

## SLIDE 15 — Experiment D: Gallery Gap Healing

This experiment directly tests the question: if we address the gallery gaps identified in Experiment C, how much does accuracy improve?

We tested three types of gaps independently.

**Quantity gap**: sweeping gallery size from k=1 to k=50. Accuracy rises steeply from 27% at k=1 to nearly 80% at k=30, then levels off. Adding more images consistently helps — up to a point.

**View diversity gap**: comparing six gallery composition strategies at a fixed budget of twelve images. The worst strategy — registering only whole-plant shots — achieves 32%. The best — balanced across all four part types — achieves 72.6%. But here is the practical nuance: a **random** multi-part gallery achieves 70.5%, only 2 percentage points less than the carefully balanced one. The message for field registrars is: don't register only one part type, but you don't need to be rigidly systematic either.

**Location diversity gap**: having images from more sites helps, but the effect is smaller than simply adding more images. More quantity at one site generally beats fewer images spread thin across many sites.

*[Point to the quantity curve figure placeholder.]*

The curve here visualizes the quantity gap clearly. This is the most actionable finding for deployment: the fastest way to improve performance is to register more images for the underperforming species we identified in Experiment C.

---

## SLIDE 16 — Experiment E: Camera Robustness

This experiment asks: if someone photographs bamboo with a different phone than the one used to register the gallery — or in challenging lighting — how much does accuracy drop?

We constructed nine photometric augmentation profiles calibrated to the actual measured variation across the five capture devices in our dataset.

*[Point to the profile list and the figure placeholder.]*

Four profiles — warm white balance, overexposed, low dynamic range, and cool white balance — produce accuracy **within plus or minus 1.2 percentage points** of the clean baseline. These correspond to the kinds of differences you actually see between a phone camera and the Raspberry Pi camera. In other words, the real inter-device variation in our dataset falls entirely within the safe zone.

Three profiles produce meaningful degradation: noisy sensor at minus 10 percentage points, low-quality combined at minus 9, and **low light at minus 11** — the worst case. These all share a mechanism: spatially varying noise or blur that corrupts the fine-grained patch textures the DINOv3 attention mechanism relies on.

The practical implication is clear: the system is robust to normal field photography across different devices. The one scenario requiring attention is low-light conditions — and that is addressed in our recommendations.

---

## SLIDE 17 — Experiment F: Unregistered Species Rejection

A bamboo identification system that always returns a species — even when it has never seen that species before — is dangerous. A user acting on a wrong identification could select the wrong bamboo for construction or cultivation. This experiment validates that the rejection gate works.

The setup: we used a leave-out-species protocol where four species are completely removed from the gallery in each round and treated as unknown inputs.

*[Point to the stat cards and figure placeholder.]*

At 13 registered species, the MSP gate achieves **87.72% OOD recall** at a 5% false rejection budget. That means it correctly flags nearly 9 out of 10 unknown species queries as unrecognized, while wrongly blocking only about 1 in 20 genuine queries.

The scalability study shows that recall remains stable at 74 to 84 percent across catalog sizes from 3 to 9 species. The apparent instability at 11 and 12 species is a measurement artifact — not a gate failure — caused by too few OOD test cases remaining once most species are registered.

The key point is this: the rejection gate is already part of the deployed system. Every registration event recalibrates the threshold automatically. The system is designed to say "I don't know" rather than guess.

---

## SLIDE 18 — Experiment G: Inference Scalability

We benchmarked two scenarios on the actual Raspberry Pi CM5 at the target scale of 100 species and 300 images per species — which is well beyond what we currently have registered.

**Registration**: fitting the linear probe on 30,000 precomputed embeddings takes **9.86 seconds**. Against a 10-minute budget, that passes with enormous margin.

**Query**: classifying a 50-image aggregated query against a 100-species gallery takes **0.60 milliseconds**. The 30-second budget is met thousands of times over.

Why are these numbers so low? Because the costly operation — the DINOv3 backbone forward pass at around 200 milliseconds per image — happens once at registration time. Everything downstream operates on precomputed 384-dimensional vectors, which are trivially fast to process. Adding more species to the gallery does not add any cost at query time at all.

This is the architectural justification for incremental registration as the primary improvement mechanism. The system is designed to grow without slowing down.

---

## SLIDE 19 — Experiment H: Field Deployment Validation

Finally, we validated the assembled system in actual field use. Fourteen identification sessions were conducted across ten locations on the University of Antique campus, covering five registered species and one unregistered species.

*[Point to the stat cards and the field photo placeholder.]*

Across 14 sessions, the system produced **11 true positives, 1 false positive, and 2 false negatives**, for a session-level accuracy of **78.57%**, recall of **84.62%**, and precision of **91.67%**.

The single false positive was a Yellow Tiring session at the Bamboo Center — a different individual from a different angle than those in the gallery. The two false negatives were cases where the OOD gate fired conservatively and returned "cannot identify" rather than a wrong answer. That is the correct behavior.

How does 78.57% compare to our lab results? It sits between the site-local ceiling of 95.58% and the LOLO lower bound of 72.59%. The campus locations overlap with our dataset collection sites, so we were partway between those two conditions. This is exactly what we would expect.

---

## SLIDE 20 — Section Divider: Conclusions and Recommendations

*[Advance slide.]*

With those results in hand, we turn to our conclusions and recommendations.

---

## SLIDE 21 — Conclusions

Let me summarize what this work establishes.

**First**, a working, fully offline bamboo species identification system can be built on commodity embedded hardware. All five objectives were met.

**Second**, the DINOv3 ViT-S+/16 with a linear probe is an excellent choice for this task. Its self-supervised representations transfer well to a narrow domain, and its accuracy-latency tradeoff dominates every alternative we evaluated.

**Third**, 95.58% accuracy under site-local conditions meets our target. 72.59% under fully unseen-location conditions is a meaningful lower bound — and more importantly, we know exactly why it is 72.59% and not higher. The failure modes are species-specific and fixable.

**Fourth**, the rejection gate works. The system says "I don't know" when it should. This is not a minor feature — it is what makes the system safe to deploy for non-expert users.

**And fifth — and this is the most important conclusion** — the system is not static. Incremental registration is not a workaround for a limitation; it is the core mechanism by which the system is designed to improve over time. Every registration event improves accuracy. Every additional image from a new location closes a gap we identified in Experiment C. The coverage gap experiments prove this works.

---

## SLIDE 22 — Recommendation: Multi-Device Collaborative Gallery Expansion

Our first featured recommendation addresses what we believe is the fastest path to improving performance across the province.

The coverage gap experiments showed that gallery size and geographic diversity are the primary drivers of generalization. But collecting that data on a single device, by a single team, is slow. The solution is to allow multiple devices to share their galleries.

*[Walk through the three flow boxes.]*

The flow is straightforward. An expert on one device taps **Export** — the system serializes all registered species embeddings into a compact JSON file and pushes it to a GitHub repository. Another device, anywhere with a connection, pastes the repository URL and taps **Import** — the system fetches that file, creates any new species that are not yet registered locally, and merges embeddings for species that already exist. If the same repository is imported twice, nothing changes — the merge is idempotent.

Why embeddings and not raw images? Because the payload is compact — syncing 300 images is approximately 450 kilobytes of embedding data, not 90 megabytes of JPEGs. And because the raw photos never leave the device that captured them, which removes any privacy concern.

We are pleased to report that this feature is **not merely a recommendation** — it is already built and running in the current hardware codebase. The Sync Gallery screen is accessible from the drawer navigation on the device.

---

## SLIDE 23 — Recommendation: Gallery Quality Monitoring

Our second featured recommendation addresses a gap in transparency: neither the experts who build the gallery nor the general users who rely on it currently have visibility into the state of the gallery itself.

*[Point to the two columns.]*

**For experts**, the monitoring interface should surface actionable diagnostics: how many images does each species have, which morphological part types are covered, how many distinct collection sites are represented. These are the exact metrics that predict LOLO performance. An expert glancing at a dashboard that shows "Bangto — 4 images, 1 site, node only" knows immediately where the next registration effort should go — without needing to run an experiment to figure it out.

**For general users**, the purpose is different: expectation setting. A user who can see that a species has only three reference images before attempting an identification will not be confused when the system returns a low-confidence result or triggers the rejection gate. They understand why. This reduces frustration and improves trust in the system.

Together, these two views make the gallery's state transparent and actionable for both audiences — and directly support the system's design as a continuously improving tool.

---

## SLIDE 24 — Remaining Recommendations

Beyond those two featured recommendations, we have three additional directions for future work.

**Targeted data collection** should be the immediate priority. The LOLO results gave us a precise list: Bangto needs images from at least three more sites, Tinik needs images of the thorn-bearing variant, and Green-Tiring needs images from bontol-taramnan specifically. These are not vague suggestions — they are specific actions with predictable accuracy outcomes.

**Structured and guided registration** addresses the human factor. Currently, an expert can register images of any part type in any order. A guided interface that prompts for node, internode, leaf, and whole-plant shots before completing registration would structurally prevent the single-part gallery problem we identified in Experiment D.

**Image quality feedback at capture** addresses the low-light vulnerability from Experiment E. Adding blur detection and exposure level feedback during photo submission — and perhaps a small auxiliary light for nighttime field work — would prevent the accuracy degradation we measured at minus 11 percentage points under low-light conditions.

---

## SLIDE 25 — Thank You

*[Pause. Speak slowly and clearly.]*

To summarize: we have built a working, deployable, offline bamboo species identification system for the Province of Antique. It meets its accuracy target under site-local conditions, identifies its own limitations under unseen-location conditions, and is designed to improve over time through the very mechanism of field use.

We believe this system can genuinely support bamboo farmers, forestry workers, students, and researchers in the province — and serve as a foundation for the University of Antique's broader bamboo research mission.

*[Bow slightly toward the panel.]*

We are grateful to our adviser, to the College of Engineering and Architecture, and to this distinguished panel for the time and attention you have given our work. We are now ready to answer your questions.

Thank you.

---

## APPENDIX: Anticipated Panel Questions

These are the questions most likely to come from the panel. Prepare short, direct answers.

---

**Q: Why DINOv3 specifically? Is it open-source?**  
A: DINOv3 is a publicly available, open-weight model released by Meta AI. We chose it because it consistently outperformed all three CNN alternatives in our benchmark — including EfficientNet-B0, which is the most common choice for edge deployment. The 2.09 percentage point accuracy lead is significant given that the latency tradeoff is only 99 milliseconds, well within budget.

---

**Q: Your LOLO accuracy is only 72.59%. Is that acceptable for a deployable system?**  
A: LOLO is a worst-case bound — it withholds an entire location at once. In practice, any real user registering the system at a new site would contribute at least a few images from that site, which immediately shifts performance toward the site-local condition. The 95.58% site-local and 78.57% field deployment numbers are more representative of normal use. The value of LOLO is not the number — it is the diagnostic: it told us exactly which species and which gaps to address next.

---

**Q: Why not use a larger model for better accuracy?**  
A: We are constrained by the Raspberry Pi CM5 hardware. DINOv3 ViT-S+/16 is the largest model that fits within the real-time budget on that device. Larger models — ViT-B or ViT-L — would exceed the memory and latency limits. The ViT-S+/16 variant strikes the right balance for this deployment target.

---

**Q: What happens if someone photographs a bamboo species not in the database?**  
A: The MSP rejection gate catches this. At 13 registered species, it correctly identifies 87.72% of unregistered species queries and returns "cannot identify" rather than a wrong species name. The threshold is calibrated to a 5% false rejection budget, meaning fewer than 1 in 20 valid queries are wrongly blocked.

---

**Q: The acrylic casing doesn't look weatherproof. Can this work in rain?**  
A: The current prototype is intended for moderate field conditions, not adverse weather. We explicitly state in our scope and delimitations that heavy rainfall and extreme humidity are not supported in this prototype. Ruggedizing the enclosure — with an IP-rated housing and sealed ports — is a straightforward hardware improvement for a production version.

---

**Q: Why GitHub for the sync feature? That requires internet.**  
A: The sync feature is optional and only needed periodically — not for every identification. A user registers images offline, and when they reach a WiFi connection, they can push the gallery to GitHub. The core identification and registration workflows are entirely offline. GitHub was chosen because it has a stable public API, zero infrastructure cost, and is already used by the research community.

---

**Q: How many images are truly needed before the system is reliable in new locations?**  
A: Experiment D answers this directly. At k=10 images per species, LOLO accuracy is 67.6%. At k=30, it peaks at 79.6%. However, the practical advice from the view diversity results is equally important: those images should cover multiple part types — not just one. Ten well-chosen images, covering nodes, internodes, and leaves, perform significantly better than thirty images of the same part.

---

*End of script.*
