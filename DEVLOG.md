# MethodLab — DEVLOG

## Phase 8 — Module 8: Network models (Gaussian graphical model) (2026-07-10)

Built the full 3-part module (partial-correlation network / GGM). Status
`review` (orchestrator flips to `live`). All quality gates green.

### What was built

- **Wikipedia excerpt (verbatim, verified):** the single lead paragraph of
  **"Partial correlation"** (chosen over "Graphical model": "Network
  psychometrics" and "Gaussian graphical model" do not exist as articles, and
  the partial-correlation lead concretely defines the exact quantity the
  network's edges represent, whereas the graphical-model lead is generic).
  Revision id **1354988029**; `revision_url` =
  `…title=Partial_correlation&oldid=1354988029` in frontmatter + props.
  Re-fetched section-0 lead: current revision still equals 1354988029 and a
  whitespace-normalized exact match (VERBATIM MATCH: True; 881 chars). No
  footnote markers in the paragraph; trailing lead paragraphs (economic example,
  range, the multivariate-normal note) dropped as within policy.
- **Model layer** (`src/lib/stats/ggm.ts`, new, pure/seeded): ground-truth sparse
  SPD precision matrix `K` via a diagonally dominant construction
  (`buildPrecision(structure, p, strength)`; off-diagonals ±strength with
  ALTERNATING sign so the network shows both positive/solid and negative/dashed
  edges, diagonal `1 + degree*strength` ⇒ strict Gershgorin dominance ⇒ SPD).
  True partial correlations `pcor_ij = -K_ij/sqrt(K_ii K_jj)`
  (`partialCorrelations`). Own **`matInverse`** (Gauss-Jordan, partial pivoting,
  scale-relative singularity tolerance → null) and **`cholesky`** (lower factor,
  null if not PD). Data: `Sigma = K^{-1}`, `L = chol(Sigma)`, `x = L z`
  (`sampleMVN`). `estimatePcor` = sample covariance (divisor n−1) → invert → pcor,
  **no regularization**; returns `singular: true` (pcor null) when the covariance
  can't be inverted. `generateGgm` assembles the current estimate, all
  `C(p,2)` edges (true + estimated), a per-edge stability strip across 30
  independent re-rolls of the SAME model, MAE, and the count of true-zero edges
  estimated above |0.1|. `ingestGgm` is the upload path (drop rows with any
  blank/non-numeric item cell with a count — note `Number('')===0`, so empty
  strings are treated as NaN; refuse with `singular` when n ≤ p; nonparametric
  bootstrap stability strip).
- **Simulation** (`NetworkSim.svelte`, new): SimEngine layering; parent seeded
  with `initialSimState(schema, presets)` so SSR = first preset. Controls:
  structure (chain / hub / empty), nodes p (4–8), n (4–500), edge strength. Four
  presets, first active: **Sparse chain**, **Hub node**, **Empty network
  (independence)**, **Tiny n: unstable edges** (n=8, p=6). Charts are **plain
  SVG** for the circular-layout network (nodes on a circle, edge width ∝ |pcor|,
  solid positive / dashed negative / faint grey for |pcor|<0.1; true vs estimated
  side-by-side on **Reveal**) plus an Observable-Plot **edge-stability strip**
  (dots per edge across re-rolls, orange tick at the true value). When n ≤ p a
  templated **singular-covariance warning** replaces the charts. DynamicSentence
  (computed only): MAE of the estimated edges + false-edge count. Downloads /
  re-roll / lock-seed via SimPanel.
- **With-your-data:** `mode="upload"` — a variable-count wrapper: an item-count
  slider (3–8) drives the roles passed to the role-generic `DataUpload`
  (`item1`…`itemK`). Same estimator + bootstrap strip; privacy banner retained;
  `n ≤ p` refuses with the warning. "Load the bundled sample dataset" button.
- **Bundled dataset:** `public/data/sample-network.csv` (150 complete + 2
  incomplete rows, 6 items, wide format) from the seeded
  `scripts/make-network-data.mjs` (seed 20260710, same chain GGM, display mean 3).
  Recovers the alternating-sign chain (item1–item2 +0.34, item2–item3 −0.19,
  item3–item4 +0.26, item4–item5 −0.27, item5–item6 +0.32) with a couple of small
  spurious edges. Provenance in `public/data/README.md`.
- **Readings:** 4 Crossref-verified citations, all `why: ""`: Borsboom & Cramer
  2013 (Annu. Rev. Clin. Psychol., 9, 91–121, 10.1146/annurev-clinpsy-050212-185608);
  Epskamp & Fried 2018 (Psychological Methods, 23(4), 617–634, 10.1037/met0000167);
  Epskamp, Borsboom & Fried 2018 (Behavior Research Methods, 50(1), 195–212,
  10.3758/s13428-017-0862-1 — online-2017 / print-2018); Borsboom 2017 (World
  Psychiatry, 16(1), 5–13, 10.1002/wps.20375).
- **Tests** (`tests/ggm.test.ts`, +24): (a) pcor formula vs precision on 2×2/3×3
  hand cases + sign flip + alternating-sign build; (b) `matInverse` vs a known
  2×2 and the tridiagonal 3×3 inverse (A·A⁻¹=I to 1e-12), null on singular,
  zero-leading-pivot via pivoting; `cholesky` vs the classic [[4,12,−16],…] factor
  and L·Lᵀ reconstruction to 1e-12, null when not PD, all `buildPrecision`
  matrices SPD; (c) empirical covariance → Σ=K⁻¹ and inv(S) → K at n=40000;
  (d) estimated pcor → true pcor (hub) at large n, non-edges → 0, MAE small,
  0 false edges; (e) empty network → all |pcor| small; (f) determinism (data +
  edges + stability + MAE) and seed-sensitivity; (g) singular when n ≤ p
  (n=p and n<p), estimable when n>p, tiny-n preset unstable (re-roll spread >0.3)
  but estimable, plus the full `ingestGgm` upload policy (drop count, n≤p refusal,
  bootstrap determinism). Pre-existing 146 tests stayed green (170 total).

### Quality gates (all green)

- `npx vitest run` — **170 tests pass** (9 files); the pre-existing 146 stayed green.
- `npm run build` — **succeeds, zero warnings**; both `NetworkSim` islands emitted
  (`/_astro/NetworkSim.AUkWNiM7.js`, renderer `/_astro/client.svelte.BoGCkBfe.js`);
  the verbatim excerpt + `oldid=1354988029` permalink + 4 DOIs + KaTeX are present
  in `dist/modules/network-models/index.html`; the upload island carries
  `props="{&quot;mode&quot;:[0,&quot;upload&quot;]}"` with the `ssr` attribute.
- **Browser-verified the BUILT site** (methodlab-dev on :4321 serving `dist/`).
  Per the DEVLOG gotcha the preview tab is throttled (`client:visible` never
  fires) and `client.svelte.BoGCkBfe.js` needs the `ssr` attribute; mounted each
  island via the renderer with `client:'only'` (upload island got `{mode:'upload'}`).
  Confirmed: (a) SSR + mount land on **Sparse chain**; builtin readout "n=200,
  MAE 0.048, 1 of 10 true-zero edges > |0.1|"; the network SVG draws the
  alternating solid/dashed chain 1-2-3-4-5-6 with faint grey non-edges; (b) preset
  switching updates the network + sentence (Empty → 15 true-zero edges, MAE 0.053,
  3 spurious; Chain → back to 5 edges); (c) **Reveal** shows the True | Estimated
  networks side-by-side with "chain · 5 true edges · edge strength 0.40";
  (d) re-roll changes the estimates; (e) **Tiny n** preset (n=8): MAE 0.364 and
  8 of 10 true-zero edges spuriously > |0.1| — visibly unstable, strip fans out;
  (f) dragging n to 6 (= p) replaces the charts with the singular-covariance
  warning, restored at n=200; (g) upload: "Load the bundled sample dataset" →
  "2 of 152 rows dropped … 150 kept", strongest edge item1–item2 at 0.341 (=
  the offline estimate), network + bootstrap strip + privacy banner shown. No
  console errors.

### ROADMAP correctness checklist

- Reproduces textbook results at reference parameters — **PASS** (matInverse vs
  known 2×2/3×3 inverses; Cholesky vs the classic factor + L·Lᵀ to 1e-12;
  empirical covariance → K⁻¹ and estimated pcor → true pcor at large n; browser-
  observed chain recovery).
- Same seed + params ⇒ identical output — **PASS** (determinism test over data,
  edges, and the stability strip; seed 12345 reproducible in the browser).
- Small-sample instability visible, not hidden — **PASS** (Tiny-n preset: MAE
  0.364, 8/10 false edges, the stability strip fans out; the true-value tick makes
  the spread legible).
- At least one assumption violation / failure mode demonstrable — **PASS** (the
  n ≤ p singular-covariance warning, and the small-n false-edge inflation).
- Every reference verified to exist — **PASS** (4 Crossref DOIs).
- Wikipedia excerpt verbatim, attributed, with revision permalink — **PASS**.

### Reported note (not silently changed)

- **Unregularized GGM edges are noisy at finite n even when n > p.** At n=200,
  p=6 the honest estimator returns MAE ≈ 0.048 and typically 1–3 spurious edges
  above |0.1| out of the true-zero edges (browser-observed and in the bundled
  sample). This is the point of the module (and the motivation for the regularized
  networks in Epskamp & Fried 2018), not a defect — v1 deliberately uses no
  shrinkage, so the raw small-n behaviour and the n ≤ p breakdown are surfaced
  rather than hidden. The consistency tests assert convergence only at n=40000.

## Phase 7 — Module 7: Bayesian updating (prior × likelihood → posterior) (2026-07-10)

Built the full 3-part module. Status `review` (orchestrator flips to `live`).
All quality gates green.

### What was built

- **Wikipedia excerpt (verbatim, verified):** the single lead paragraph of
  **"Bayesian inference"**. Revision id **1362847806**; `revision_url` =
  `…title=Bayesian_inference&oldid=1362847806` in both frontmatter and props.
  Re-fetched the live section-0 lead and confirmed the current revision still
  equals 1362847806 and a whitespace-normalized exact match (VERBATIM MATCH:
  True; 837 chars). **Kept the inline pronunciation gloss
  `(/ˈbeɪziən/ BAY-zee-ən or /ˈbeɪʒən/ BAY-zhən)` verbatim** — it is neither a
  footnote marker nor whitespace, so under the "drop footnotes / normalize
  whitespace / nothing else" rule it stays; flagged for Berke if he prefers it
  trimmed.
- **Model layer** (`src/lib/stats/bayes.ts`, new): two conjugate updates, pure
  and seeded. (a) **Proportion** — Beta(α,β) prior + n Bernoulli(θ) → Beta(α+k,
  β+n−k), posterior mean (α+k)/(α+β+n). (b) **Mean** — Normal(m0,s0²) prior +
  Normal(μ, σ²=1 known) data → precision-weighted Normal posterior. Implemented
  `logGamma` (Lanczos), `logBeta`, `betaPdf`, the regularized incomplete beta
  `I_x(a,b)` (Numerical-Recipes `betacf` continued fraction) as the Beta CDF, and
  a `betaQuantile` (bisection + Newton). Reused `normalCdf`/`normalQuantile` from
  `pvalues.ts` (imported, not duplicated). Equal-tailed 95% credible intervals
  (Beta/Normal quantiles). Density grids (prior / normalized-likelihood /
  posterior), sequential-updating trace (posterior mean + 95% CI after each obs,
  step 0 = prior), seeded data generation, and `ingestBayes` upload path
  (all-0/1 → proportion, else mean; non-finite dropped with a count).
- **Simulation** (`BayesSim.svelte`, new): SimEngine layering; parent seeded
  with `initialSimState(schema, presets)` so SSR = first preset. Controls: model
  select (Proportion / Mean), Beta α/β, Normal m0/s0, true θ, true μ, n. Four
  presets, first active: **Flat prior (Beta(1,1))**, **Informative prior, small
  n**, **Prior–data conflict**, **Data swamp the prior (large n)** (all
  proportion; the model select reaches the Normal case). Two Observable Plot
  charts: (1) prior (dashed) / scaled likelihood (dotted) / posterior (solid)
  densities on one axis; (2) sequential posterior mean + 95% CI step plot.
  **Reveal** draws the true θ/μ as a rule and prints the closed-form posterior
  params. DynamicSentence (computed only): posterior mean, 95% CI, prior→posterior
  shift, MLE. Upload mode exposes the relevant prior controls for the chosen
  model and a σ=1 caveat note.
- **Bundled dataset:** `public/data/sample-bayes.csv` (50 Normal(0.5,1) values +
  a blank + `n/a`), from seeded `scripts/make-bayes-data.mjs` (seed 20260710).
  Continuous → the upload path picks the **mean** model; posterior recovers
  μ≈0.73 for this seed's sample (xbar 0.733). Provenance in
  `public/data/README.md`.
- **Readings:** 4 Crossref-verified citations, all `why: ""`: van de Schoot et
  al. 2014 (Child Development, 85(3), 842–860, 10.1111/cdev.12169); Kruschke 2013
  (JEP: General, 142(2), 573–603, 10.1037/a0029146); Wagenmakers et al. 2018
  Part I (Psychon. Bull. Rev., 25(1), 35–57, 10.3758/s13423-017-1343-3); Etz &
  Vandekerckhove 2018 (Psychon. Bull. Rev., 25(1), 5–34,
  10.3758/s13423-017-1262-3). The two Psychon. Bull. Rev. DOIs were corrected
  from memory-guessed values (which 404'd) via Crossref bibliographic search.
- **Tests** (`tests/bayes.test.ts`, +30): special functions vs R
  `pbeta`/`qbeta`/`dbeta` (values quoted per-assertion, also matched by scipy and
  by the Beta-Binomial identity `I_x(a,b)=P(Bin(a+b−1,x)≥a)` evaluated with a
  fresh binomial sum); exact Beta-Binomial posterior params + mean; precision-
  weighted Normal posterior; CI endpoints = R qbeta(0.025/0.975, 3, 9); large-n
  consistency (posterior mean → true value, fixed seed); prior–data-conflict
  ordering (prior mean < posterior < MLE, closer to MLE as n grows); densities
  integrate to ≈1; determinism; sequential-trace + upload-policy structure. The
  pre-existing 116 tests stayed green (146 total).

### Quality gates (all green)

- `npx vitest run` — **146 tests pass** (8 files); the pre-existing 116 stayed green.
- `npm run build` — **succeeds, zero warnings**; both `BayesSim` islands emitted
  (`/_astro/BayesSim.CbEN5vin.js`, renderer `/_astro/client.svelte.CLIpFLnH.js`);
  the verbatim excerpt + `oldid=1362847806` permalink + 4 DOIs + KaTeX are
  present in `dist/modules/bayesian-updating/index.html`; the upload island
  carries `props="{&quot;mode&quot;:[0,&quot;upload&quot;]}"`.
- **Browser-verified the BUILT site** (methodlab-dev on :4321 serving `dist/`).
  The preview tab is throttled (client:visible never fires), and this renderer
  version (`client.svelte.CLIpFLnH.js`) **returns early unless the `ssr`
  attribute is present** — so the mount fallback must KEEP `ssr` and pass
  `client:'only'` (do NOT strip `ssr`, contrary to older notes). Confirmed:
  (a) SSR + mount match the first preset (Beta(1,1), n=40, seed 12345: posterior
  mean 0.619 = 26/42, CI [0.469,0.758], MLE 0.625 = 25/40); (b) model select
  switches to the Normal case (density x-axis "μ →", posterior mean 1.347 =
  precision-weighted, CI [1.040,1.653]); (c) **Prior–data conflict** preset:
  posterior mean 0.380 sits between prior mean 0.100 and MLE 0.567; (d) re-roll
  changes the seed (12345→557588400) and the sentence; (e) reveal prints
  "true θ = 0.70 · posterior Beta(α=22, β=28) · MLE=0.667" and adds the
  true-value rule (density SVG dashed elements 2→3 on reveal); (f) upload: "Load
  the bundled sample dataset" → "not all 0/1, so the mean model is used; 1 of 51
  rows dropped", posterior mean 0.729 ≈ xbar 0.733, prior controls + σ=1 note +
  2 charts shown. No console errors.

### ROADMAP correctness checklist

- Reproduces textbook results at reference parameters — **PASS** (Beta CDF/
  quantile match R pbeta/qbeta and the Beta-Binomial identity; posterior mean
  and precision-weighting exact; browser-observed 26/42, precision-weighted μ).
- Same seed + params ⇒ identical output — **PASS** (determinism test; seed 12345
  reproducible in the browser).
- Small-sample instability visible, not hidden — **PASS** ("Informative prior,
  small n" preset; the sequential CI band is visibly wide at small step counts;
  the prior dominates the posterior when n is small).
- At least one assumption violation / failure mode demonstrable — **PASS**
  (prior–data conflict: a wrong-but-confident prior biases the posterior away
  from the data at small n, and only large n swamps it — the two dedicated
  presets show both regimes; the mean model's σ=1 assumption is surfaced).
- Every reference verified to exist — **PASS** (4 Crossref DOIs).
- Wikipedia excerpt verbatim, attributed, with revision permalink — **PASS**.

### Reported note (not silently changed)

- **Bayesian "consistency" is asymptotic, not a small-n guarantee.** The bundled
  upload sample (true μ=0.5, n=50) recovers a posterior mean of 0.729 because the
  seed's 50 draws happen to average 0.733 — the posterior correctly tracks the
  *data*, not the unknown true value, at finite n. The consistency test asserts
  convergence only at n=8000 (tol ~0.01–0.05). Surfacing the honest finite-sample
  behaviour is the point; no shrinkage-to-truth is faked.

## Phase 5 — Module 5: Cross-lagged dynamics — the VAR(1) simulator (2026-07-10)

Built the full 3-part module (the multivariate extension of the AR(1) flagship).
Status `review` (orchestrator flips to `live`). All quality gates green.

### What was built

- **Wikipedia excerpt (verbatim, verified):** the **two** lead paragraphs of
  **"Vector autoregression"**, pasted verbatim into the `WikiExcerpt` slot
  (footnote markers droppable). Revision id **1327848691**; `revision_url` =
  `…title=Vector_autoregression&oldid=1327848691` in both frontmatter and the
  component props. Confirmed the current revision still equals 1327848691 and a
  whitespace-normalized exact match (VERBATIM MATCH: True).
- **Model layer** (`src/lib/stats/var1.ts`, new): bivariate person-centered
  VAR(1) `y_t = A y_{t-1} + e_t`, `e ~ N(0, Sigma)`, `Sigma = [[1,rho],[rho,1]]`,
  person means `mu_p ~ N(0, tau^2)` (deviations generated then means added).
  Stationary covariance `Gamma0` solved closed-form from the discrete Lyapunov
  equation via the vec/Kronecker identity `vec(Gamma0)=(I−A⊗A)^{-1} vec(Sigma)`
  (4x4 Gaussian-elimination solve, symmetrised). Initial value drawn from
  `N(0, Gamma0)` (2x2 Cholesky). `spectralRadius(A)` via the closed-form 2x2
  eigenvalues (real and complex-conjugate branches); `isStationary` = radius < 1;
  non-stationary A returns `Gamma0=null` and the process is flagged rather than
  plotted. `estimatePersonA` = per-person OLS (two regressions of `y_t` on
  `y_{t-1}` with intercept, one shared centered predictor cross-product matrix);
  pooled by elementwise mean. `estimateSeries` also returns pooled empirical
  `Gamma0`, lag-1 cross-covariance `Gamma1`, and lag-1 cross-correlation.
  `ingestVar` is the upload path (group by id, sort by time, drop persons with
  < `MIN_SERIES_LENGTH = 5` with a count).
- **Simulation** (`VarSim.svelte`, new): SimEngine layering, parent state seeded
  with `initialSimState(schema, presets)` so SSR = the first preset. Params: a11,
  a22, a12, a21, rho, T, persons, tau. Four presets, first active: **Independent
  inertia** (a12=a21=0), **One-way spillover (X→Y)** (a21=0.3, a12=0), **Feedback
  loop** (a12=a21=0.25), **Tiny T: biased estimates** (T=12, the failure-mode
  demo). Variable names are generic **X** and **Y** (no invented psychological
  narrative). Two Observable Plot charts: (1) one sampled person's X and Y over
  time; (2) a per-person coefficient strip — one row per coefficient, per-person
  estimate dots + a solid accent tick at the true value + a dashed ink tick at
  the pooled mean, so the small-T inertia attenuation reads as the gap. The
  optional path/network diagram was **skipped** (it turned decorative and was not
  cleanly testable in Plot). **Non-stationarity warning:** when `spectralRadius ≥
  1` the charts are replaced by a templated warning that names the radius.
  **Reveal** prints A, Sigma, Gamma0, and the spectral radius. DynamicSentence
  (computed only): mean estimated inertias/cross-lags vs the true values at the
  current T.
- **With-your-data:** `mode="upload"` embeds `DataUpload` with roles
  `[id, time, x, y]` (DataUpload is already role-generic — no change needed).
  A **"Load the bundled sample dataset"** button fetches the bundled CSV. Privacy
  banner retained.
- **Bundled dataset:** `public/data/sample-var.csv` (967 rows, 26 persons, long
  format id/time/x/y). Generated by the seeded `scripts/make-var-data.mjs` (seed
  20260710, same VAR model, `A=[[0.5,0],[0.3,0.4]]` one-way spillover, rho=0.2,
  tau=6, scale 6, display mean 50). Persons p25/p26 have only 3/4 points so the
  drop-notice fires on load. Provenance in `public/data/README.md`.
- **Readings:** 4 Crossref-verified citations, all `why: ""`: Bringmann et al.
  2013 (PLoS ONE, 8(4), e60188, 10.1371/journal.pone.0060188); Hamaker, Kuiper &
  Grasman 2015 (Psychological Methods, 20(1), 102–116, 10.1037/a0038889);
  Epskamp, Waldorp, Mõttus & Borsboom 2018 (Multivariate Behavioral Research,
  53(4), 453–480, 10.1080/00273171.2018.1454823); Usami, Murayama & Hamaker 2019
  (Psychological Methods, 24(5), 637–657, 10.1037/met0000210).
- **Tests** (`tests/var1.test.ts`, +27): spectral radius on 6 hand cases
  (diagonal, anti-diagonal, triangular, complex-conjugate = sqrt(det), feedback,
  boundary); Lyapunov reconstruction residual ~0 and the decoupled closed form;
  empirical Gamma0 ~ Lyapunov Gamma0 (long run); empirical Gamma1 ~ A·Gamma0;
  a12=a21=0 ⇒ cross-lags ~0, inertia recovers a11/a22, margin ACF(1) ~ a11;
  OLS→A at large T with inertia attenuation at small T (and shrinking bias);
  determinism; non-stationary flag + null Gamma0; estimatePersonA edge cases;
  full `ingestVar` upload policy. Pre-existing 67 tests stayed green.

### Quality gates (all green)

- `npx vitest run` — **94 tests pass** (6 files); the pre-existing 67 stayed green.
- `npm run build` — **succeeds, zero warnings**; the `VarSim` island is emitted
  (`/_astro/VarSim.CMjMKUwT.js`), and the verbatim excerpt + `oldid=1327848691`
  permalink + 4 DOIs are present in `dist/modules/var-cross-lagged/index.html`.
- **Browser-verified the BUILT site** (methodlab-dev preview on :4321 serving
  `dist/`; the preview tab now has a real viewport, so `client:visible` hydrated
  naturally after scrolling the islands into view). Confirmed: (a) SSR + hydrated
  state match the first preset ("Independent inertia": a11=0.50, a22=0.40, a12=0,
  a21=0, rho=0.20, T=50, P=30; sentence â11=0.431/â22=0.371, cross-lags ~0);
  (b) One-way-spillover preset recovers â21=0.342 (true 0.30) with â12~0;
  (c) Tiny-T preset attenuates the inertia (â11=0.277 vs true 0.50) and the
  coefficient strip's dashed mean tick sits left of the true-value accent tick;
  (d) Re-roll changes the seed (12345→700380443) and the sentence; (e) Reveal
  shows A/Sigma/Gamma0/spectral-radius (Gamma0[0][0]=1.33=1/(1−0.25) ✓, radius
  0.500); (f) driving a11=a22=0.9, a12=a21=0.5 (spectral radius 1.400) replaces
  the charts with the non-stationarity warning and Gamma0 = —; (g) upload: "Load
  the bundled sample dataset" → drop notice "2 of 26 persons were dropped …
  24 remaining", Â=[[0.46,0.03],[0.28,0.38]] (recovers the one-way spillover),
  cross-corr X→Y=0.413 > Y→X=0.235, 2 charts, privacy banner present. One
  screenshot taken as plain-design evidence. No console errors.

### ROADMAP correctness checklist

- Reproduces textbook results at reference parameters — **PASS** (Lyapunov
  Gamma0 = empirical long-run covariance; empirical Gamma1 = A·Gamma0; ACF(1) ~
  a11; decoupled Gamma0 closed form; all tested + browser-observed).
- Same seed + params ⇒ identical output — **PASS** (determinism test; seed 12345
  reproducible in the browser).
- Small-sample instability visible, not hidden — **PASS** (Tiny-T preset + the
  true-vs-mean coefficient ticks + the bias sentence).
- At least one assumption violation / failure mode demonstrable — **PASS** (the
  non-stationarity warning at spectral radius ≥ 1; plus the small-T inertia
  attenuation).
- Every reference verified to exist — **PASS** (4 Crossref DOIs).
- Wikipedia excerpt verbatim, attributed, with revision permalink — **PASS**.

### Reported statistical note (not silently changed)

- The **small-T bias in VAR(1) OLS is not symmetric across coefficients.** The
  Nickell-type bias attenuates the **own-lag (inertia) terms** toward zero
  (â11, â22 fall below a11, a22 at small T, confirmed in the browser: â11≈0.28 at
  T=12 vs true 0.50). The **cross-lag terms are NOT reliably attenuated** — at
  T=10 the seeded fixture gave â12≈0.37 against a true a12=0.30 (an *upward*
  departure). This is a genuine property of the multivariate estimator (the bias
  is dominated by the own-lag coefficient), so `tests/var1.test.ts` asserts only
  the robust inertia attenuation, not cross-lag attenuation. No correction is
  applied — surfacing the raw estimator's behaviour is the point.

## Phase 3 — Module 3: Within-person dynamics — the AR(1) daily-diary simulator (2026-07-09)

Built the full 3-part module (the psychometrics niche flagship). Status
`review` (orchestrator flips to `live`). All quality gates green.

### What was built

- **Wikipedia excerpt (verbatim, verified):** the first **three** lead
  paragraphs of **"Autoregressive model"**, pasted verbatim into the
  `WikiExcerpt` slot (footnote markers droppable; the en-dash in
  "autoregressive–moving-average" preserved). Revision id **1358105099**
  (2026-06-06); `revision_url` =
  `…title=Autoregressive_model&oldid=1358105099` in both frontmatter and the
  component props. Re-fetched the live intro extract and confirmed the current
  revision still equals 1358105099 and a whitespace-normalized exact match
  (VERBATIM MATCH: True). The 4th lead paragraph (LLMs) was intentionally
  dropped as off-topic; dropping trailing paragraphs is within policy.
- **Model layer** (`src/lib/stats/ar1.ts`, new): mean-centered AR(1) generator
  `y_t = mu_p + phi*(y_{t-1}-mu_p) + eps_t`, `eps ~ N(0, sigma^2)`, initialised
  from the stationary distribution `y_0 ~ N(mu_p, sigma^2/(1-phi^2))` so the
  series is stationary from t=0. Shared `phi` across persons; person means
  `mu_p ~ N(GRAND_MEAN=50, tau^2)` (the diary flavour). Fixed stream order (all
  person means, then each person's init + T-1 innovations) for reproducibility.
  Estimators: per-person lag-1 **OLS** `phi-hat` (slope of y_t on y_{t-1}), the
  pooled mean/median across persons, and the empirical ACF averaged over persons
  (standard divide-by-T estimator, own-mean centered). `generate()` also returns
  the theoretical ACF `phi^lag` and stationary SD `sigma/sqrt(1-phi^2)`.
  `estimateSeries()` is shared by the generator and the upload path;
  `ingestDiary()` implements the upload path (group by id, sort by time, drop
  persons below `MIN_SERIES_LENGTH = 5` with a count).
- **Simulation** (`Ar1Sim.svelte`, new): SimEngine layering (pure model in
  `ar1.ts`, control+view in the component). Parent state seeded with
  `initialSimState(schema, presets)` so SSR = the first preset. Params: phi
  (−0.9..0.9), T, persons, sigma, tau. Four presets, first active on load:
  **Typical daily diary (2 weeks)** (T=14, phi=0.4), **High-inertia mood**
  (phi=0.8), **Tiny T: biased inertia estimates** (T=7, phi=0.6 — the
  failure-mode demo), **Near-white noise (φ≈0)**. Three Observable Plot charts:
  (1) spaghetti of per-person trajectories (thin low-opacity line per person;
  on reveal, grand-mean + ±stationary-SD rules); (2) empirical ACF stems+dots
  with the theoretical `phi^lag` overlaid **on reveal**; (3) histogram of
  per-person `phi-hat` with a solid accent rule at the **true phi** and a dashed
  rule at the **mean phi-hat**, so the small-T downward bias reads as the gap
  between them. **Reveal** prints phi/mu/sigma/tau, the stationary SD and the
  theoretical-ACF note. Two DynamicSentences (computed numbers only): the
  builtin readout (mean phi-hat vs true phi with the bias magnitude and
  direction, plus ACF(1)); the upload readout (persons, mean/median phi-hat,
  ACF(1), mean SD). SimPanel re-roll / lock-seed / download plot (spaghetti SVG)
  / download data (long-format id,time,value CSV) all wired.
- **With-your-data:** `mode="upload"` embeds `DataUpload` with roles
  `[id, time, value]` (long format), sorts by time within person, drops persons
  with fewer than 5 observations (threshold stated in UI text) with a visible
  templated count, and runs the same estimators + charts. A **"Load the bundled
  sample diary"** button fetches the bundled CSV. Privacy banner retained.
- **Bundled dataset:** `public/data/sample-diary.csv` (490 rows, 25 persons,
  long format id/day/mood). Generated by the seeded
  `scripts/make-diary-data.mjs` (seed 20260709, own mulberry32, same AR(1)
  model: phi=0.5, sigma=8, tau=7, mean 55, mood clamped 0–100). Persons p24/p25
  have only 3/4 days so the drop-notice is exercised on load. Provenance in
  `public/data/README.md`.
- **Readings:** 4 verified citations, all `why: ""`: Kuppens, Allen & Sheeber
  2010 (Psych Science; Crossref); Jongerling, Laurenceau & Hamaker 2015
  (**Multivariate Behavioral Research**, not Psychological Methods — corrected
  from the prompt's guess; Crossref); Hamaker & Wichers 2017 (Current Directions
  in Psychological Science; Crossref); Bolger & Laurenceau 2013 (Guilford Press
  book, verified via the publisher page HTTP 200, ISBN 9781462506781).
- **Tests** (`tests/ar1.test.ts`, +19): determinism (series + full estimate);
  empirical ACF(k) ≈ phi^k for large T; empirical stationary SD ≈
  sigma/sqrt(1-phi^2); mean phi-hat below true phi at small T and converging at
  large T (plus monotone bias shrinkage small<medium<large); phi=0 ⇒ ACF(1)≈0
  and mean phi-hat≈0; negative-phi ACF sign alternation; estimator/ACF edge
  cases; person-mean spread ≈ tau; and the full `ingestDiary` upload policy
  (time-sort, min-length drop with count, non-finite drop, custom threshold,
  null estimate when nothing kept). Pre-existing 48 tests stayed green.

### Quality gates (all green)

- `npx vitest run` — **67 tests pass** (5 files); the pre-existing 48 stayed
  green.
- `npm run build` — **succeeds, zero warnings**; the `Ar1Sim` islands emitted
  (`/_astro/Ar1Sim.CMLY5kZT.js`, renderer `/_astro/client.svelte.CLIpFLnH.js`),
  verbatim excerpt + `oldid=1358105099` permalink + 3 DOIs + the book link + 6
  KaTeX blocks present in `dist/modules/ar1-diary/index.html`; the upload island
  carries `props="{"mode":[0,"upload"]}"`.
- **Browser-verified the BUILT site** (methodlab-dev preview on :4321 serving
  `dist/`; confirmed component-url/renderer-url point at the emitted chunks and
  the page is not a dev build). Per the DEVLOG gotcha the preview tab has a
  zero-height viewport. **Note:** calling `astro-island.hydrate()` resolved but
  did NOT attach client interactivity/effects here (what showed was SSR HTML,
  since `generate()` also runs server-side); the reliable path was to import the
  renderer + `Ar1Sim` chunk and mount with the hydrator at **`client:'only'`**
  onto each island (the upload island passed `{mode:'upload'}`). Confirmed:
  (a) SSR + mounted state match the first preset (Typical daily diary, φ=0.40,
  T=14, P=30, seed 12345; sentence φ̂=0.264 vs true 0.40, ACF(1)=0.238);
  (b) the Tiny-T preset updates controls/sentence (φ=0.60, T=7, P=40; φ̂=0.293
  vs true 0.60 — downward bias 0.307) and its φ̂-histogram draws the mean-φ̂ rule
  (x≈160px) visibly LEFT of the true-φ rule (x≈203px); (c) Reveal shows
  φ=0.60·μ=50·σ=1.00·τ=0.50 → stationary SD 1.250 and overlays the theoretical
  ACF (ACF chart goes from 6 to 12 dots); (d) Re-roll changes the seed
  (12345→1769004987) and the sentence; (e) upload: "Load the bundled sample
  diary" → drop notice "2 of 25 persons were dropped … 23 remaining", estimate
  φ̂=0.397 (median 0.443), ACF(1)=0.377, mean SD 8.219, 3 charts, privacy banner
  present. No console errors.

### ROADMAP correctness checklist

- Reproduces textbook results at reference parameters — **PASS** (ACF(k)≈phi^k,
  stationary SD≈sigma/sqrt(1-phi^2), tested + browser-observed).
- Same seed + params ⇒ identical output — **PASS** (determinism test; seed
  12345 reproduces φ̂=0.264 on reload).
- Small-sample instability visible, not hidden — **PASS** (Tiny-T preset + the
  true-φ/mean-φ̂ rules + the bias sentence).
- At least one assumption violation / failure mode demonstrable — **PASS**
  (small-T downward bias of the OLS inertia estimate).
- Every reference verified to exist — **PASS** (3 Crossref DOIs + publisher page).
- Wikipedia excerpt verbatim, attributed, with revision permalink — **PASS**.

### Reported statistical note (not silently changed)

- The **lag-1 OLS `phi-hat` is downward-biased in short series** (Hurwicz /
  Marriott-Pope bias ≈ −(1+3·phi)/T). This is the intended failure-mode demo,
  not a defect: at T=7, phi=0.6 the across-person mean phi-hat is ≈0.29 (bias
  ≈ −0.31), and the empirical ACF is likewise attenuated (ACF(1)≈0.20 vs 0.60).
  The estimate converges up to phi as T grows (tested at T=800). The module
  reports the true phi (a visible input slider) alongside phi-hat so the bias is
  never hidden. No bias correction is applied — surfacing the raw estimator's
  behaviour is the point.

## Phase 2 — Module 2: Reliability & the intraclass correlation (ICC) (2026-07-09)

Built the full 3-part module. Status `review` (orchestrator flips to `live`).
All quality gates green.

### What was built

- **Wikipedia excerpt (verbatim, verified):** the two-paragraph lead of
  **"Intraclass correlation"**, pasted verbatim into the `WikiExcerpt` slot.
  Revision id **1344081038** (2026-03-18); `revision_url` =
  `…title=Intraclass_correlation&oldid=1344081038` in both frontmatter and the
  component props. Re-fetched the live lead extract and confirmed a whitespace-
  normalized exact match (VERBATIM MATCH: True).
- **Model layer** (`src/lib/stats/icc.ts`, new): two-way variance-components
  generator `x_ij = μ + s_i + r_j + e_ij` (μ = `BASELINE_MEAN` 50, purely a
  display offset; ICCs depend only on the three variances), seeded via
  `mulberry32`/`randNormal`. Stream order fixed (subject effects → rater effects
  → residuals row-major) for reproducibility. `estimateICC(matrix)` returns the
  ANOVA mean squares (BMS, JMS, EMS, WMS) and the three single-measure
  coefficients ICC(1), ICC(A,1)/ICC(2,1) (absolute agreement),
  ICC(C,1)/ICC(3,1) (consistency) via the Shrout & Fleiss (1979) / McGraw &
  Wong (1996) formulas. `generate(params, seed)` returns the current matrix +
  estimate + the distribution of the estimators across 240 independent re-draws
  (SD/mean per estimator) for the sampling-variability view. `populationIcc`
  gives the closed-form population agreement `σ²ₛ/(σ²ₛ+σ²ᵣ+σ²ₑ)` and consistency
  `σ²ₛ/(σ²ₛ+σ²ₑ)`. `pivotLongToWide` implements the upload path.
- **Simulation** (`IccSim.svelte`, new): SimEngine layering (pure model in
  `icc.ts`, control+view in the component). Parent state seeded with
  `initialSimState(schema, presets)` so SSR = the first preset (no Phase-1
  "frozen at schema defaults" mismatch). Params: subjects, raters, σ²ₛ, σ²ᵣ, σ²ₑ.
  Four presets, first active on load: **Typical inter-rater study**, **Small
  pilot (unstable)**, **Rater bias: ICC(2,1) ≠ ICC(3,1)** (the assumption/
  failure-mode demo), **Near-perfect agreement**. Two Observable Plot charts:
  (1) rater spread — subjects sorted by mean, one line+dots per rater, so rater
  bias reads as vertical separation of the rater lines; (2) sampling
  variability — overlaid histograms of ICC(2,1) and ICC(3,1) across the 240
  re-draws. **Reveal** toggle prints the true variance components and the
  implied population agreement/consistency and draws them as dashed rules on the
  variability chart. Estimate table labels each coefficient with BOTH notations.
  One DynamicSentence (computed numbers only): current estimates + the re-draw
  SD/mean of ICC(2,1) and ICC(3,1). SimPanel re-roll / lock-seed / download
  plot (rater-spread SVG) / download data (the current matrix as CSV) all wired.
- **With-your-data:** `mode="upload"` embeds `DataUpload` with roles
  `[id, rater, score]` (long format), pivots to a subject × rater matrix, and
  runs the same estimators + rater-spread chart. A **"Load the Shrout & Fleiss
  (1979) example"** button fetches the bundled CSV so the anchor dataset is
  available in the UI. Privacy banner retained (in DataUpload).
- **Bundled dataset:** `public/data/shrout-fleiss-1979.csv` (24 rows, long
  format, the exact 6×4 matrix from the 1979 paper / R `psych::ICC` docs).
  Provenance + the reference ICC values documented in `public/data/README.md`.
- **Readings:** 4 DOI-verified citations (Crossref), all `why: ""`:
  Shrout & Fleiss 1979; McGraw & Wong 1996; Koo & Li 2016; Cicchetti 1994.
- **Tests** (`tests/icc.test.ts`, +16): Shrout & Fleiss anchor (ICC(1)=0.17,
  ICC(2,1)=0.29, ICC(3,1)=0.71 and BMS/JMS/EMS = 11.242/32.486/1.019);
  determinism (matrix + full result + replications); large-sample convergence of
  mean ICC(2,1)→agreement and ICC(3,1)→consistency; rater-bias separation
  (ICC(3,1)−ICC(2,1) > 0.25) and its collapse when σ²ᵣ=0; small-pilot instability
  (spread of ICC(2,1) larger for n=5 than n=60); and the pivot/unbalanced-data
  policy (balanced pivot, dropping incomplete subjects, and reproducing the
  Shrout & Fleiss matrix from its long form).

### Unbalanced-data policy (decision)

Long-format upload is pivoted to a **balanced** subject × rater matrix; any
subject that does not have exactly one finite score for **every** observed rater
is **dropped**, and a templated DynamicSentence reports "{dropped} of {total}
subjects were dropped … the ICC is computed on the {kept} complete subjects."
Duplicate (id, rater) cells also drop that subject (ambiguous). If fewer than 2
complete subjects or fewer than 2 raters remain, the sim refuses with a clear
message instead of estimating. Rationale: the single-measure mean-squares
formulas assume a complete crossed design; silent imputation would misstate
reliability, so listwise deletion with a visible count is the honest default.

### Reported statistical note (not silently changed)

- **ICC(1) is not a consistent estimator of the population agreement for this
  crossed design.** The generator uses the *same* raters for every subject
  (two-way structure); ICC(1) assumes a one-way/nested design (each subject
  rated by a different, independent set of raters). Applied to crossed data it
  reflects the realized spread of the k rater effects rather than σ²ᵣ, so the
  convergence test asserts ICC(2,1)→agreement and ICC(3,1)→consistency but
  **not** ICC(1)→agreement. ICC(1) is still displayed (as `psych::ICC` does).
- ICC(2,1) (absolute agreement) estimates σ²ᵣ from only k rater means (df=k−1),
  so it needs many *raters* as well as many subjects to converge; the
  convergence test averages over 16 seeds to average out that df=k−1 noise. This
  is a genuine property of the estimator, surfaced in the small-pilot preset.

### Quality gates (all green)

- `npx vitest run` — **48 tests pass** (4 files); the pre-existing 32 stayed green.
- `npm run build` — **succeeds, zero warnings**; both `IccSim` islands emitted
  (`/_astro/IccSim.DlXfXLNR.js`, renderer `/_astro/client.svelte.CLIpFLnH.js`),
  verbatim excerpt + `oldid=1344081038` permalink + 4 DOIs present in `dist/`.
- **Browser-verified the BUILT site** (astro preview on :4321, the methodlab
  server; per the DEVLOG gotcha the preview tab has a zero-height viewport, so
  both `client:visible` islands were manually mounted via `preview_eval`
  importing the renderer + `IccSim` chunk and hydrating each `astro-island` with
  its props). Confirmed: (a) SSR + hydrated state match the first preset
  ("Typical inter-rater study", 20×4, σ² = 1.00/0.10/0.35, ICC 0.554/0.560/0.590);
  (b) clicking the Rater-bias preset updates controls/table/sentence
  (ICC(2,1)=0.393 vs ICC(3,1)=0.627, re-draw means 0.405 vs 0.757); (c) Re-roll
  changes the seed (12345→1460064004) and the estimates; (d) Reveal shows
  σ²ₛ=1.00·σ²ᵣ=1.50·σ²ₑ=0.30 → agreement 0.357, consistency 0.769 (= 1/2.8,
  1/1.3) and draws 2 dashed population rules; (e) the Rater-bias preset visibly
  separates ICC(2,1) from ICC(3,1). Upload island: the "Load Shrout & Fleiss"
  button fetch→parse→pivot→estimate yields ICC(1)=0.166, ICC(2,1)=0.290,
  ICC(3,1)=0.715 (the published anchor). No console errors.

## Phase 1 — Module 1: Sampling distributions & the standard error (2026-07-08)

Turned the Phase-0 demo into the shippable module. Status set to `review`
(orchestrator flips to `live`). All quality gates green.

### What was built

- **Wikipedia excerpt (verbatim, verified):** switched the module from "Standard
  error" to **"Sampling distribution"** (better fit; lead is clean). Pasted the
  full two-paragraph lead verbatim into the `WikiExcerpt` slot. Revision id
  **1362360882** (2026-07-03); `revision_url` =
  `…title=Sampling_distribution&oldid=1362360882` in both frontmatter and the
  component props. Re-fetched the live extract and confirmed a whitespace-
  normalized exact match (VERBATIM MATCH: True).
- **Model layer** (`src/lib/stats/sampling.ts`, rewritten): five populations —
  `normal` N(0,1), `uniform` U(0,1), `skewed` Exp(1), `likert` (discrete 1–5,
  probs `[.1,.2,.4,.2,.1]`, μ=3, σ=√1.2), and `custom` (uploaded data resampled
  **with replacement**; σ is the finite-population sd, ÷N). `generate()` returns
  sample means, one current sample, population draws, closed-form μ/σ, theoretical
  σ/√n, empirical SE, and **nominal-95% CI coverage** (fraction of x̄ ± 1.96·s/√n
  intervals containing μ). Fixed stream order → reproducible. Added
  `populationInfo()` (true density/pmf + range) for the reveal overlay and
  `populationMoments()`.
- **Simulation** (`SamplingDistSim.svelte`, rewritten): three linked Observable
  Plot charts (population · one current sample · sampling distribution of the
  mean). Presets as named scenarios ("Small pilot study", "Large survey",
  "Skewed + tiny n (CLT not kicked in)", "Uniform, moderate n"); first active on
  load. **"Reveal the generating model"** toggle overlays the true population
  density/pmf, the normal(μ, σ/√n) curve on the means chart, and prints μ / σ /
  σ/√n. DynamicSentence reports empirical SE vs σ/√n (with ratio) and CI coverage.
  Downloads/seed/re-roll via SimPanel (means chart is the exported SVG).
- **With-your-data:** same component in `mode="upload"` embeds `DataUpload`; an
  uploaded numeric column becomes the population and is resampled with
  replacement into the same charts + sentence. Privacy banner retained.
- **Sample dataset:** `public/data/sample-scores.csv` (300 rows: `wellbeing`
  Likert-sum, `reaction_ms` lognormal), generated by the seeded
  `scripts/make-sample-data.mjs` (seed 20260708, own mulberry32). Provenance
  documented in `public/data/README.md`.
- **Readings:** 5 DOI-verified citations (Crossref), all `why: ""` (owner writes
  them; component renders the TODO style): Belia et al. 2005; Cumming/Fidler/Vaux
  2007; Cumming 2014; Morey et al. 2016; Cohen 1994.
- **Tests** (`tests/sampling.test.ts`, +15): empirical SE ≈ σ/√n for all five
  populations; Likert & uniform closed-form moments; Exp(1) mean/sd + skew ≈ 2;
  custom finite-population sd (÷N); determinism (built-in + custom resampling);
  coverage instability (normal n=50 ≈95%, skewed n=4 under-covers and < normal
  n=4); reveal-overlay densities.
- **Text policy:** removed the one prose violation (the "theoretical standard
  error of the mean is …" sentence). Replaced with a bare KaTeX display formula
  `SE_x̄ = σ/√n` + a symbol legend (labels only). `content.config.ts` status enum
  gained `review`.

### Quality gates (all green)

- `npx vitest run` — **32 tests pass** (3 files).
- `npm run build` — **succeeds, zero warnings**; both sim islands wired
  (`component-url` → emitted `SamplingDistSim.*.js`), KaTeX CSS + 19 self-hosted
  woff2 fonts, 5 DOIs, verbatim excerpt, `oldid` permalink all present in
  `dist/`.
- Runtime: served the module route from a **methodlab-only** `astro preview` on
  :4321 (started/stopped by this session) — HTTP 200, both islands mounted,
  excerpt/formula/DOIs served. **Browser-hydration check was intentionally
  skipped**: the only running preview server was `studio-deck` (another project,
  port 8799) which this task forbids using, and `preview_start` reused it instead
  of honoring the `methodlab-dev` config. Hydration wiring is verified via the
  emitted island chunks; the `client:visible` pattern is unchanged from the
  Phase-0 browser-verified baseline.

### Reported discrepancy (not silently fixed)

- The CI-coverage statistic uses the **z multiplier 1.96**, not the t-quantile.
  So even the normal population under-covers at very small n (normal n=4 ≈ 85%),
  purely from ignoring the t-correction. The skewed population under-covers
  *further* (n=4 ≈ 78% < 85%), which is the intended CLT/assumption-violation
  demonstration. This is a deliberate modeling choice (the sim shows the naive
  z-interval practitioners often use); flagged here rather than "corrected".

## Phase 0 — Scaffold (2026-07-08)

Static Astro site with the three-part module anatomy, seeded-RNG + stats
libraries, the four core components, one wired demo module, and passing tests.
`npm run build` produces a plain static `dist/` deployable to GitHub Pages or
Cloudflare Pages.

### How to run

Node 22 lives at `~/opt/node22/bin` (no sudo, no Homebrew). Prefix every command:

```bash
export PATH="$HOME/opt/node22/bin:$PATH"

npm install            # already run; installs pinned versions
npm run dev            # dev server (localhost:4321)
npm run build          # static build -> dist/
npm run preview        # serve the built dist/
npm test               # vitest run (also: npm run test:watch)
```

### Quality gates (all green)

- `npx vitest run` — **17 tests pass** (2 files: rng, descriptive+sampling).
- `npm run build` — **succeeds, no warnings** (0 hydration warnings; the earlier
  `markdown.remarkPlugins` deprecation was resolved, see Deviations).
- `npm run preview` + browser check — the demo sim **hydrates and works**:
  first preset active on load, controls populated, seeded histogram renders via
  Observable Plot, preset buttons toggle, the dynamic sentence recomputes SE vs
  σ/√n. Verified in a real browser (Chrome MCP) against `client:load`, then
  reverted to `client:visible` (see Verification note).

### Exact versions installed (pinned, no `^`/`~`)

| Package | Version |
|---|---|
| astro | 7.0.6 |
| @astrojs/mdx | 7.0.2 |
| @astrojs/svelte | 9.0.1 |
| @astrojs/sitemap | 3.7.3 |
| svelte | 5.56.4 |
| @observablehq/plot | 0.6.17 |
| papaparse | 5.5.4 |
| rehype-katex | 7.0.1 |
| remark-math | 6.0.0 |
| katex | 0.17.0 |
| vitest | 4.1.10 |
| @types/papaparse | 5.5.2 |

Node: v22.23.1 · npm: 10.9.8. `@astrojs/markdown-remark@7.2.1` is a transitive
dep of Astro (used for the `unified()` processor import — not separately pinned).

### What was built

- **Config:** `astro.config.mjs` (integrations: mdx, svelte, sitemap; KaTeX via
  the `unified()` markdown processor; `site` is a **placeholder** —
  `https://methodlab.example.com` — MUST be changed before deploy).
  `tsconfig.json`, `vitest.config.ts`, `svelte.config.js`, `.gitignore`.
- **Content collection** `modules` — `src/content.config.ts`, zod schema:
  `title, slug, description(≤160), difficulty(1–4), tags[], sim, column_roles?
  , status(draft|live), updated(date), wikipedia{title,url,revision_url},
  search_phrase`.
- **Lib:** `src/lib/rng.ts` (mulberry32, randNormal via Box-Muller on the seeded
  stream, randInt, sample, nextSeed for re-roll); `src/lib/stats/descriptive.ts`
  (mean, sd n−1, se, histogram binning); `src/lib/stats/sampling.ts` (pure
  `generate(params, seed)` model layer for the demo sim).
- **Core components:** `WikiExcerpt.astro` (quoted excerpt + attribution footer:
  article link, revision permalink, CC BY-SA 4.0; shows a styled "Wikipedia
  excerpt pending" placeholder when no excerpt is supplied — never fabricated),
  `SimPanel.svelte` (declarative param schema + named presets, first preset
  active on load, sliders/selects, seed control with Re-roll + Lock seed,
  Download plot SVG + Download data CSV, chart snippet, emits params+seed),
  `DataUpload.svelte` (file → Papaparse with `worker:true` above ~1 MB → column
  mapping to module roles → validation of types/min-rows/missingness → emits
  mapped data; privacy banner always shown), `ReadingList.astro` (citation
  entries with distinct "why" line; TODO-placeholder style when "why" empty),
  `DynamicSentence.svelte` (interpolates `{key}` from live sim values).
- **Layouts / pages:** `BaseLayout.astro`, `ModuleLayout.astro` (H1 = search
  phrase, meta description, difficulty/tags badges, updated date), `index.astro`
  (lists modules from the collection), `pages/modules/[slug].astro` (renders MDX
  via `render()`), sitemap auto-generated.
- **Demo module:** `src/content/modules/sampling-distributions.mdx` — full
  frontmatter, three-part anatomy (What is it / Play / Readings) with all
  educational prose as TODO placeholders. Wired sim
  `src/components/sims/SamplingDistSim.svelte` (normal/uniform/skewed population
  select, n + samples controls, 2 presets, seeded histogram of sample means via
  Observable Plot, one DynamicSentence comparing empirical SE to σ/√n).
- **Tests:** `tests/rng.test.ts` (determinism, range, normal mean/sd convergence
  at n=100k, randInt range, sample distinctness, sampling-model reproducibility &
  empirical SE ≈ σ/√n), `tests/descriptive.test.ts` (fixed-array mean/sd/se,
  histogram invariants).

### Stubbed / TODO (intentional for Phase 0)

- All educational prose is a placeholder: `<!-- TODO(berke) -->` in `.astro`,
  and `{/* TODO(berke) */}` in MDX (HTML comments break the MDX parser — this is
  the correct equivalent). Placeholders in: the demo module (excerpt framing,
  Play orientation, upload instructions, readings), homepage intro, footer.
- `WikiExcerpt` renders the visible "Wikipedia excerpt pending" placeholder — no
  quote fabricated. The demo module's `wikipedia.revision_url` points at the
  article **history** page as a placeholder; replace with the exact `&oldid=…`
  permalink when the verbatim excerpt is pasted.
- `ReadingList` in the demo has one clearly-placeholder entry ("Reference
  pending") to exercise the empty-"why" rendering — **not** a real citation.
- `DataUpload` is rendered under "With your data" to prove it mounts/validates;
  wiring uploaded values back into the simulation is Phase 1 work.
- `public/data/` created but empty (no bundled datasets until Module 2).
- No About/portfolio page, OG images, or structured data yet (Phase 4).

### Deviations from the prompt (with reasons)

1. **Astro 7, not v5.** The prompt said "Astro v5"; the ROADMAP says "latest
   v5+". Latest stable is 7.0.6, and the current `@astrojs/mdx`/`@astrojs/svelte`
   releases target it — pinning v5 against latest integrations risks peer
   conflicts. Chose the latest coherent set. All hard constraints (static output,
   pinned versions, no AI text, seeded PRNG) are unaffected.
2. **KaTeX plugins via `markdown.processor: unified({...})`.** Astro 7 deprecated
   `markdown.remarkPlugins`/`rehypePlugins`. Using the new `unified()` processor
   from `@astrojs/markdown-remark` keeps the build warning-free; MDX inherits the
   plugins via `extendMarkdownConfig`, so build-time math still renders.
3. **MDX TODO placeholders use `{/* … */}`** instead of HTML comments, because
   `<!-- -->` is invalid in MDX and breaks the parse. Same intent, correct syntax.
4. **`katex@0.17.0`** (latest) rather than the 0.16 line — `rehype-katex@7`
   depends on it and self-hosted KaTeX fonts/CSS are emitted into `dist/_astro/`
   (no external CDN).

### Notes to review

- **Bundle size:** the sim island chunk is ~259 KB raw (mostly Observable Plot /
  D3). It is **lazy-loaded** via `client:visible`, so initial page JS stays small
  (~39 KB Astro runtime + tiny Svelte client) — the perf budget is about
  before-interaction JS, which is met. If total transfer becomes a concern in
  Phase 1, consider a lighter chart path for simple histograms.
- **Verification note:** `client:visible` cannot hydrate in a background
  (visibility: hidden) automation tab because its IntersectionObserver never
  fires. The sim was verified by temporarily switching to `client:load`,
  confirming full behavior in a visible browser, then reverting to
  `client:visible`. The committed source uses `client:visible`.
- `.claude/launch.json` + `.claude/dev.sh` are local preview helpers (contain a
  machine-specific absolute path) and are gitignored.
- Repo is `git init`-ed on branch `main` with **no commits** (as instructed).

## 2026-07-09 — orchestrator notes (Phase 1 close-out)
- Restored missing `import { onMount } from 'svelte'` in SimPanel.svelte (lost when the Phase 1 agent session was cut off mid-edit); build green again.
- Browser-verified the built site: SSR state now matches the active first preset (n = 12 everywhere); preset switching, re-roll, and reveal toggle all reactive. Statistically spot-checked: SE(normal, n=12) = 0.289 = 1/√12; SE(Exp(1), n=4) = 0.500.
- Environment gotcha for future verification: the Claude preview tab has a zero-height viewport, so `client:visible` islands never hydrate there naturally. Workaround: import `/_astro/client.svelte.*.js` renderer + component chunk via preview_eval and mount onto the astro-island manually, then drive the DOM.
- `.claude/launch.json` (project root, some_nlp) now runs `node .../astro/bin/astro.mjs preview --port 4321` — serves the BUILT site; rebuild before verifying. The stale studio-deck launch entry was removed (it was causing unrelated servers to start).
- Module 1 status flipped to live.
