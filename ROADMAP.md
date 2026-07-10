# MethodLab — Roadmap

Working name: **MethodLab** (renameable any time before launch).
Interactive psychometrics/statistics-learning platform + PhD portfolio site.

## Locked decisions (2026-07-08)

| Decision | Choice |
|---|---|
| Page format | Simple 3-part: Wikipedia excerpt (quoted, attributed) + interactive simulation + curated article list |
| Text policy | **No AI-generated explanatory text.** Allowed: UI labels, axis titles, upload instructions, templated dynamic sentences computed from simulation state. Educational prose = verbatim Wikipedia quotes (CC BY-SA 4.0, attributed with revision permalink) or text Berke writes himself. Marked `<!-- TODO(berke) -->` placeholders where his commentary would fit. |
| v1 modules | 1. Sampling distributions & standard error · 2. Reliability & the ICC · 3. AR(1) daily-diary simulation (the psychometrics niche flagship) |
| Hosting | Decided later. Build must stay 100% static (no backend, no DB, no auth) so GitHub Pages and Cloudflare Pages both remain open. Zero recurring cost. |
| Privacy | Uploaded data is parsed client-side (Papaparse) and never leaves the visitor's browser. Stated on every upload UI. |
| Stack | Astro v5 + MDX content, Svelte islands for sims, KaTeX (build-time), Observable Plot charts, seeded PRNG (mulberry32 — never Math.random), Papaparse, Vitest. Plain CSS with design tokens. Pinned dependency versions. |

## Design principles (Berke, 2026-07-09 — apply to every future decision)

- **Utility is the main point.** The site is a tool. No text or design that tries to capture attention.
- **Plain 2000s/2010s web look**: white background, black serif text, blue underlined links, thin rules. No cards, badges, shadows, rounded corners, animations, hero sections, or taglines.
- **Short texts.** Cut copy to the minimum; when in doubt, remove rather than add.
- **No SEO polish.** No OG images, structured data, or search-phrase-driven headings. Title + meta description is enough.

## Non-negotiables

- Statistical correctness over flash — a wrong simulation on a PhD portfolio is worse than no site.
- Every cited article must be **verified to exist** (DOI or stable link checked) before it ships. No unverified references, ever.
- All computation in the visitor's browser; site works offline once loaded.
- Each module page targets one search phrase (SEO: title + H1 + meta description).

## Module page anatomy (fixed)

1. **What is it** — verbatim Wikipedia excerpt in a quote block, with attribution: article link, revision permalink, CC BY-SA 4.0 notice. Optional `TODO(berke)` block for his own framing.
2. **Play** — simulation: named presets first (land on a preset, never blank controls), free parameter controls, re-roll / lock-seed / download plot / download data, "reveal the generating model" toggle, one auto-updating templated sentence interpreting current state. "With your data" tab: CSV upload → column mapping → same charts, with the privacy banner.
3. **Readings** — curated articles on the method and its application in social sciences. Each entry: full citation, link/DOI, and a one-line "why it's here" written by Berke (placeholder until he writes it). Max ~5 per module.

## SimEngine pattern (every simulation)

- **Model layer** (`src/lib/stats/`): pure functions `generate(params, seed) → data`, `estimate(data) → results`. No DOM. Unit-tested against known/R reference values.
- **Control layer**: declarative parameter schema + named presets; SimPanel renders controls automatically.
- **View layer**: Observable Plot render functions.

## Correctness checklist (every module before it ships)

- [ ] Simulation reproduces textbook results at reference parameters (e.g., ICC matches Shrout & Fleiss values; AR(1) empirical autocorrelation ≈ φ for large n)
- [ ] Same seed + same params → identical output
- [ ] Small-sample instability is visible, not hidden
- [ ] At least one assumption violation is demonstrable in the sim
- [ ] Every reference verified to exist (DOI resolves)
- [ ] Wikipedia excerpt is verbatim, attributed, with revision permalink

## Phases

| Phase | Contents | Exit criterion | Status |
|---|---|---|---|
| 0. Scaffold | Astro+MDX+Svelte+KaTeX project, design tokens, core components (SimPanel, DataUpload, ReadingList, WikiExcerpt), seeded RNG + stats lib skeleton, Vitest, demo module wiring | `npm run build` produces a working static site with a demo sim | ✅ done 2026-07-08 (Astro 7.0.6, 17 tests green) |
| 1. Module 1 | Sampling distributions & SE — full 3-part page, tests vs reference values | Checklist passes | ✅ done 2026-07-09 (32 tests, checklist verified, browser-verified) |
| 2. Module 2 | Reliability & ICC (+ bundled sample dataset + upload roles) | Checklist passes | ✅ done 2026-07-09 (48 tests, Shrout & Fleiss fixture exact, browser-verified) |
| 3. Module 3 | AR(1) diary simulation | Checklist passes | ✅ done 2026-07-09 (67 tests, bias matches theory, browser-verified) |
| 4. Wrap | Homepage + About skeleton (placeholders for Berke's text), plain-web redesign per design principles, DEPLOY.md + GitHub Actions workflow. ~~OG images, structured data, Lighthouse ceremony~~ (dropped: no-SEO principle) | Deploy-ready; hosting choice + deploy need Berke | ✅ build tasks done 2026-07-10; deploy pending Berke |

## v2 phases (approved by Berke 2026-07-10; design principles apply)

| Phase | Module | Sketch | Status |
|---|---|---|---|
| 5 | VAR(1) — cross-lagged dynamics | Bivariate/trivariate VAR: inertia + spillover coefficients, stationarity, small-T bias; extends AR(1) | ✅ done 2026-07-10 (94 tests, Lyapunov-anchored, browser-verified) |
| 6 | p-values | Distribution of p under H0/H1, optional stopping inflation | ✅ done 2026-07-10 (116 tests; smartypants disabled site-wide for verbatim excerpts) |
| 7 | Bayesian updating | Prior × likelihood → posterior (conjugate cases), prior-sensitivity | ✅ done 2026-07-10 (146 tests, R-anchored quantiles; orchestrator trimmed 2 prose blocks to captions) |
| 8 | Network models (psychometrics) | Gaussian graphical model / partial-correlation network, edge instability at small n | ✅ done 2026-07-10 (170 tests; orchestrator trimmed caption) |
| 9 | EFA | k-factor generator, scree/parallel analysis, loadings + rotation | ⏳ in progress (Sonnet 5, 2026-07-10) |
| 10 | CFA — one-factor model | Fit a one-factor CFA to a correlation matrix; χ², df, RMSEA; misspecification demo (fit a true 2-factor structure with 1 factor) | ⏳ in progress (Sonnet 5, 2026-07-10) |
| 11 | Central limit theorem | Rate of convergence to normality (skewness/kurtosis of the sampling distribution vs closed-form γ₁/√n, γ₂/n) across a wide shape gallery incl. bimodal/heavy-tailed; distinct from Module 1's SE focus | ⏳ in progress (Sonnet 5, 2026-07-10) |

## Build process

Master session (this one) orchestrates; each phase todo is delegated to Sonnet/Opus subagents with self-contained prompts. Master reviews output against the checklists before marking a phase done.

## Backlog (ideas land here, not in the build)

Power analysis · OLS regression · CFA one-factor · IRT 1PL/2PL curves · Measurement invariance · Multilevel growth · VAR/network of affect · DSEM intuition · Missing data MCAR/MAR/MNAR · p-values under optional stopping
