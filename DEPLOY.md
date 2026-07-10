# Deploying MethodLab

The site is fully static (`npm run build` → `dist/`). Two free options; both auto-deploy on every push once set up.

Before either: set `site` in `astro.config.mjs` to the real public URL.

## Option A — GitHub Pages

1. Create a public GitHub repo and push this folder (`git remote add origin … && git push -u origin main`).
2. The workflow at `.github/workflows/deploy.yml` is already included. In the repo: Settings → Pages → Source: **GitHub Actions**.
3. If the repo is NOT named `<username>.github.io`, the site lives under `https://<username>.github.io/<repo>/` — set both `site` and `base: '/<repo>'` in `astro.config.mjs`. A custom domain later removes the base-path need.
4. Push; the workflow builds and deploys.

## Option B — Cloudflare Pages

1. Push the repo to GitHub (private is fine).
2. Cloudflare dashboard → Workers & Pages → Create → Pages → connect the repo.
3. Framework preset: Astro. Build command `npm run build`, output `dist`. Node version: set env var `NODE_VERSION=22`.
4. Every push deploys; PRs get preview URLs. Custom domain attachable for free.

## After deploy

- Verify the three module pages and the simulations work on the public URL.
- Optional: Google Search Console → add property → verify via DNS or HTML file → submit `sitemap-index.xml`.
