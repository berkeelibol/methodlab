# Deploying MethodLab

The site is fully static (`npm run build` → `dist/`). Two free options; both auto-deploy on every push once set up. **The site URL and base path are handled automatically** — `astro.config.mjs` reads `SITE_URL`/`BASE_PATH` from the environment, and the GitHub workflow fills them from the repo context. No manual config edits needed.

## Option A — GitHub Pages (current setup)

1. Create a **public** GitHub repo named `methodlab` (any name works; the workflow adapts).
2. Add it as a remote and push:
   ```
   git remote add origin https://github.com/<username>/methodlab.git
   git push -u origin main
   ```
3. In the repo on github.com: **Settings → Pages → Source: GitHub Actions**.
4. The workflow (`.github/workflows/deploy.yml`) builds and deploys automatically. Live at `https://<username>.github.io/methodlab/` in ~2 minutes.
5. Collaborate: **Settings → Collaborators → Add people**.

Edge case: if you name the repo `<username>.github.io`, the site serves at the domain root — set `BASE_PATH: /` in the workflow's `env:` block.

## Option B — Cloudflare Pages (root URL, no base path)

1. Push the repo to GitHub or GitLab (private is fine).
2. Cloudflare dashboard → Workers & Pages → Create → Pages → connect the repo.
3. Framework preset: Astro. Build command `npm run build`, output `dist`. Set env var `NODE_VERSION=22`. Leave `BASE_PATH` unset (serves at root).
4. Every push deploys; PRs get preview URLs. Live at `https://methodlab.pages.dev`.

Switching from Pages to Cloudflare later needs no code changes — just connect the repo.

## Custom domain (optional, later)

Only paid item (~$10/yr). Attach in the host's dashboard; then set `SITE_URL` to the domain and `BASE_PATH` to `/`.
