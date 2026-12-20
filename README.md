# 🎬 Blindcut

[![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=next.js)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/Supabase-pgvector%20HNSW-3ECF8E?logo=supabase)](https://supabase.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript)](https://www.typescriptlang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](./LICENSE)

**Subconscious, game-like movie & TV discovery engine** — for solo nights and friend groups who cannot agree on what to watch.

Instead of asking *"What genre do you like?"* and trapping viewers in historical filter bubbles, Blindcut captures **implicit behavioral signals** across four interactive modalities (tactile atmospheric scenes, a live WebAudio BPM pulse dial plus arcade decision engines, Shifted-Wald instinct pairs, and open-ended prompts), infers a **probabilistic latent mood distribution**, and recommends titles with game-theoretic explanations.

---

## Key Features
- **3 Pacing Modes:** Quick Cut (`10` prompts · ~2 min), Standard Cut (`16` · ~3–4 min), Deep Cut (`22` · ~5 min) with D-optimal anti-repeat `Session Composer` over a **72-prompt English pool**.
- **Studio-Grade Interactive Games:** Active **Pulse-Tempo V2** (6-tap Kuramoto coherence + 42–148 BPM WebAudio lookahead dial + live sonic texture selection) alongside arcade engines (`Flappy-Choice` & `Drift-Choice` with `ArcadeReadyGate`, Gate 0 calibration, and zero-death soft-bounce).
- **4 Strategic Windows:** *Core Match*, *Subconscious Wildcard (Blindspot)*, *Hidden Gem*, and 1-click *Counter-Mood Therapy*.
- **In-App Trailer & Instant Refinement:** Privacy-enhanced YouTube trailer modal (`TrailerModal`, lazy-mounted), *"Spot On"* / *"Watched, Loved It"* / *"Not My Vibe"* reason chips with instant card swap & Undo snackbar.
- **Blind Ticket Mode:** Hides title & poster behind sensory clues (runtime, extracted color palette, lighting cue, mood clue) until you tear the ticket open.
- **Multiplayer Friend Rooms (`/room`):** 4-character lobby code, parallel scanning, **Pareto + Rawlsian Least Misery + Nash Social Welfare** bridge selection, **2D SVD Vibe Map**, and **Secret Veto** ballot.
- **Shareable Mood Card:** Client-side `1080×1350` HTML5 Canvas PNG export with smooth `tanh`-scaled 8-axis radar polygon, palette swatches, spoiler-free Blind Ticket toggle, and zero technical jargon.
- **Practical Filters & Live Calibration:** Runtime, media type, and streaming provider filtering + collective mood pulse + safeguarded Bayesian Beta-Bernoulli prompt weight calibration.

---

## System Architecture

```text
┌─────────────────────────────┐   offline/batch   ┌────────────────────────────────────┐
│  TMDB API + Poster Images   │ ────────────────▶ │  Python Enrichment Pipeline        │
└─────────────────────────────┘                   │  • Pillow Rec.709 color photometry │
                                                  │  • FastEmbed 384D multilingual     │
                                                  │  • 8-axis semantic projection       │
                                                  └─────────────────┬──────────────────┘
                                                                    ▼
┌─────────────────────────────┐    REST JSON      ┌────────────────────────────────────┐
│  Next.js 15 + TypeScript    │ ◀───────────────▶ │  FastAPI Inference & Room Engine   │
│  • 4 interactive modalities │                   │  • Bayesian Drift-Diffusion + H(z) │
│  • 6 micro-games & telemetry│                   │  • Mahalanobis + 384D Cosine       │
│  • 2D SVD Map + Canvas PNG  │                   │  • IPS/MMR + Shapley XAI           │
└─────────────────────────────┘                   │  • Pareto + Nash/Least Misery      │
                                                  └─────────────────┬──────────────────┘
                                                                    ▼
                                                  ┌────────────────────────────────────┐
                                                  │  Supabase PostgreSQL 17 + pgvector │
                                                  │  • HNSW cosine index + RLS enabled │
                                                  └────────────────────────────────────┘
```

---

## Mathematical Formulation (Algorithm v2)

### 1. Isotropic Semantic Manifold & Blom Rank-Gaussian Calibration
Catalog titles ($N \approx 1{,}400+$ narrative movies & TV series filtered against concerts, shorts, OVAs, and unvetted documentaries) are encoded via two-stream multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, **100% local ONNX inference**) and projected through **All-but-the-Top ($k=2$)** isotropy removal to eliminate cone collapse:

$$\tilde{\mathbf{e}}_i = \frac{(I_{384} - U_2 U_2^\top)(\mathbf{e}_i - \boldsymbol{\mu}_{\text{cat}})}{\|(I_{384} - U_2 U_2^\top)(\mathbf{e}_i - \boldsymbol{\mu}_{\text{cat}})\|_2} \in \mathbb{S}^{383}$$

Bilingual multi-prototype axes (4 EN + 4 TR sentences per pole) are fused with sRGB-linearized **OKLab** poster photometry (`atmosphere_light`) and media-stratified log-runtime (`patience_pacing`), then mapped through **Marginal Blom Rank-Gaussianization** into an exact $\mathcal{N}(0, 1)^8$ coordinate space with a 376D orthogonal complement $P_V^\perp = I_{384} - Q_V Q_V^\top$ for zero double-counting.

### 2. Multivariate 4PL Expected-Fisher IRT Inference & Skill-Invariant Telemetry
Starting from a catalog-correlated Gaussian prior $\mathcal{N}(\boldsymbol{\mu}_0(h), \Sigma_0)$ with $\Sigma_0 = 0.65 R_{\text{cat}} + 0.35 I_8$, raw interactions are pre-frozen once into immutable `DecodedObservation` tuples (Shifted-Wald reading-time reliability, $\varepsilon^2$-canceling arcade PD trajectory decoding, dual-anchor Kuramoto tempo coherence, and 3-stage length-stratified English Cloze free-text calibration with OOD/negation/FWER gates). A 4-step damped **Expected-Fisher (Gauss-Newton) IRLS** solver combines `binary_4pl`, `multinomial_4pl`, and Student-$t$ ($\nu=4$) likelihoods, outputting a proper SPD posterior $(\boldsymbol{\mu}_u, \Sigma_u)$ and matching users against **12 Balanced Spherical $k$-Means** prototypes (plus a Wald-gated liminal archetype).

### 3. Full-Catalog Log Bayes Factor, Strictly-PD Composite DPP & 4-Window Selection
All eligible titles are scored in `< 1 ms` in RAM using a damped **Log Bayes Factor** (canceling 8D inner-ball hubness) fused additively with 376D CSLS-centered orthogonal text nuance and language-aware Empirical Bayes LCB quality $\tilde{Q}(i)$:

$$U_{\text{core}}(i \mid u) = \frac{1}{8}\left[-\frac{1}{2}(\mathbf{z}_i - \boldsymbol{\mu}_u)^\top (\Sigma_u + 0.25 I_8)^{-1}(\mathbf{z}_i - \boldsymbol{\mu}_u) + \frac{\lambda_{\text{hub}}}{2}\tilde{\mathbf{z}}_i^\top (\Sigma_0 + 0.25 I_8)^{-1}\tilde{\mathbf{z}}_i\right] + \gamma_{\text{sem}} S_{\text{sem}}^\perp(u, i) + 0.14\,\tilde{Q}(i)$$

- **Core Match ($i_1$):** Maximizes $U_{\text{core}}(i \mid u)$.
- **Blindspot ($i_2$):** Cross-genre surprise ($1 - K_{\text{genre}}$) + $O(1)$ Schur-complement **Strictly-PD Composite DPP** diversity gain $\Delta_{\text{DPP}}(i \mid A)$.
- **Hidden Gem ($i_3$):** Log-Exposure Band-Pass centered at $\ln 1200$ rewarding positive OLS quality residuals + DPP diversity.
- **Counter-Mood ($i_4$):** Two-regime reflection (`therapeutic_relief` vs `energizing_contrast`) enforcing $\ge 2$ opposite-sign flipped axes.

### 4. Exact Counterfactual Antithetic Permutation Shapley XAI & LOSO Witness
Every card is explained by running **$P=32$ Antithetic Permutation Shapley** in a single batched `(B, 8, 8)` Expected-Fisher solve over the true shift-invariant Contrastive Margin $M_w(i^* \mid S)$ against top-10 rivals, paired with Leave-One-Signal-Out (LOSO) margin/rank witnesses and 4 hard truthfulness invariants (Causal Gate, Signal–Axis–Film Triple Alignment, Channel Separation, and Epistemic Calibration; abstained text and confounded arcade trials are bitwise Null-Players with $\phi_k \equiv 0$).

### 5. Game-Theoretic Group Consensus & Safeguarded Online Calibration
- **Friend Rooms (`/room`):** Exact full-catalog $|G|\times N$ matrix, robust `[P10, P95]` **Kalai-Smorodinsky** normalization, info-gain weighted **CES / Atkinson Social Welfare** ($\rho = -1.5$), **NSGA-II** non-dominated fronts + Conditional DPP top-5 slate, member-anchored **2D SVD** map, and budgeted secret veto ballot.
- **Online Calibration:** Safeguarded Shapley-weighted $\text{Beta}(10, 10)$ updates ($\eta_p \le 0.35$, decay `0.995`, $w_p \in [0.65, 1.35]$).

---

## Local Development

1. Copy environment templates:
   ```bash
   cp backend/.env.example backend/.env
   cp frontend/.env.example frontend/.env.local
   ```
2. Apply Supabase schema, RLS, and v2 catalog migrations:
   ```bash
   psql "$DATABASE_URL" -f supabase/migrations/001_init.sql
   psql "$DATABASE_URL" -f supabase/migrations/002_rls_security.sql
   psql "$DATABASE_URL" -f supabase/migrations/003_v2_catalog_trailers.sql
   ```
3. Ingest clean narrative catalog & seed interactive prompts:
   ```bash
   cd backend && uv sync
   uv run python -m pipeline.ingest --movies 900 --tv 250
   uv run python -m pipeline.seed_prompts
   ```
4. Start backend (`http://localhost:8000`) and frontend (`http://localhost:3000`):
   ```bash
   cd backend && uv run uvicorn app.main:app --reload
   cd frontend && pnpm install && pnpm dev
   ```

## Automated Verification
```bash
cd backend && uv run ruff check . && uv run pytest -v   # 31 tests incl. 7 adversarial CI gates (G1–G7)
cd frontend && npm test -- --run && npx tsc --noEmit && npm run build  # 10 Vitest + TypeScript + Next.js build
```

## Production Deployment
- **Database:** Supabase PostgreSQL 17 with `001_init.sql` + `002_rls_security.sql`.
- **Backend:** Deploy `backend/Dockerfile` to Render (`render.yaml`) or Railway; set `DATABASE_URL`, `TMDB_READ_ACCESS_TOKEN`, `FRONTEND_ORIGIN`.
- **Frontend:** Import `frontend/` into Vercel (`frontend/vercel.json`); set `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`.
