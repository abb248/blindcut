# 🎬 Blindcut

[![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=next.js)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/Supabase-pgvector%20HNSW-3ECF8E?logo=supabase)](https://supabase.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript)](https://www.typescriptlang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](./LICENSE)

**Subconscious, game-like movie & TV discovery engine** — for solo nights and friend groups who cannot agree on what to watch.

Instead of asking *"What genre do you like?"* and trapping viewers in historical filter bubbles, Blindcut captures **implicit behavioral signals** across four interactive modalities (tactile visual textures, 6 playable micro-games including a `%99` patience test, 2.8-second gut reflex pairs, and surreal open-ended prompts), infers a **probabilistic latent mood distribution**, and recommends titles with game-theoretic explanations.

---

## Key Features
- **3 Pacing Modes:** Quick Cut (`6` prompts · ~1–2 min), Standard Cut (`10` · ~3 min), Deep Cut (`15` · ~5 min) with anti-repeat `Session Composer` over a 56-prompt database pool.
- **6 Playable Micro-Games:** `patience_99` (frustration/slow-burn test), `balloon_risk`, `pulse_tempo`, `dodge_confront`, `dark_lantern`, and `chaos_symmetry` + reactive ambient backdrop.
- **3 Strategic Windows + Counter-Mood:** *Core Match*, *Blindspot (Wildcard)*, *Hidden Gem*, and 1-click *Counter-Mood Therapy*.
- **Blind Ticket Mode (Kör Bilet):** Hides title & poster behind sensory clues (runtime, 4-color extracted palette, lighting cue, Shapley clue) until you tear the ticket open.
- **Multiplayer Friend Rooms (`/room`):** 4-character lobby code, parallel scanning, **Pareto + Rawlsian Least Misery + Nash Social Welfare** bridge selection, **2D SVD Vibe Map**, and **Secret Veto** ballot.
- **Shareable Mood Card:** Client-side `1080×1350` HTML5 Canvas PNG export with 8-axis radar polygon, palette swatches, and spoiler-free toggle.
- **Practical Filters & Live Calibration:** Runtime, media type, and TR streaming provider (`watch_providers_tr`) filtering + collective mood pulse + Bayesian Beta-Bernoulli prompt weight calibration.

---

## System Architecture

```text
┌─────────────────────────────┐   offline/batch   ┌────────────────────────────────────┐
│  TMDB API + Poster Images   │ ────────────────▶ │  Python Enrichment Pipeline        │
└─────────────────────────────┘                   │  • Pillow Rec.709 color photometry │
                                                  │  • FastEmbed 384D multilingual     │
                                                  │  • 8-axis zero-shot projection     │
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

## Mathematical Formulation

### 1. Precision-Weighted Bayesian Mood Inference (Drift-Diffusion Latency + Shannon Entropy)
Each session starts with a circadian Gaussian prior $\mathcal{N}(\boldsymbol{\mu}_0, \operatorname{diag}(\boldsymbol{\sigma}_0^2))$ over 8 psychometric-cinematic axes $\mathbf{z} \in [-1, 1]^8$. Each interaction $k$ yields observation $y_{k,j}$ whose noise variance scales with response latency $t_k$ and hesitation edits $c_k$:

$$\sigma_k^2 = \sigma_{\text{base}}^2 \left(1 + \beta_t \max\!\left(0, \ln\frac{t_k}{t_{\text{ref}}}\right) + \beta_c c_k\right), \qquad \tau_k = \frac{w_k}{\sigma_k^2}$$

Posterior mean, within-axis conflict-inflated variance, and differential **Shannon entropy** are computed in closed form:

$$\Lambda_j = \sigma_{0,j}^{-2} + \sum_{k \in \mathcal{O}_j} \tau_k, \qquad \mu_{\text{post},j} = \frac{\sigma_{0,j}^{-2}\mu_{0,j} + \sum_{k \in \mathcal{O}_j} \tau_k y_{k,j}}{\Lambda_j}$$

$$\sigma_{\text{post},j}^2 = \Lambda_j^{-1} + \lambda_{\text{conflict}} s_j^2, \qquad H_j = \frac{1}{2}\ln\!\left(2\pi e\,\sigma_{\text{post},j}^2\right)$$

### 2. Covariance-Aware Mahalanobis + 384D Spherical Cosine Fusion
Each catalog title is represented by an 8D multimodal vibe vector and an L2-normalized 384D embedding (`paraphrase-multilingual-MiniLM-L12-v2`). Fit fuses **precision-weighted Mahalanobis distance** (strict on high-confidence axes, relaxed on conflicted/uncertain axes) with 384D cosine similarity:

$$d_M(\mathbf{x}_i, \boldsymbol{\mu}_{\text{post}}) = \sqrt{\sum_{j=1}^{8} \frac{(x_{i,j} - \mu_{\text{post},j})^2}{\sigma_{\text{post},j}^2 + \epsilon}}, \qquad S_{\text{psych}}(i) = \exp\!\left(-\frac{d_M^2}{2\kappa}\right)$$

### 3. Popularity Debiasing (IPS) & 3-Window Diversity (MMR)
- **Core Match:** Maximizes fused Mahalanobis-cosine relevance.
- **Blindspot (Wildcard):** Maximizes latent psychometric fit while rewarding cross-genre surprise (`1 - Jaccard(genres)`) and MMR diversity.
- **Hidden Gem:** Applies **Inverse Propensity Scoring** $\left(\frac{1}{\ln(e + \text{pop}_i)}\right)^{\gamma}$ with MMR redundancy penalty.
- **Counter-Mood:** Softly reflects emotional/tension/light axes for cathartic escape.

### 4. Shapley-Style Additive Signal Attribution (XAI)
Every recommendation attributes exact precision-weighted marginal contributions $\phi_k(i)$ per user signal $k$:

$$\phi_k(i) = \sum_{j} \frac{\tau_k}{\Lambda_j}\, y_{k,j}\, x_{i,j}$$

### 5. Group Recommender Engine (Pareto Frontier + Rawlsian Maximin & Nash Social Welfare + 2D SVD)
For friend rooms ($|G| \ge 2$), strictly dominated candidates are pruned via the **Pareto-efficient frontier** $\mathcal{P}(M)$, then ranked by a hybrid **Rawlsian Least Misery + Nash Social Welfare** objective:

$$U_{\text{group}}(m) = \alpha \min_{u \in G} s_u(m) + (1 - \alpha)\left(\prod_{u \in G} \max(\epsilon, s_u(m))\right)^{1/|G|}$$

Centered **Singular Value Decomposition (SVD)** projects friends and bridge candidates into a shared 2D latent mood map before a secret 👍/👎/**Super Veto** ballot resolves the winner.

### 6. Bayesian Beta-Bernoulli & Thompson Sampling Weight Calibration
User feedback (`hit` / `miss` / `already_watched_*`) updates a conjugate $\text{Beta}(\alpha_p, \beta_p)$ reliability distribution per prompt $p$, smoothly calibrating prompt weights $w_p \in [0.40, 1.80]$.

---

## Local Development

1. Copy environment templates:
   ```bash
   cp backend/.env.example backend/.env
   cp frontend/.env.example frontend/.env.local
   ```
2. Apply Supabase schema & RLS migrations:
   ```bash
   psql "$DATABASE_URL" -f supabase/migrations/001_init.sql
   psql "$DATABASE_URL" -f supabase/migrations/002_rls_security.sql
   ```
3. Ingest catalog & seed 56 interactive prompts:
   ```bash
   cd backend && uv sync
   uv run python -m pipeline.ingest --movies 240 --tv 80
   uv run python -m pipeline.seed_prompts
   ```
4. Start backend (`http://localhost:8000`) and frontend (`http://localhost:3000`):
   ```bash
   cd backend && uv run uvicorn app.main:app --reload
   cd frontend && pnpm install && pnpm dev
   ```

## Automated Verification
```bash
cd backend && uv run ruff check . && uv run pytest -v   # 21 mathematical & API tests
cd frontend && pnpm lint && pnpm test && pnpm build     # TypeScript + 7 Vitest + Next.js build
```

## Production Deployment
- **Database:** Supabase PostgreSQL 17 with `001_init.sql` + `002_rls_security.sql`.
- **Backend:** Deploy `backend/Dockerfile` to Render (`render.yaml`) or Railway; set `DATABASE_URL`, `TMDB_READ_ACCESS_TOKEN`, `FRONTEND_ORIGIN`.
- **Frontend:** Import `frontend/` into Vercel (`frontend/vercel.json`); set `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`.
