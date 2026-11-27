# 🎬 Blindcut

**Subconscious, game-like movie & TV discovery engine** — designed to break recommendation filter bubbles without asking *"What genre do you like?"*

Blindcut captures **implicit behavioral telemetry** across four interactive modalities (tactile visual textures, micro-games including a frustration/patience test, 2.8-second gut reflex pairs, and surreal open-ended prompts), infers a **probabilistic latent mood distribution**, and surfaces three distinct strategic recommendations with exact game-theoretic explanations.

---

## Mathematical Formulation

### 1. Precision-Weighted Bayesian Mood Inference (Drift-Diffusion Latency + Shannon Entropy)
Each session starts with a weak circadian Gaussian prior $\mathcal{N}(\boldsymbol{\mu}_0, \operatorname{diag}(\boldsymbol{\sigma}_0^2))$ over 8 psychometric-cinematic axes $\mathbf{z} \in [-1, 1]^8$. Each interaction $k$ yields observation $y_{k,j}$ whose observation noise scales with response latency $t_k$ and hesitation edits $c_k$:

$$\sigma_k^2 = \sigma_{\text{base}}^2 \left(1 + \beta_t \max\!\left(0, \ln\frac{t_k}{t_{\text{ref}}}\right) + \beta_c c_k\right), \qquad \tau_k = \frac{w_k}{\sigma_k^2}$$

Posterior mean, conflict-inflated variance (when multiple signals on the same axis contradict), and differential **Shannon entropy** are computed in closed form:

$$\Lambda_j = \sigma_{0,j}^{-2} + \sum_{k \in \mathcal{O}_j} \tau_k, \qquad \mu_{\text{post},j} = \frac{\sigma_{0,j}^{-2}\mu_{0,j} + \sum_{k \in \mathcal{O}_j} \tau_k y_{k,j}}{\Lambda_j}$$

$$\sigma_{\text{post},j}^2 = \Lambda_j^{-1} + \lambda_{\text{conflict}} s_j^2, \qquad H_j = \frac{1}{2}\ln\!\left(2\pi e\,\sigma_{\text{post},j}^2\right)$$

### 2. Covariance-Aware Mahalanobis + 384D Spherical Cosine Fusion
Each catalog title is enriched offline via TMDB metadata, Pillow poster photometry (dominant palette, Rec. 709 luminance, warmth), and multilingual 384D embeddings (`paraphrase-multilingual-MiniLM-L12-v2`). Fit combines **precision-weighted Mahalanobis distance** (tight on high-confidence axes, relaxed on uncertain/conflicted axes) with 384D cosine similarity:

$$d_M(\mathbf{x}_i, \boldsymbol{\mu}_{\text{post}}) = \sqrt{\sum_{j=1}^{8} \frac{(x_{i,j} - \mu_{\text{post},j})^2}{\sigma_{\text{post},j}^2 + \epsilon}}, \qquad S_{\text{psych}}(i) = \exp\!\left(-\frac{d_M^2}{2\kappa}\right)$$

### 3. Popularity Debiasing (IPS) & 3-Window Diversity (MMR)
- **Core Match:** Maximizes fused Mahalanobis-cosine relevance.
- **Blindspot (Wildcard):** Maximizes latent psychometric fit while rewarding cross-genre surprise (`1 - Jaccard(genres)`) and MMR diversity.
- **Hidden Gem:** Applies **Inverse Propensity Scoring** $\left(\frac{1}{\ln(e + \text{pop}_i)}\right)^{\gamma}$ with MMR redundancy penalty to surface overlooked high-fit titles.
- **Counter-Mood:** Softly reflects emotional/tension/light axes for cathartic escape.

### 4. Shapley-Style Additive Signal Attribution (XAI)
Every recommendation computes each user interaction $k$'s exact precision-weighted marginal contribution $\phi_k(i)$ to final alignment:

$$\phi_k(i) = \sum_{j} \frac{\tau_k}{\Lambda_j}\, y_{k,j}\, x_{i,j}$$

### 5. Group Recommender Engine (Pareto Frontier + Rawlsian Maximin & Nash Social Welfare + 2D SVD)
For friend rooms ($|G| \ge 2$), naive averaging fails on polarized tastes. Blindcut filters strictly dominated candidates via the **Pareto-efficient frontier** $\mathcal{P}(M)$, then optimizes a hybrid **Rawlsian Least Misery + Nash Social Welfare** objective with MMR diversity:

$$U_{\text{group}}(m) = \alpha \min_{u \in G} s_u(m) + (1 - \alpha)\left(\prod_{u \in G} \max(\epsilon, s_u(m))\right)^{1/|G|}$$

Finally, centered **Singular Value Decomposition (SVD)** projects all friends and bridge titles into a shared 2D latent mood map before a secret 👍/👎/**Super Veto** ballot resolves the winner.

---

## Architecture Overview
- **Frontend:** Next.js 15 (App Router), TypeScript, TailwindCSS v4, Vitest
- **Backend & Engine:** Python 3.12, FastAPI, NumPy, FastEmbed (ONNX 384D), Pillow, Pytest
- **Database & Vector Search:** Supabase PostgreSQL 17 + `pgvector` HNSW

## Setup (Local)
1. Copy `backend/.env.example` → `backend/.env` and `frontend/.env.example` → `frontend/.env.local`.
2. Apply database schema:
   ```bash
   psql "$DATABASE_URL" -f supabase/migrations/001_init.sql
   ```
3. Populate the catalog & prompt pool (TMDB → poster photometry → 384D embeddings + 56 interactive prompts):
   ```bash
   cd backend && uv sync
   uv run python -m pipeline.ingest --movies 240 --tv 80
   uv run python -m pipeline.seed_prompts
   ```
4. Run the backend (FastAPI on `http://localhost:8000`):
   ```bash
   cd backend && uv run uvicorn app.main:app --reload
   ```
5. Run the frontend (Next.js on `http://localhost:3000`):
   ```bash
   cd frontend && pnpm install && pnpm dev
   ```

## Tests
```bash
cd backend && uv run ruff check . && uv run pytest -v
cd frontend && pnpm lint && pnpm test && pnpm build
```
