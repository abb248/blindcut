# 🎬 Blindcut

**Subconscious, game-like movie & TV discovery engine** — solo or with a group of friends who cannot agree on what to watch.

Instead of asking *"What genre do you like?"* and trapping you in your past watch history, Blindcut reads **implicit behavioral signals** (visual texture choices, 3-second micro-games, rapid reflex pairs, open-ended semantic anchors, decision latency, and time of day) to uncover what your mood actually craves right now.

## Architecture Overview
- **Frontend:** Next.js (App Router), TypeScript, TailwindCSS, Vitest
- **Backend & Engine:** Python 3.12, FastAPI, NumPy, `sentence-transformers`, Pillow, Pytest
- **Database & Realtime:** Supabase (PostgreSQL 17 + `pgvector` HNSW + Realtime rooms)
- **Catalog Source:** TMDB API (offline multimodal enrichment + watch providers)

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
cd backend && uv run pytest -v
cd frontend && pnpm test
```
