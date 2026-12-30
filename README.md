# AlphaConsensus — Multi-Agent Equity Research & Portfolio Engine

**Author:** Nalin

AlphaConsensus is an original multi-agent financial research, debate, and portfolio construction system inspired by BlackRock's **AlphaAgents** paper (`arXiv:2508.11152`). It combines **table-preserving Hybrid RRF RAG**, **fundamental valuation multiples**, an **independent Risk Gate**, **risk-profile-conditioned 3-round structured debate** with a **HOLD deadband**, a **strict Point-in-Time (PIT) backtester** net of transaction costs, and a **Ledoit-Wolf / Black-Litterman cross-market portfolio optimizer** with **USD/INR FX normalization**.

📄 **Reference Paper:** [AlphaAgents: Large Language Model based Multi-Agents for Equity Portfolio Constructions (arXiv:2508.11152)](https://arxiv.org/abs/2508.11152) · Local copy: [docs/AlphaAgents_Paper.pdf](docs/AlphaAgents_Paper.pdf)

## Architecture

```mermaid
flowchart LR
    PDF["Official Filings / Uploaded PDFs"] --> RAG["Layout/Markdown Table RAG (BM25 + Subword TF-IDF RRF + MMR)"]
    MKT["6M Market Data + Multiples + FX"] --> VAL["Valuation Analyst (P/E, P/B, EV/EBITDA, FCF Yield)"]
    MKT --> TECH["Technical Analyst (SMA, EMA, RSI, MACD, BB, ATR)"]
    MKT --> SENT["Sentiment Analyst (Headline Polarity + Reflection)"]
    MKT --> RISK["Independent Risk Gate (Vol, Sharpe, Sortino, VaR, DD Cap)"]
    RAG --> FUND["Fundamental Analyst (Staleness >120d + Grounded UIDs)"]

    FUND --> MOD["Moderator (3-Round Structured Debate)"]
    VAL --> MOD
    TECH --> MOD
    SENT --> MOD

    MOD --> CON["Consensus Engine (HOLD Deadband, Abstention, Risk-Profile Weights)"]
    RISK --> CON
    CON --> PORT["Portfolio Optimizer (FX Norm + Ledoit-Wolf + Black-Litterman)"]
```

## Key Capabilities

- **4 Specialist Analysts + Independent Risk Gate + 2 Meta-Agents ([agents.py](app/agents.py)):**
  - **Fundamental Analyst:** Queries corporate filings (`company_assets/` or uploaded PDFs) using SQLite-cached layout/table-preserving **BM25 + Subword TF-IDF (3–5gram) Reciprocal Rank Fusion + MMR** (with opt-in `bge-small-en-v1.5` dense fusion via `ALPHA_ENABLE_DENSE_RAG=1`). Tracks verified `chunk_uid`s, filing date/currency/unit metadata, and automatically downweights conviction by 20% with a warning when a filing is older than `120` days.
  - **Valuation Analyst:** Scores true fundamental multiples (`Trailing P/E`, `Forward P/E`, `P/B`, `EV/EBITDA`, `FCF Yield`) blended with risk-adjusted return when live data is available, transparently labeling `price_risk_fallback` offline.
  - **Technical Analyst:** Computes `SMA20`, `SMA50`, `EMA20`, `EMA50`, `Bollinger Bands (20, 2σ)`, `ATR(14)`, `RSI(14)`, `MACD`, and trend regime with automatic `₹`/`$` currency formatting.
  - **Sentiment Analyst:** Scores news polarity and emits a headline dispersion/momentum-alignment reflection note.
  - **Independent Risk Gate:** Separates portfolio risk (`Ann. Vol`, `Sharpe`, `Sortino`, `95% Daily VaR`, `Max Drawdown`, `Position Size Cap %`, drawdown breach trigger) from Valuation multiples.
  - **Moderator & 3-Round Structured Debate:** `Opening Thesis` → `Cross-Exam Challenge` → `Final Calibration`, outputting structured `confidence`, `delta_from_prev`, `evidence_ids`, `invalidation_trigger`, committee `agreement_pct`, and dispersion `σ`.
  - **HOLD Deadband & Abstention:** Configurable neutral deadband (default `|score| < 0.15` → `HOLD`), plus explicit abstention flags on severe disagreement, stale low-conviction filings, or Risk-Averse drawdown breaches.
  - **Risk-Profile Conditioning (`arXiv:2508.11152 §2.3`):** Supports `risk_averse` (`conservative`), `risk_neutral` (`balanced`), and `risk_seeking` (`aggressive`) across weights, volatility/drawdown penalties, debate calibration, and Black-Litterman risk aversion `λ`.
- **Table-Aware Hybrid RAG & Prompt-Injection Hardening ([rag.py](app/rag.py)):** Uses `pdfplumber` if installed, otherwise `pypdf` layout-preserving extraction converted to Markdown tables (`| col | col |`). Computes offline `relevance`, `diversity`, `query_coverage`, `grounding`, `faithfulness`, and `citation_uids_verified`. Flags embedded prompt-injection patterns and isolates retrieved excerpts inside `<untrusted_filing_data>` tags.
- **Strict Point-in-Time Backtester ([backtest.py](app/backtest.py)):** Rolling 5-day walk-forward replay using **only** historical OHLCV up to index `t` (explicitly excluding static filings, live news, and current multiples), deducting configurable transaction costs (`15 bps` default), reporting turnover, net Sharpe, max drawdown, `SPY` / `^NSEI` benchmark return, and deterministic bootstrap p-value.
- **Cross-Market Portfolio Optimizer ([portfolio.py](app/portfolio.py)):** Supports `long_only`, `long_short`, and **`black_litterman`** (mapping agent consensus scores into investor views `Q` and uncertainty `Ω`). Automatically FX-normalizes mixed US + NSE baskets via `USDINR=X`, applies analytical **Ledoit-Wolf covariance shrinkage**, and outputs an in-sample ablation equity curve (`Multi-Agent` vs `Equal-Weight` vs `Fundamental-Only` vs `Valuation-Only`) plus rolling Sharpe and correlation heatmap.
- **Hardened FastAPI Backend & Interactive UI ([main.py](app/main.py), [static/](app/static/)):** SQLite WAL + `busy_timeout`, `asyncio.to_thread` offloading for SSE/API endpoints, PDF `%PDF-` magic-byte & UTF-8 upload checks, filename sanitization, CSP/security headers, configurable `GEMINI_MODEL` (default `gemini-3.8-flash`) / `OPENAI_MODEL` (default `gpt-4o-mini`), per-stage latency telemetry, and Markdown Investment Committee Memo exports (`/api/history/{id}/export.md`).

## Quick Start

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **(Optional) Configure LLM enrichment or dense RAG:**
   ```powershell
   $env:GEMINI_API_KEY = "your_gemini_api_key"
   $env:GEMINI_MODEL = "gemini-3.8-flash"   # optional override
   $env:ALPHA_HOLD_DEADBAND = "0.15"        # optional override
   ```
4. **Run the web app:**
   ```powershell
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/`.
5. **Or run via CLI:**
   ```powershell
   python -m app.cli --stock RELIANCE.NS --risk-profile conservative --offline
   python -m app.cli --portfolio AAPL MSFT GOOGL RELIANCE.NS --strategy black_litterman --offline
   ```

## Tests & Agentic Evaluation

```powershell
pytest -v
python scripts/eval_agents.py
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
