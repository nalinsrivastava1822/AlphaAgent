# AlphaConsensus — Multi-Agent Equity Research & Debate Framework

**Author:** Nalin

AlphaConsensus is an original multi-agent financial research and investment decision system implementing the **AlphaAgents** multi-agent debate architecture. It integrates **Semantic PDF RAG (BM25 + MMR)**, **fundamental & corporate filing extraction**, **valuation metrics**, **technical indicators**, **news sentiment**, and a **structured 2-round multi-agent debate** to produce a weighted non-zero `BUY` / `SELL` consensus signal.

📄 **Reference Paper:** [AlphaAgents: Large Language Model based Multi-Agents for Equity Portfolio Constructions (arXiv:2508.11152)](https://arxiv.org/abs/2508.11152) · Local copy: [docs/AlphaAgents_Paper.pdf](docs/AlphaAgents_Paper.pdf)

## Multi-Agent Workflow

```mermaid
flowchart LR
    PDF["Official Filings / Uploaded PDFs"] --> RAG["Semantic Chunked RAG (BM25 + MMR)"]
    MKT["6M Market Data + News"] --> VAL["Valuation Analyst (Return, Vol, Sharpe)"]
    MKT --> TECH["Technical Analyst (SMA, EMA, RSI, MACD)"]
    MKT --> SENT["Sentiment Analyst (Headline Polarity)"]
    RAG --> FUND["Fundamental Analyst"]

    FUND --> MOD["Moderator (2-Round Structured Debate)"]
    VAL --> MOD
    TECH --> MOD
    SENT --> MOD

    MOD --> CON["Conclusion Engine (Weighted Non-Zero Score in (-1, 1))"]
```

## Features

- **4 Specialist Analyst Agents + 2 Meta-Agents ([agents.py](app/agents.py)):**
  - **Fundamental Analyst:** Queries corporate filings (`company_assets/` or uploaded PDFs) using persistent SQLite-cached semantic chunked BM25 + MMR retrieval and extracts structured revenue/profit/cash highlights.
  - **Valuation Analyst:** Computes annualized return, annualized volatility, Sharpe ratio, Sortino ratio, 95% daily VaR, and maximum drawdown.
  - **Technical Analyst:** Computes `SMA20`, `SMA50`, `EMA20`, `EMA50`, `Bollinger Bands (20, 2σ)`, `ATR(14)`, `RSI(14)`, `MACD`, and trend regime.
  - **Sentiment Analyst:** Scores news headline polarity and 30-day momentum.
  - **Moderator:** Enforces a 3-round structured debate (`Opening Thesis` → `Cross-Exam Challenge` → `Final Calibration`) across all 4 analysts.
  - **Conclusion Engine:** Computes a weighted non-zero consensus score in `(-1, 1)` (`ALPHA <score>`) and `BUY`/`SELL` recommendation.
- **Walk-Forward Signal Backtester ([backtest.py](app/backtest.py)):** Evaluates rolling 5-day out-of-sample directional hit rate and strategy return vs buy-and-hold (`/api/backtest/{ticker}`).
- **Multi-Stock Portfolio Optimizer ([portfolio.py](app/portfolio.py)):** Constructs risk-adjusted Long-Only or Long/Short portfolios across multiple tickers (`POST /api/portfolio`), computing covariance/correlation matrices, annualized volatility, and portfolio Sharpe ratio.
- **Live SSE Progress & Memo Export ([main.py](app/main.py)):** Streams agent stages via Server-Sent Events (`/api/analyze/stream`) and exports downloadable Investment Committee Memos in Markdown (`/api/history/{id}/export.md`).
- **Official Corporate Filings Included (`company_assets/`):**
  - Pre-loaded earnings releases and filings for `AAPL`, `BAJFINANCE.NS`, `BHARTIARTL.NS`, `GOOGL`, `HCLTECH.NS`, `HDFCBANK.NS`, `HINDUNILVR.NS`, `INFY.NS`, `ITC.NS`, `LICI.NS`, `LT.NS`, `MSFT`, `RELIANCE.NS`, `SBIN.NS`, `TCS.NS`, and `TSLA` (automatically matched when analyzing any of these tickers).
- **Hybrid Execution:** Runs completely offline/free with deterministic quantitative scoring + local BM25/MMR RAG out of the box, and optionally enriches analyst arguments and debate synthesis via **Google Gemini (`gemini-3.8-flash` via `google-genai`)** when `GEMINI_API_KEY` is set or **OpenAI** when `OPENAI_API_KEY` is set.
- **FastAPI Backend & Interactive Web UI ([main.py](app/main.py), [static/](app/static/)):** Upload custom `.pdf`/`.txt`/`.md` filings, inspect the live debate transcript, price/SMA chart, RAG citations, reference paper PDF, and persisted SQLite history.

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
3. **(Optional) Enable Gemini or OpenAI narrative reasoning:**
   ```powershell
   $env:GEMINI_API_KEY = "your_gemini_api_key"
   ```
4. **Run the web app:**
   ```powershell
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/`.
5. **Or run via CLI (single stock or multi-stock portfolio):**
   ```powershell
   python -m app.cli --stock RELIANCE.NS --offline
   python -m app.cli --portfolio AAPL MSFT GOOGL RELIANCE.NS --strategy long_only --offline
   ```

## Running Tests

```powershell
pytest -v
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
