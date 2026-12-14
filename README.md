# AlphaConsensus — Multi-Agent Equity Research & Debate Framework

**Author:** Nalin

AlphaConsensus is an original multi-agent financial research and investment decision system inspired by multi-agent trading literature (including BlackRock's AlphaAgents architecture). It combines **local semantic chunked PDF RAG (BM25 + MMR)**, **technical & valuation analytics**, **news sentiment scoring**, and a **2-round structured multi-agent debate** to produce a weighted non-zero `BUY` / `SELL` consensus signal.

## Architecture

- **4 Specialist Analyst Agents + Moderator + Consensus Engine ([agents.py](app/agents.py)):**
  1. **Fundamental Analyst:** Queries uploaded PDF/research documents via MMR retrieval and evaluates balance-sheet/margin signals.
  2. **Valuation Analyst:** Computes annualized return, annualized volatility, Sharpe ratio, and maximum drawdown.
  3. **Technical Analyst:** Computes `SMA20`, `SMA50`, `EMA20`, `EMA50`, `RSI(14)`, `MACD`, and trend regime.
  4. **Sentiment Analyst:** Scores news headline polarity and 30-day momentum.
  5. **Moderator & Conclusion Engine:** Runs a 2-round argument-and-rebuttal debate across all 4 analysts and computes a weighted non-zero consensus score in `(-1, 1)`.
- **Hybrid Execution:** Runs completely offline/free with deterministic quantitative scoring + local BM25/MMR RAG out of the box, and optionally enriches narratives & debate reasoning via **Google Gemini (`gemini-3.8-flash` via `google-genai`)** when `GEMINI_API_KEY` is set or **OpenAI** when `OPENAI_API_KEY` is set.
- **FastAPI Backend & Interactive Web UI ([main.py](app/main.py), [static/](app/static/)):** Upload `.pdf`/`.txt`/`.md` reports, run analyses on any ticker (e.g., `AAPL`, `NVDA`, `RELIANCE.NS`), inspect the debate transcript, price/SMA chart, RAG citations, and persisted run history in SQLite.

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
5. **Or run via CLI:**
   ```powershell
   python -m app.cli --stock RELIANCE.NS --offline
   ```

## Running Tests

```powershell
pytest -v
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
