(() => {
  "use strict";

  const analyzeForm = document.getElementById("analyze-form");
  const tickerInput = document.getElementById("ticker-input");
  const tickerList = document.getElementById("ticker-suggestions");
  const docSelect = document.getElementById("doc-select");
  const providerSelect = document.getElementById("provider-select");
  const liveToggle = document.getElementById("live-data-toggle");
  const analyzeSubmit = document.getElementById("analyze-submit");
  const analyzeFeedback = document.getElementById("analyze-feedback");

  const uploadForm = document.getElementById("upload-form");
  const pdfFileInput = document.getElementById("pdf-file");
  const uploadSubmit = document.getElementById("upload-submit");
  const uploadFeedback = document.getElementById("upload-feedback");

  const engineBadge = document.getElementById("engine-badge");
  const historyTbody = document.getElementById("history-tbody");

  const consensusRing = document.getElementById("consensus-ring");
  const ringRec = document.getElementById("ring-rec");
  const ringPct = document.getElementById("ring-pct");
  const resultTicker = document.getElementById("result-ticker");
  const resultSignal = document.getElementById("result-signal");
  const resultRationale = document.getElementById("result-rationale");
  const metaSource = document.getElementById("meta-source");
  const metaMode = document.getElementById("meta-mode");
  const metaDoc = document.getElementById("meta-doc");
  const exportMemoLink = document.getElementById("export-memo-link");

  const analystCardsEl = document.getElementById("analyst-cards");
  const moderatorSummaryEl = document.getElementById("moderator-summary");
  const convictionChartHost = document.getElementById("conviction-chart-host");
  const debateListEl = document.getElementById("debate-list");
  const techMetricsEl = document.getElementById("tech-metrics");
  const priceChartHost = document.getElementById("price-chart-host");
  const valMetricsEl = document.getElementById("val-metrics");
  const backtestMetricsEl = document.getElementById("backtest-metrics");
  const newsTbody = document.getElementById("news-tbody");
  const highlightsListEl = document.getElementById("highlights-list");
  const ragListEl = document.getElementById("rag-list");

  const portfolioForm = document.getElementById("portfolio-form");
  const portfolioTickersInput = document.getElementById("portfolio-tickers");
  const portfolioStrategySelect = document.getElementById("portfolio-strategy");
  const portfolioSubmit = document.getElementById("portfolio-submit");
  const portfolioFeedback = document.getElementById("portfolio-feedback");
  const portfolioMetricsEl = document.getElementById("portfolio-metrics");
  const portfolioTbody = document.getElementById("portfolio-tbody");

  // Progress-ring attr() fallback for browsers without attr(value type(<number>))
  if (!CSS.supports("width: attr(value type(<number>))")) {
    const observer = new MutationObserver(() => {
      consensusRing.style.setProperty("--value", consensusRing.getAttribute("value") || "0");
    });
    observer.observe(consensusRing, { attributes: true, attributeFilter: ["value"] });
  }

  // Accessible validation after interaction
  const announcer = document.createElement("div");
  announcer.setAttribute("aria-live", "polite");
  announcer.className = "visually-hidden";
  document.body.append(announcer);

  const dirtyState = new WeakMap();
  const supportsUserInvalid = CSS.supports("selector(:user-invalid)");

  function syncFieldAria(el, announce = false) {
    if (!el.matches?.("input")) return;
    const state = dirtyState.get(el);
    const invalid = supportsUserInvalid
      ? el.matches(":user-invalid")
      : Boolean(state?.hasBlurred && !el.validity.valid);

    if (!supportsUserInvalid && state?.hasBlurred) {
      el.classList.toggle("user-invalid-fallback", !el.validity.valid);
      el.classList.toggle("user-valid-fallback", el.validity.valid);
    }

    const errorId = el.dataset.error;
    const ids = (el.getAttribute("aria-describedby") || "")
      .split(/\s+/)
      .filter((id) => id && id !== errorId);

    if (invalid) {
      if (errorId) ids.push(errorId);
      el.setAttribute("aria-invalid", "true");
      if (announce && errorId) {
        const errEl = document.getElementById(errorId);
        if (errEl) announcer.textContent = errEl.textContent.trim();
      }
    } else {
      el.setAttribute("aria-invalid", "false");
    }

    if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
    else el.removeAttribute("aria-describedby");
  }

  document.addEventListener(
    "blur",
    (e) => {
      if (!supportsUserInvalid && e.target.matches?.("input")) {
        const s = dirtyState.get(e.target) || { hasBlurred: false };
        s.hasBlurred = true;
        dirtyState.set(e.target, s);
      }
      syncFieldAria(e.target, true);
    },
    true
  );
  document.addEventListener("input", (e) => syncFieldAria(e.target, false));
  document.addEventListener(
    "invalid",
    (e) => {
      if (!supportsUserInvalid) dirtyState.set(e.target, { hasBlurred: true });
      syncFieldAria(e.target, false);
    },
    true
  );

  // Tabs (with focusgroup fallback and hidden="until-found" beforematch support)
  const tabs = [...document.querySelectorAll('.tablist [role="tab"]')];
  const panels = [...document.querySelectorAll('.tab-panels > [role="tabpanel"]')];

  function selectTab(targetTab, focusTab = false) {
    tabs.forEach((tab, idx) => {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", String(active));
      tab.toggleAttribute("focusgroupstart", active);
      const panel = panels[idx];
      if (active) {
        panel.removeAttribute("hidden");
        panel.setAttribute("tabindex", "0");
      } else {
        panel.setAttribute("hidden", "until-found");
        panel.removeAttribute("tabindex");
      }
    });
    targetTab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (focusTab) targetTab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab));
    if (!Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          selectTab(tabs[(idx + 1) % tabs.length], true);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          selectTab(tabs[(idx - 1 + tabs.length) % tabs.length], true);
        }
      });
    }
  });

  panels.forEach((panel, idx) => {
    panel.addEventListener("beforematch", () => selectTab(tabs[idx]));
  });

  function setFeedback(el, msg, type = "") {
    el.textContent = msg;
    el.className = "form-feedback" + (type ? ` is-${type}` : "");
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    return data;
  }

  function renderPriceChart(ohlcv, tech) {
    priceChartHost.replaceChildren();
    if (!ohlcv || ohlcv.length < 2) return;

    const svgNS = "http://www.w3.org/2000/svg";
    const width = 640;
    const height = 220;
    const pad = 24;

    const closes = ohlcv.map((b) => b.close);
    const candidates = [...closes];
    if (typeof tech?.bb_upper === "number") candidates.push(tech.bb_upper);
    if (typeof tech?.bb_lower === "number") candidates.push(tech.bb_lower);
    const minP = Math.min(...candidates);
    const maxP = Math.max(...candidates);
    const span = Math.max(0.01, maxP - minP);

    const xFor = (i) => pad + (i / (closes.length - 1)) * (width - pad * 2);
    const yFor = (p) => height - pad - ((p - minP) / span) * (height - pad * 2);

    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", `Price chart from ${minP.toFixed(2)} to ${maxP.toFixed(2)}`);

    const addRefLine = (val, stroke, dash) => {
      if (typeof val !== "number") return;
      const y = yFor(val).toFixed(1);
      const l = document.createElementNS(svgNS, "line");
      l.setAttribute("x1", String(pad));
      l.setAttribute("x2", String(width - pad));
      l.setAttribute("y1", y);
      l.setAttribute("y2", y);
      l.setAttribute("stroke", stroke);
      if (dash) l.setAttribute("stroke-dasharray", dash);
      svg.append(l);
    };

    addRefLine(tech?.bb_upper, "rgba(128,128,128,0.45)", "3 3");
    addRefLine(tech?.sma20, "rgba(128,128,128,0.75)", "6 4");
    addRefLine(tech?.bb_lower, "rgba(128,128,128,0.45)", "3 3");

    const pathD = closes
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xFor(i).toFixed(1)} ${yFor(p).toFixed(1)}`)
      .join(" ");

    const line = document.createElementNS(svgNS, "path");
    line.setAttribute("d", pathD);
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", "currentColor");
    line.setAttribute("stroke-width", "2.2");
    svg.append(line);

    const labelMax = document.createElementNS(svgNS, "text");
    labelMax.setAttribute("x", String(pad));
    labelMax.setAttribute("y", "14");
    labelMax.setAttribute("fill", "currentColor");
    labelMax.setAttribute("font-size", "11");
    labelMax.textContent = `High $${maxP.toFixed(2)}`;

    const labelMin = document.createElementNS(svgNS, "text");
    labelMin.setAttribute("x", String(pad));
    labelMin.setAttribute("y", String(height - 6));
    labelMin.setAttribute("fill", "currentColor");
    labelMin.setAttribute("font-size", "11");
    labelMin.textContent = `Low $${minP.toFixed(2)}`;

    svg.append(labelMax, labelMin);
    priceChartHost.append(svg);
  }

  function renderConvictionChart(analysts) {
    convictionChartHost.replaceChildren();
    if (!analysts || !analysts.length) return;

    const svgNS = "http://www.w3.org/2000/svg";
    const width = 640;
    const height = 170;
    const labelW = 140;
    const barArea = 210;
    const centerX = labelW + barArea;

    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Analyst conviction comparison chart");

    const axis = document.createElementNS(svgNS, "line");
    axis.setAttribute("x1", String(centerX));
    axis.setAttribute("x2", String(centerX));
    axis.setAttribute("y1", "10");
    axis.setAttribute("y2", String(height - 10));
    axis.setAttribute("stroke", "gray");
    axis.setAttribute("stroke-dasharray", "3 3");
    svg.append(axis);

    analysts.forEach((a, idx) => {
      const y = 20 + idx * 36;
      const score = Number(a.post_debate_score || 0);
      const barW = Math.max(4, Math.abs(score) * (barArea - 20));
      const x = score >= 0 ? centerX : centerX - barW;

      const label = document.createElementNS(svgNS, "text");
      label.setAttribute("x", "8");
      label.setAttribute("y", String(y + 15));
      label.setAttribute("fill", "currentColor");
      label.setAttribute("font-size", "12");
      label.textContent = a.title;

      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", x.toFixed(1));
      rect.setAttribute("y", String(y));
      rect.setAttribute("width", barW.toFixed(1));
      rect.setAttribute("height", "20");
      rect.setAttribute("rx", "4");
      rect.setAttribute("fill", score >= 0 ? "#16794c" : "#c92a2a");

      const val = document.createElementNS(svgNS, "text");
      val.setAttribute("x", score >= 0 ? (x + barW + 6).toFixed(1) : (x - 44).toFixed(1));
      val.setAttribute("y", String(y + 15));
      val.setAttribute("fill", "currentColor");
      val.setAttribute("font-size", "11");
      val.textContent = `${score >= 0 ? "+" : ""}${score.toFixed(2)}`;

      svg.append(label, rect, val);
    });

    convictionChartHost.append(svg);
  }

  function renderMetricBoxes(container, pairs) {
    container.replaceChildren();
    pairs.forEach(([label, val]) => {
      const box = document.createElement("div");
      box.className = "metric-box";
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      st.textContent = val;
      box.append(sp, st);
      container.append(box);
    });
  }

  function renderAnalysis(data) {
    const c = data.consensus;
    const isBuy = c.recommendation === "BUY";

    consensusRing.setAttribute("value", String(c.conviction_pct));
    consensusRing.setAttribute("aria-valuetext", `${c.recommendation} ${c.conviction_pct}% conviction`);
    consensusRing.style.setProperty("--value", String(c.conviction_pct));
    consensusRing.classList.toggle("is-buy", isBuy);
    consensusRing.classList.toggle("is-sell", !isBuy);

    ringRec.textContent = c.recommendation;
    ringPct.textContent = `${c.conviction_pct}%`;

    resultTicker.textContent = `${data.ticker} — ${c.recommendation}`;
    resultSignal.textContent = c.signal;
    resultSignal.className = `signal-chip ${isBuy ? "is-buy" : "is-sell"}`;
    resultRationale.textContent = c.rationale;

    metaSource.textContent = `Data: ${data.data_source}`;
    metaMode.textContent = `Engine: ${data.engine_mode}`;
    metaDoc.textContent = `Doc: ${data.document_name || "Built-in Brief"}`;
    engineBadge.textContent = `${data.ticker} · ${c.recommendation}`;
    if (data.id) {
      exportMemoLink.href = `/api/history/${data.id}/export.md`;
      exportMemoLink.hidden = false;
    }

    renderConvictionChart(data.analysts || []);

    // Analyst cards
    analystCardsEl.replaceChildren();
    (data.analysts || []).forEach((a) => {
      const card = document.createElement("article");
      card.className = "analyst-card";

      const head = document.createElement("div");
      head.className = "analyst-head";
      const title = document.createElement("h3");
      title.textContent = a.title;
      const tag = document.createElement("span");
      const bull = a.post_debate_score > 0;
      tag.className = `stance-tag ${bull ? "is-buy" : "is-sell"}`;
      tag.textContent = a.post_debate_stance;
      head.append(title, tag);

      const score = document.createElement("p");
      score.className = "analyst-score";
      score.textContent = `Post-debate: ${Number(a.post_debate_score).toFixed(4)} · Weight ${(a.weight * 100).toFixed(0)}%`;

      const summary = document.createElement("p");
      summary.textContent = a.opening_argument;

      card.append(head, score, summary);
      analystCardsEl.append(card);
    });

    // Debate timeline
    moderatorSummaryEl.textContent = data.debate?.moderator_summary || "";
    debateListEl.replaceChildren();
    (data.debate?.turns || []).forEach((turn) => {
      const li = document.createElement("li");
      li.className = "debate-item";

      const meta = document.createElement("div");
      meta.className = "debate-item-meta";
      const roundBadge = document.createElement("span");
      roundBadge.className = "pill";
      roundBadge.textContent = `Round ${turn.round}`;
      const speaker = document.createElement("strong");
      speaker.textContent = turn.speaker;
      const tag = document.createElement("span");
      tag.className = `stance-tag ${turn.score > 0 ? "is-buy" : "is-sell"}`;
      tag.textContent = `${turn.stance} (${Number(turn.score).toFixed(2)})`;
      meta.append(roundBadge, speaker, tag);

      const msg = document.createElement("p");
      msg.textContent = turn.message;
      li.append(meta, msg);
      debateListEl.append(li);
    });

    // Technicals
    const tech = data.market_snapshot.technicals;
    renderMetricBoxes(techMetricsEl, [
      ["Last Close", `$${tech.last_close.toFixed(2)}`],
      ["Trend", tech.trend],
      ["SMA 20", `$${tech.sma20.toFixed(2)}`],
      ["SMA 50", `$${tech.sma50.toFixed(2)}`],
      ["EMA 20", `$${tech.ema20.toFixed(2)}`],
      ["BB Upper / Lower", `$${tech.bb_upper.toFixed(2)} / $${tech.bb_lower.toFixed(2)}`],
      ["ATR (14)", `$${tech.atr14.toFixed(2)}`],
      ["RSI (14)", `${tech.rsi14.toFixed(1)}`],
      ["MACD", `${tech.macd.toFixed(3)}`],
      ["MACD Hist", `${tech.macd_histogram.toFixed(3)}`],
    ]);
    renderPriceChart(data.market_snapshot.ohlcv, tech);

    // Valuation & Backtest
    const val = data.market_snapshot.valuation;
    renderMetricBoxes(valMetricsEl, [
      ["Annualized Return", `${(val.annualized_return * 100).toFixed(1)}%`],
      ["Annualized Vol", `${(val.annualized_volatility * 100).toFixed(1)}%`],
      ["Sharpe Ratio", `${val.sharpe_ratio.toFixed(2)}`],
      ["Sortino Ratio", `${(val.sortino_ratio ?? 0).toFixed(2)}`],
      ["95% Daily VaR", `${((val.var_95 ?? 0) * 100).toFixed(2)}%`],
      ["Max Drawdown", `${(val.max_drawdown * 100).toFixed(1)}%`],
      ["30D Return", `${(val.return_30d * 100).toFixed(1)}%`],
    ]);

    const bt = data.backtest || {};
    renderMetricBoxes(backtestMetricsEl, [
      ["Directional Hit Rate", `${Number(bt.hit_rate_pct || 0).toFixed(1)}%`],
      ["Strategy Return", `${Number(bt.strategy_return_pct || 0).toFixed(2)}%`],
      ["Buy & Hold Return", `${Number(bt.buy_hold_return_pct || 0).toFixed(2)}%`],
      ["Walk-Forward Windows", `${bt.observations || 0}`],
    ]);

    newsTbody.replaceChildren();
    (data.market_snapshot.sentiment.articles || []).forEach((art) => {
      const tr = document.createElement("tr");
      const tdTitle = document.createElement("td");
      tdTitle.textContent = art.title;
      const tdPub = document.createElement("td");
      tdPub.textContent = art.publisher;
      const tdPol = document.createElement("td");
      tdPol.className = "num";
      tdPol.textContent = Number(art.polarity).toFixed(2);
      tr.append(tdTitle, tdPub, tdPol);
      newsTbody.append(tr);
    });

    // RAG citations & extracted highlights
    highlightsListEl.replaceChildren();
    ragListEl.replaceChildren();
    const fundamental = (data.analysts || []).find((a) => a.agent === "fundamental");
    const hl = fundamental?.metrics?.financial_highlights || {};
    Object.entries(hl).forEach(([category, items]) => {
      (items || []).forEach((line) => {
        const li = document.createElement("li");
        li.className = "rag-item";
        const tag = document.createElement("strong");
        tag.textContent = category.replaceAll("_", " ").toUpperCase();
        const txt = document.createElement("p");
        txt.textContent = line;
        li.append(tag, txt);
        highlightsListEl.append(li);
      });
    });

    (fundamental?.citations || []).forEach((cit) => {
      const li = document.createElement("li");
      li.className = "rag-item";
      const header = document.createElement("strong");
      header.textContent = `${cit.doc_id} · Page ${cit.page} (MMR relevance ${cit.score})`;
      const txt = document.createElement("p");
      txt.textContent = cit.text;
      li.append(header, txt);
      ragListEl.append(li);
    });
  }

  async function loadInitialMetadata() {
    try {
      const tk = await apiJson("/api/tickers");
      tickerList.replaceChildren();
      (tk.tickers || []).forEach((sym) => {
        const opt = document.createElement("option");
        opt.value = sym;
        tickerList.append(opt);
      });
    } catch {
      // ignore
    }
    await refreshDocuments();
    await refreshHistory();
  }

  async function refreshDocuments() {
    try {
      const data = await apiJson("/api/documents");
      const current = docSelect.value;
      docSelect.replaceChildren();
      const defOpt = document.createElement("option");
      defOpt.value = "";
      defOpt.textContent = "Auto-match Official Company Filing (or Brief)";
      docSelect.append(defOpt);
      (data.documents || []).forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        opt.textContent = `${d.filename} (${d.page_count}p / ${d.chunk_count} chunks)`;
        docSelect.append(opt);
      });
      if (current) docSelect.value = current;
    } catch {
      // ignore
    }
  }

  async function refreshHistory() {
    try {
      const data = await apiJson("/api/history?limit=12");
      historyTbody.replaceChildren();
      (data.analyses || []).forEach((row) => {
        const tr = document.createElement("tr");
        const tdSym = document.createElement("td");
        tdSym.textContent = row.ticker;
        const tdCall = document.createElement("td");
        tdCall.textContent = row.recommendation;
        const tdScore = document.createElement("td");
        tdScore.className = "num";
        tdScore.textContent = Number(row.consensus_score).toFixed(2);
        const tdAct = document.createElement("td");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-secondary btn-sm";
        btn.textContent = "Load";
        btn.addEventListener("click", async () => {
          const full = await apiJson(`/api/history/${row.id}`);
          renderAnalysis(full);
        });
        tdAct.append(btn);
        tr.append(tdSym, tdCall, tdScore, tdAct);
        historyTbody.append(tr);
      });
    } catch {
      // ignore
    }
  }

  function runStreamingAnalysis(params) {
    return new Promise((resolve, reject) => {
      if (typeof EventSource === "undefined") {
        reject(new Error("SSE unavailable"));
        return;
      }
      const qs = new URLSearchParams(params);
      const es = new EventSource(`/api/analyze/stream?${qs.toString()}`);

      es.addEventListener("progress", (ev) => {
        try {
          const d = JSON.parse(ev.data);
          engineBadge.textContent = d.message || "Running…";
          setFeedback(analyzeFeedback, d.message || "", "");
        } catch {
          // ignore
        }
      });

      es.addEventListener("complete", (ev) => {
        es.close();
        try {
          resolve(JSON.parse(ev.data));
        } catch (err) {
          reject(err);
        }
      });

      es.addEventListener("error", () => {
        es.close();
        reject(new Error("Stream interrupted"));
      });
    });
  }

  analyzeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    setFeedback(analyzeFeedback, "");
    if (!analyzeForm.checkValidity()) {
      analyzeForm.querySelector(":invalid")?.focus();
      return;
    }
    analyzeSubmit.disabled = true;
    engineBadge.textContent = "Analyzing…";
    const reqObj = {
      ticker: tickerInput.value.trim().toUpperCase(),
      document_id: docSelect.value || "",
      llm_provider: providerSelect.value,
      allow_live_data: String(liveToggle.checked),
    };
    try {
      let result;
      try {
        result = await runStreamingAnalysis(reqObj);
      } catch {
        result = await apiJson("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ticker: reqObj.ticker,
            document_id: reqObj.document_id || null,
            llm_provider: reqObj.llm_provider,
            allow_live_data: liveToggle.checked,
          }),
        });
      }
      renderAnalysis(result);
      setFeedback(analyzeFeedback, `Completed ${result.ticker} (${result.consensus.signal}).`, "success");
      await refreshHistory();
    } catch (err) {
      setFeedback(analyzeFeedback, err.message, "error");
      engineBadge.textContent = "Error";
    } finally {
      analyzeSubmit.disabled = false;
    }
  });

  portfolioForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    setFeedback(portfolioFeedback, "");
    const rawTickers = portfolioTickersInput.value
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean);
    if (rawTickers.length < 2) {
      setFeedback(portfolioFeedback, "Enter at least 2 comma-separated tickers.", "error");
      return;
    }

    portfolioSubmit.disabled = true;
    try {
      const data = await apiJson("/api/portfolio", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tickers: rawTickers,
          strategy: portfolioStrategySelect.value,
          llm_provider: providerSelect.value,
          allow_live_data: liveToggle.checked,
        }),
      });
      const pm = data.portfolio_metrics;
      renderMetricBoxes(portfolioMetricsEl, [
        ["Expected Ann. Return", `${pm.expected_annual_return_pct.toFixed(2)}%`],
        ["Portfolio Volatility", `${pm.annualized_volatility_pct.toFixed(2)}%`],
        ["Portfolio Sharpe", `${pm.sharpe_ratio.toFixed(3)}`],
        ["Gross / Net Exposure", `${pm.gross_exposure_pct}% / ${pm.net_exposure_pct}%`],
      ]);

      portfolioTbody.replaceChildren();
      (data.allocations || []).forEach((row) => {
        const tr = document.createElement("tr");
        const cells = [
          row.ticker,
          row.side,
          `${row.weight_pct.toFixed(2)}%`,
          row.recommendation,
          Number(row.consensus_score).toFixed(4),
          `${row.annualized_return_pct.toFixed(2)}%`,
          `${row.annualized_volatility_pct.toFixed(2)}%`,
        ];
        cells.forEach((txt, idx) => {
          const td = document.createElement("td");
          if ([2, 4, 5, 6].includes(idx)) td.className = "num";
          td.textContent = String(txt);
          tr.append(td);
        });
        portfolioTbody.append(tr);
      });
      setFeedback(portfolioFeedback, `Constructed ${data.strategy} portfolio across ${data.tickers.length} tickers.`, "success");
    } catch (err) {
      setFeedback(portfolioFeedback, err.message, "error");
    } finally {
      portfolioSubmit.disabled = false;
    }
  });

  uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    setFeedback(uploadFeedback, "");
    if (!uploadForm.checkValidity()) {
      uploadForm.querySelector(":invalid")?.focus();
      return;
    }
    const formData = new FormData();
    formData.append("file", pdfFileInput.files[0]);
    if (tickerInput.value.trim()) {
      formData.append("ticker_hint", tickerInput.value.trim().toUpperCase());
    }
    uploadSubmit.disabled = true;
    try {
      const data = await apiJson("/api/upload-pdf", { method: "POST", body: formData });
      await refreshDocuments();
      docSelect.value = data.document.id;
      uploadForm.reset();
      setFeedback(uploadFeedback, `Indexed ${data.document.filename} (${data.document.chunk_count} chunks).`, "success");
    } catch (err) {
      setFeedback(uploadFeedback, err.message, "error");
    } finally {
      uploadSubmit.disabled = false;
    }
  });

  loadInitialMetadata();
})();
