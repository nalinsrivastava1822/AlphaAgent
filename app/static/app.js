(() => {
  "use strict";

  const analyzeForm = document.getElementById("analyze-form");
  const tickerInput = document.getElementById("ticker-input");
  const tickerList = document.getElementById("ticker-suggestions");
  const deadbandInput = document.getElementById("deadband-input");
  const deadbandValue = document.getElementById("deadband-value");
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
  const metaRiskProfile = document.getElementById("meta-risk-profile");
  const metaAgreement = document.getElementById("meta-agreement");
  const metaRiskGate = document.getElementById("meta-risk-gate");
  const metaAbstain = document.getElementById("meta-abstain");
  const metaDoc = document.getElementById("meta-doc");
  const exportMemoLink = document.getElementById("export-memo-link");
  const warningsList = document.getElementById("warnings-list");

  const analystCardsEl = document.getElementById("analyst-cards");
  const moderatorSummaryEl = document.getElementById("moderator-summary");
  const roundSummariesEl = document.getElementById("round-summaries");
  const convictionChartHost = document.getElementById("conviction-chart-host");
  const debateListEl = document.getElementById("debate-list");
  const techMetricsEl = document.getElementById("tech-metrics");
  const priceChartHost = document.getElementById("price-chart-host");
  const multiplesMetricsEl = document.getElementById("multiples-metrics");
  const riskMetricsEl = document.getElementById("risk-metrics");
  const pitNoteEl = document.getElementById("pit-note");
  const backtestMetricsEl = document.getElementById("backtest-metrics");
  const newsTbody = document.getElementById("news-tbody");
  const ragEvalMetricsEl = document.getElementById("rag-eval-metrics");
  const highlightsListEl = document.getElementById("highlights-list");
  const ragListEl = document.getElementById("rag-list");

  const portfolioForm = document.getElementById("portfolio-form");
  const portfolioTickersInput = document.getElementById("portfolio-tickers");
  const portfolioStrategySelect = document.getElementById("portfolio-strategy");
  const portfolioSubmit = document.getElementById("portfolio-submit");
  const portfolioFeedback = document.getElementById("portfolio-feedback");
  const portfolioMetricsEl = document.getElementById("portfolio-metrics");
  const portfolioTbody = document.getElementById("portfolio-tbody");
  const ablationNoteEl = document.getElementById("ablation-note");
  const equityChartHost = document.getElementById("equity-chart-host");
  const ablationTbody = document.getElementById("ablation-tbody");
  const rollingSharpeHost = document.getElementById("rolling-sharpe-host");
  const corrTable = document.getElementById("corr-table");

  const SVG_NS = "http://www.w3.org/2000/svg";

  function curFor(ticker) {
    return String(ticker || "").toUpperCase().endsWith(".NS") || String(ticker || "").toUpperCase().endsWith(".BO")
      ? "₹"
      : "$";
  }

  function selectedRiskProfile() {
    const checked = document.querySelector('input[name="risk_profile"]:checked');
    return checked ? checked.value : "risk_neutral";
  }

  function stanceClass(rec) {
    if (rec === "BUY") return "is-buy";
    if (rec === "SELL") return "is-sell";
    return "is-hold";
  }

  deadbandInput.addEventListener("input", () => {
    deadbandValue.textContent = Number(deadbandInput.value).toFixed(2);
  });

  if (!CSS.supports("width: attr(value type(<number>))")) {
    const observer = new MutationObserver(() => {
      consensusRing.style.setProperty("--value", consensusRing.getAttribute("value") || "0");
    });
    observer.observe(consensusRing, { attributes: true, attributeFilter: ["value"] });
  }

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

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    if (text !== null) el.textContent = text;
    return el;
  }

  function renderPriceChart(ohlcv, tech, ticker) {
    priceChartHost.replaceChildren();
    if (!ohlcv || ohlcv.length < 2) return;
    const cur = curFor(ticker);

    const width = 680;
    const height = 220;
    const pad = 28;
    const closes = ohlcv.map((b) => b.close);
    const candidates = [...closes];
    if (typeof tech?.bb_upper === "number") candidates.push(tech.bb_upper);
    if (typeof tech?.bb_lower === "number") candidates.push(tech.bb_lower);
    const minP = Math.min(...candidates);
    const maxP = Math.max(...candidates);
    const span = Math.max(0.01, maxP - minP);

    const xFor = (i) => pad + (i / (closes.length - 1)) * (width - pad * 2);
    const yFor = (p) => height - pad - ((p - minP) / span) * (height - pad * 2);

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      preserveAspectRatio: "xMidYMid meet",
      role: "img",
      "aria-label": `Price chart from ${cur}${minP.toFixed(2)} to ${cur}${maxP.toFixed(2)}`,
    });

    const addRefLine = (val, stroke, dash) => {
      if (typeof val !== "number") return;
      const y = yFor(val).toFixed(1);
      svg.append(svgEl("line", { x1: pad, x2: width - pad, y1: y, y2: y, stroke, "stroke-dasharray": dash }));
    };

    addRefLine(tech?.bb_upper, "rgba(128,128,128,0.45)", "3 3");
    addRefLine(tech?.sma20, "rgba(128,128,128,0.75)", "6 4");
    addRefLine(tech?.bb_lower, "rgba(128,128,128,0.45)", "3 3");

    const pathD = closes
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xFor(i).toFixed(1)} ${yFor(p).toFixed(1)}`)
      .join(" ");
    svg.append(svgEl("path", { d: pathD, fill: "none", stroke: "currentColor", "stroke-width": "2.2" }));
    svg.append(svgEl("text", { x: pad, y: 15, fill: "currentColor", "font-size": 11 }, `High ${cur}${maxP.toFixed(2)}`));
    svg.append(svgEl("text", { x: pad, y: height - 8, fill: "currentColor", "font-size": 11 }, `Low ${cur}${minP.toFixed(2)}`));
    priceChartHost.append(svg);
  }

  function renderConvictionChart(analysts) {
    convictionChartHost.replaceChildren();
    if (!analysts || !analysts.length) return;

    const width = 680;
    const height = 186;
    const labelW = 160;
    const barArea = 210;
    const centerX = labelW + barArea;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      preserveAspectRatio: "xMidYMid meet",
      role: "img",
      "aria-label": "Pre-debate vs post-debate conviction comparison chart",
    });

    svg.append(svgEl("line", { x1: centerX, x2: centerX, y1: 12, y2: height - 16, stroke: "gray", "stroke-dasharray": "3 3" }));

    analysts.forEach((a, idx) => {
      const y = 20 + idx * 38;
      const post = Number(a.post_debate_score || 0);
      const pre = Number(a.pre_debate_score ?? post);
      const barW = Math.max(4, Math.abs(post) * (barArea - 36));
      const x = post >= 0 ? centerX : centerX - barW;

      svg.append(svgEl("text", { x: 10, y: y + 15, fill: "currentColor", "font-size": 12 }, a.title));
      svg.append(
        svgEl("rect", {
          x: x.toFixed(1),
          y,
          width: barW.toFixed(1),
          height: 20,
          rx: 4,
          fill: post >= 0 ? "#16794c" : "#c92a2a",
        })
      );

      // Pre-debate tick marker so conviction calibration shift is visible
      const preX = centerX + pre * (barArea - 36);
      svg.append(
        svgEl("line", {
          x1: preX.toFixed(1),
          x2: preX.toFixed(1),
          y1: y - 3,
          y2: y + 23,
          stroke: "currentColor",
          "stroke-width": 2,
          opacity: 0.7,
        })
      );

      const textX = post >= 0 ? x + barW + 6 : x - 48;
      svg.append(
        svgEl("text", { x: textX.toFixed(1), y: y + 15, fill: "currentColor", "font-size": 11 }, `${post >= 0 ? "+" : ""}${post.toFixed(2)}`)
      );
    });

    svg.append(svgEl("text", { x: centerX - 180, y: height - 3, fill: "gray", "font-size": 10 }, "-1.0 SELL"));
    svg.append(svgEl("text", { x: centerX + 128, y: height - 3, fill: "gray", "font-size": 10 }, "+1.0 BUY"));
    convictionChartHost.append(svg);
  }

  function renderMultiLineChart(host, dates, seriesList, baselineVal = null, ariaLabel = "Line chart") {
    host.replaceChildren();
    const validVals = [];
    seriesList.forEach((s) => s.values.forEach((v) => { if (typeof v === "number" && Number.isFinite(v)) validVals.push(v); }));
    if (!validVals.length || dates.length < 2) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "Not enough overlapping observations to plot.";
      host.append(p);
      return;
    }
    if (baselineVal !== null) validVals.push(baselineVal);
    const minV = Math.min(...validVals);
    const maxV = Math.max(...validVals);
    const span = Math.max(0.01, maxV - minV);

    const width = 680;
    const height = 225;
    const padL = 48;
    const padR = 16;
    const padT = 28;
    const padB = 26;

    const xFor = (i) => padL + (i / Math.max(1, dates.length - 1)) * (width - padL - padR);
    const yFor = (v) => height - padB - ((v - minV) / span) * (height - padT - padB);

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      preserveAspectRatio: "xMidYMid meet",
      role: "img",
      "aria-label": ariaLabel,
    });

    if (baselineVal !== null) {
      const by = yFor(baselineVal).toFixed(1);
      svg.append(svgEl("line", { x1: padL, x2: width - padR, y1: by, y2: by, stroke: "gray", "stroke-dasharray": "4 4", opacity: 0.6 }));
    }

    seriesList.forEach((s, idx) => {
      let d = "";
      let open = false;
      s.values.forEach((v, i) => {
        if (typeof v !== "number" || !Number.isFinite(v)) {
          open = false;
          return;
        }
        d += `${open ? "L" : "M"} ${xFor(i).toFixed(1)} ${yFor(v).toFixed(1)} `;
        open = true;
      });
      if (d) {
        svg.append(svgEl("path", { d: d.trim(), fill: "none", stroke: s.color, "stroke-width": s.width || 2.1 }));
      }
      // Compact legend row at top
      const lx = padL + idx * 155;
      svg.append(svgEl("line", { x1: lx, x2: lx + 14, y1: 12, y2: 12, stroke: s.color, "stroke-width": 2.5 }));
      svg.append(svgEl("text", { x: lx + 18, y: 16, fill: "currentColor", "font-size": 10.5 }, s.label));
    });

    svg.append(svgEl("text", { x: 4, y: padT + 6, fill: "gray", "font-size": 10 }, maxV.toFixed(1)));
    svg.append(svgEl("text", { x: 4, y: height - padB, fill: "gray", "font-size": 10 }, minV.toFixed(1)));
    svg.append(svgEl("text", { x: padL, y: height - 6, fill: "gray", "font-size": 10 }, dates[0]));
    svg.append(svgEl("text", { x: width - padR - 64, y: height - 6, fill: "gray", "font-size": 10 }, dates[dates.length - 1]));
    host.append(svg);
  }

  function renderMetricBoxes(container, pairs) {
    container.replaceChildren();
    pairs.forEach(([label, val]) => {
      const box = document.createElement("div");
      box.className = "metric-box";
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      st.textContent = String(val);
      box.append(sp, st);
      container.append(box);
    });
  }

  function renderAnalysis(data) {
    const c = data.consensus;
    const cur = curFor(data.ticker);
    const sc = stanceClass(c.recommendation);

    consensusRing.setAttribute("value", String(c.conviction_pct));
    consensusRing.setAttribute("aria-valuetext", `${c.recommendation} ${c.conviction_pct}% conviction`);
    consensusRing.style.setProperty("--value", String(c.conviction_pct));
    consensusRing.classList.remove("is-buy", "is-sell", "is-hold");
    consensusRing.classList.add(sc);

    ringRec.textContent = c.recommendation;
    ringPct.textContent = `${c.conviction_pct}%`;

    resultTicker.textContent = `${data.ticker} — ${c.recommendation}`;
    resultSignal.textContent = c.signal;
    resultSignal.className = `signal-chip ${sc}`;
    resultRationale.textContent = c.rationale;

    metaSource.textContent = `Data: ${data.data_source}`;
    metaMode.textContent = `Engine: ${data.engine_mode}`;
    metaRiskProfile.textContent = `Profile: ${data.risk_profile_label || "Risk-Neutral"}`;
    const agr = data.debate?.agreement_pct ?? c.agreement_pct ?? "—";
    const sig = data.debate?.disagreement_std ?? c.disagreement_std;
    metaAgreement.textContent = `Agreement: ${agr}%${typeof sig === "number" ? ` · σ ${sig.toFixed(2)}` : ""}`;

    const ra = data.risk_assessment || {};
    metaRiskGate.textContent = ra.risk_level ? `Risk: ${ra.risk_level} (cap ${ra.max_position_pct}%)` : "Risk Gate: —";
    metaRiskGate.className = "pill " + (ra.risk_level === "HIGH" ? "pill-bad" : ra.risk_level === "ELEVATED" ? "pill-warn" : "");

    if (c.abstain) {
      metaAbstain.textContent = "Abstain / Low Conviction";
      metaAbstain.hidden = false;
    } else {
      metaAbstain.hidden = true;
    }

    metaDoc.textContent = `Doc: ${data.document_name || "Built-in Brief"}`;
    engineBadge.textContent = `${data.ticker} · ${c.recommendation}`;
    if (data.id) {
      exportMemoLink.href = `/api/history/${data.id}/export.md`;
      exportMemoLink.hidden = false;
    }

    // Warnings list
    warningsList.replaceChildren();
    const warns = data.warnings || [];
    if (warns.length) {
      warns.forEach((w) => {
        const li = document.createElement("li");
        li.textContent = w;
        warningsList.append(li);
      });
      warningsList.hidden = false;
    } else {
      warningsList.hidden = true;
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
      tag.className = `stance-tag ${stanceClass(a.post_debate_stance)}`;
      tag.textContent = a.post_debate_stance;
      head.append(title, tag);

      const pre = Number(a.pre_debate_score ?? a.score ?? 0);
      const post = Number(a.post_debate_score ?? pre);
      const delta = Number(a.conviction_delta ?? (post - pre));
      const score = document.createElement("p");
      score.className = "analyst-score";
      score.textContent = `${pre >= 0 ? "+" : ""}${pre.toFixed(2)} → ${post >= 0 ? "+" : ""}${post.toFixed(2)} (Δ ${delta >= 0 ? "+" : ""}${delta.toFixed(2)}) · w=${(a.weight * 100).toFixed(0)}% · conf ${(a.confidence ?? 0.5).toFixed(2)}`;

      const summary = document.createElement("p");
      summary.textContent = a.opening_argument;

      card.append(head, score, summary);

      if (a.staleness_warning) {
        const sw = document.createElement("p");
        sw.className = "analyst-note";
        sw.textContent = a.staleness_warning;
        card.append(sw);
      }
      if (a.invalidation_trigger) {
        const inv = document.createElement("p");
        inv.className = "analyst-note";
        inv.textContent = `Invalidation: ${a.invalidation_trigger}`;
        card.append(inv);
      }

      analystCardsEl.append(card);
    });

    // Debate timeline
    moderatorSummaryEl.textContent = data.debate?.moderator_summary || "";
    roundSummariesEl.replaceChildren();
    (data.debate?.round_summaries || []).forEach((rs) => {
      const li = document.createElement("li");
      li.textContent = rs;
      roundSummariesEl.append(li);
    });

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
      tag.className = `stance-tag ${stanceClass(turn.stance)}`;
      tag.textContent = `${turn.stance} (${Number(turn.score).toFixed(2)})`;
      const conf = document.createElement("span");
      conf.className = "hint";
      conf.textContent = `conf ${(turn.confidence ?? 0.5).toFixed(2)}`;
      meta.append(roundBadge, speaker, tag, conf);

      const msg = document.createElement("p");
      msg.textContent = turn.message;
      li.append(meta, msg);

      if (turn.evidence_ids && turn.evidence_ids.length) {
        const ev = document.createElement("p");
        ev.className = "debate-evidence";
        ev.textContent = `evidence: ${turn.evidence_ids.slice(0, 4).join(", ")}`;
        li.append(ev);
      }
      debateListEl.append(li);
    });

    // Technicals (fixed currency symbol)
    const tech = data.market_snapshot.technicals;
    renderMetricBoxes(techMetricsEl, [
      ["Last Close", `${cur}${tech.last_close.toFixed(2)}`],
      ["Trend", tech.trend],
      ["SMA 20", `${cur}${tech.sma20.toFixed(2)}`],
      ["SMA 50", `${cur}${tech.sma50.toFixed(2)}`],
      ["EMA 20", `${cur}${tech.ema20.toFixed(2)}`],
      ["BB Upper / Lower", `${cur}${tech.bb_upper.toFixed(2)} / ${cur}${tech.bb_lower.toFixed(2)}`],
      ["ATR (14)", `${cur}${tech.atr14.toFixed(2)}`],
      ["RSI (14)", `${tech.rsi14.toFixed(1)}`],
      ["MACD", `${tech.macd.toFixed(3)}`],
      ["MACD Hist", `${tech.macd_histogram.toFixed(3)}`],
    ]);
    renderPriceChart(data.market_snapshot.ohlcv, tech, data.ticker);

    // Valuation Multiples
    const valAgent = (data.analysts || []).find((a) => a.agent === "valuation");
    const mult = valAgent?.metrics?.multiples || {};
    const fmtX = (v) => (typeof v === "number" ? `${v.toFixed(1)}x` : "N/A");
    renderMetricBoxes(multiplesMetricsEl, [
      ["Valuation Mode", valAgent?.metrics?.valuation_mode || "price_risk_fallback"],
      ["Trailing P/E", fmtX(mult.trailing_pe)],
      ["Forward P/E", fmtX(mult.forward_pe)],
      ["Price / Book", fmtX(mult.price_to_book)],
      ["EV / EBITDA", fmtX(mult.ev_to_ebitda)],
      ["FCF Yield", typeof mult.fcf_yield === "number" ? `${(mult.fcf_yield * 100).toFixed(2)}%` : "N/A"],
      ["Sector", mult.sector || "—"],
    ]);

    // Independent Risk Gate
    const val = data.market_snapshot.valuation;
    renderMetricBoxes(riskMetricsEl, [
      ["Risk Level", ra.risk_level || "—"],
      ["Risk Score", ra.risk_score_100 !== undefined ? `${ra.risk_score_100}/100` : "—"],
      ["Max Position Cap", ra.max_position_pct !== undefined ? `${ra.max_position_pct}%` : "—"],
      ["Annualized Return", `${(val.annualized_return * 100).toFixed(1)}%`],
      ["Annualized Vol", `${(val.annualized_volatility * 100).toFixed(1)}%`],
      ["Sharpe / Sortino", `${val.sharpe_ratio.toFixed(2)} / ${(val.sortino_ratio ?? 0).toFixed(2)}`],
      ["95% Daily VaR", `${((val.var_95 ?? 0) * 100).toFixed(2)}%`],
      ["Max Drawdown", `${(val.max_drawdown * 100).toFixed(1)}%`],
    ]);

    // Point-in-Time Backtest
    const bt = data.backtest || {};
    pitNoteEl.textContent = `Strict PIT Mode: excludes ${(bt.excluded_lookahead_sources || ["static_rag_filings", "live_news_sentiment"]).join(", ")}. Costs: ${bt.cost_bps ?? 15} bps per turnover leg. Benchmark: ${bt.benchmark_symbol || "SPY"}.`;
    renderMetricBoxes(backtestMetricsEl, [
      ["Net Hit Rate", `${Number(bt.hit_rate_pct || 0).toFixed(1)}%`],
      ["Net Strategy Ret", `${Number(bt.strategy_return_pct || 0).toFixed(2)}%`],
      ["Gross Strategy Ret", `${Number(bt.gross_strategy_return_pct || 0).toFixed(2)}%`],
      ["Buy & Hold Ret", `${Number(bt.buy_hold_return_pct || 0).toFixed(2)}%`],
      [`${bt.benchmark_symbol || "SPY"} Ret`, `${Number(bt.benchmark_return_pct || 0).toFixed(2)}%`],
      ["Turnover / Net Sharpe", `${Number(bt.turnover_pct || 0).toFixed(1)}% / ${Number(bt.net_sharpe || 0).toFixed(2)}`],
      ["Bootstrap p-value", `${Number(bt.bootstrap_p_value ?? 1).toFixed(3)}`],
      ["Active / Total Win.", `${bt.active_trades ?? 0} / ${bt.observations ?? 0}`],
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

    // RAG Eval & Citations
    const reval = data.rag_eval || {};
    const fm = reval.filing_metadata || {};
    renderMetricBoxes(ragEvalMetricsEl, [
      ["Retrieval Method", reval.retrieval_method || "bm25_tfidf_rrf_mmr"],
      ["Relevance", Number(reval.relevance_score || 0).toFixed(3)],
      ["Diversity", Number(reval.diversity_score || 0).toFixed(3)],
      ["Faithfulness", Number(reval.faithfulness_score || 0).toFixed(3)],
      ["Verified UIDs", `${reval.citation_uids_verified ?? 0}/${reval.citation_uids_total ?? 0}`],
      ["Table Chunks", `${fm.table_chunks_count ?? 0}`],
      ["Filing Date", fm.filing_date || "Unknown"],
      ["Stale (>120d)", fm.is_stale ? `YES (${fm.age_days}d)` : "NO"],
    ]);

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
        const txt = document.createElement("pre");
        txt.textContent = line;
        li.append(tag, txt);
        highlightsListEl.append(li);
      });
    });

    (fundamental?.citations || []).forEach((cit) => {
      const li = document.createElement("li");
      li.className = "rag-item";
      const header = document.createElement("div");
      header.className = "rag-item-head";
      const title = document.createElement("strong");
      title.textContent = `${cit.chunk_uid || `${cit.doc_id} · p${cit.page}`}`;
      const scorePill = document.createElement("span");
      scorePill.className = "pill";
      scorePill.textContent = `RRF ${cit.rrf_score ?? cit.score} · BM25 ${cit.bm25_score ?? "—"} · TF-IDF ${cit.tfidf_score ?? "—"}`;
      header.append(title, scorePill);
      if (cit.table_damped) {
        const damped = document.createElement("span");
        damped.className = "pill pill-warn";
        damped.textContent = "Numeric Table Damped";
        header.append(damped);
      }
      const txt = document.createElement("pre");
      txt.textContent = cit.text;
      li.append(header, txt);
      ragListEl.append(li);
    });
  }

  function renderCorrelationMatrix(tickers, matrix) {
    corrTable.replaceChildren();
    if (!tickers.length || !matrix.length) return;

    const thead = document.createElement("thead");
    const htr = document.createElement("tr");
    htr.append(document.createElement("th"));
    tickers.forEach((sym) => {
      const th = document.createElement("th");
      th.textContent = sym;
      htr.append(th);
    });
    thead.append(htr);

    const tbody = document.createElement("tbody");
    matrix.forEach((row, i) => {
      const tr = document.createElement("tr");
      const rth = document.createElement("th");
      rth.textContent = tickers[i];
      tr.append(rth);
      row.forEach((val) => {
        const td = document.createElement("td");
        td.className = "num";
        td.textContent = Number(val).toFixed(2);
        const alpha = Math.min(0.45, Math.abs(Number(val)) * 0.42);
        td.style.background = Number(val) >= 0
          ? `rgba(22, 121, 76, ${alpha.toFixed(2)})`
          : `rgba(201, 42, 42, ${alpha.toFixed(2)})`;
        tr.append(td);
      });
      tbody.append(tr);
    });
    corrTable.append(thead, tbody);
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
      defOpt.textContent = "Auto-match Official Filing (or Brief)";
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
      risk_profile: selectedRiskProfile(),
      hold_deadband: String(deadbandInput.value),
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
            risk_profile: reqObj.risk_profile,
            hold_deadband: Number(reqObj.hold_deadband),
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
          risk_profile: selectedRiskProfile(),
          llm_provider: providerSelect.value,
          allow_live_data: liveToggle.checked,
        }),
      });
      const pm = data.portfolio_metrics;
      const lw = data.covariance_shrinkage || {};
      const fx = data.fx_normalization || {};
      renderMetricBoxes(portfolioMetricsEl, [
        ["Expected Return", `${pm.expected_annual_return_pct.toFixed(2)}%`],
        ["Volatility (LW)", `${pm.annualized_volatility_pct.toFixed(2)}%`],
        ["Portfolio Sharpe", `${pm.sharpe_ratio.toFixed(3)}`],
        ["Gross / Net Exp.", `${pm.gross_exposure_pct}% / ${pm.net_exposure_pct}%`],
        ["Ledoit-Wolf δ", `${Number(lw.shrinkage_intensity || 0).toFixed(3)}`],
        ["FX Base", fx.applied ? `${data.base_currency} (${fx.source})` : data.base_currency],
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
          row.bl_posterior_return_pct !== null && row.bl_posterior_return_pct !== undefined
            ? `${row.bl_posterior_return_pct.toFixed(2)}%`
            : "—",
        ];
        cells.forEach((txt, idx) => {
          const td = document.createElement("td");
          if ([2, 4, 5, 6, 7].includes(idx)) td.className = "num";
          td.textContent = String(txt);
          tr.append(td);
        });
        portfolioTbody.append(tr);
      });

      const ab = data.ablation_backtest || {};
      ablationNoteEl.textContent = `${ab.note || ""} (${ab.dates?.length || 0} aligned days · ${ab.alignment_mode || ""})`;
      renderMultiLineChart(
        equityChartHost,
        ab.dates || [],
        [
          { label: "Multi-Agent", color: "#0d5bd9", width: 2.6, values: ab.equity_curves?.multi_agent || [] },
          { label: "Equal-Weight", color: "#6c757d", width: 2.0, values: ab.equity_curves?.equal_weight || [] },
          { label: "Fundamental-Only", color: "#16794c", width: 1.7, values: ab.equity_curves?.fundamental_only || [] },
          { label: "Valuation-Only", color: "#c92a2a", width: 1.7, values: ab.equity_curves?.valuation_only || [] },
        ],
        100.0,
        "Ablation equity curves indexed to 100"
      );

      ablationTbody.replaceChildren();
      (ab.summary || []).forEach((s) => {
        const tr = document.createElement("tr");
        [s.label, `${s.total_return_pct.toFixed(2)}%`, `${s.annualized_vol_pct.toFixed(2)}%`, s.sharpe_ratio.toFixed(3), `${s.max_drawdown_pct.toFixed(2)}%`].forEach((val, idx) => {
          const td = document.createElement("td");
          if (idx > 0) td.className = "num";
          td.textContent = val;
          tr.append(td);
        });
        ablationTbody.append(tr);
      });

      renderMultiLineChart(
        rollingSharpeHost,
        ab.dates || [],
        [
          { label: "Multi-Agent", color: "#0d5bd9", width: 2.3, values: ab.rolling_sharpe?.multi_agent || [] },
          { label: "Equal-Weight", color: "#6c757d", width: 1.8, values: ab.rolling_sharpe?.equal_weight || [] },
        ],
        0.0,
        `Rolling ${ab.rolling_window_days || 30}-day Sharpe ratio`
      );

      renderCorrelationMatrix(data.tickers || [], data.correlation_matrix || []);
      setFeedback(portfolioFeedback, `Constructed ${data.strategy} portfolio (${data.risk_profile_label}).`, "success");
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
