const hedgeForm = document.querySelector("#hedge-form");
const hedgeModel = hedgeForm.elements.model;
const hedgeResults = document.querySelector("#hedge-results");
const hedgeStatus = document.querySelector("#hedge-context");
const hedgeError = document.querySelector("#hedge-error");
const pathPicker = document.querySelector("#path-index");
const strategyPicker = document.querySelector("#hedge-strategy");
const observation = document.querySelector("#ledger-position");
const ledgerBody = document.querySelector("#trade-ledger");
const histogramMode = document.querySelector("#histogram-mode");
const pnlChart = document.querySelector("#pnl-chart");
let hedgeRequest;
let hedgeData;

function configureHedge() {
  const model = hedgeModel.value;
  const compare = model === "compare";
  const daily = hedgeForm.elements.steps.lastElementChild;
  daily.hidden = daily.disabled = !compare;
  if (!compare && daily.selected) hedgeForm.elements.steps.value = "12";
  document.querySelector("#steps-label").textContent = compare ? "Shared hedge intervals" : "Coarse hedge intervals";
  for (const name of ["volatility", "realized", "assumed"]) {
    const field = hedgeForm.elements[name];
    field.disabled = compare || model === "heston" || (model === "matched" && name !== "volatility");
    field.closest("label").hidden = field.disabled;
  }
  document.querySelector("#volatility-label").textContent =
    model === "matched" ? "Volatility (%)" : "Pricing volatility (%)";
  document.querySelector("#model-help").textContent = {
    matched: "Use one volatility for the sale price, simulated stock and hedge. Compare the effect of trading frequency.",
    mismatch: "Pricing volatility sets the sale premium. Simulated volatility drives the stock and option marks. Hedge volatility sets the delta.",
    heston: "Use the inputs in Heston pricing for both the market and the hedge. The trader observes current variance and computes delta at fixed variance.",
    compare: "Reprice the same Heston option at every trade. Black–Scholes uses the quote’s implied volatility. Heston delta holds variance fixed. The minimum-variance hedge adjusts for correlated stock and variance shocks.",
  }[model];
}

function clearHedge(message) {
  hedgeRequest?.abort();
  hedgeResults.hidden = true;
  hedgeData = null;
  hedgeStatus.textContent = message;
  hedgeError.hidden = true;
  hedgeResults.setAttribute("aria-busy", "false");
}

function drawDistribution() {
  if (hedgeData.model === "compare") return;
  const selected = Number(strategyPicker.value);
  const single = histogramMode.value === "single";
  const samples = single ? [hedgeData.pnl[selected]] : hedgeData.pnl;
  const labels = hedgeData.strategies.map(strategy => strategy.label);
  drawChart(pnlChart, {
    ...histogram(samples), xLabel: "Terminal P&L per option",
    yLabel: "Share of paths", yUnit: "%", floor: 0, guides: [{axis: "x", value: 0}],
  });
  showLegend(document.querySelector("#hedge-legend"), single ? [labels[selected]] : labels);
}

const pathFigures = [
  ["spot", "Stock price and strike"],
  ["option", "Option value"],
  ["shares", "Shares held"],
  ["cash", "Cash balance"],
  ["portfolio", "Stock and cash portfolio"],
  ["pnl", "Cumulative P&L"],
].map(([key, title]) => {
  const figure = document.createElement("figure");
  const caption = document.createElement("figcaption");
  const value = document.createElement("output");
  const canvas = document.createElement("canvas");
  canvas.className = "chart";
  canvas.id = ({spot: "path-chart", pnl: "cumulative-chart"})[key] ?? key + "-chart";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", title + " over time");
  caption.append(title, value);
  figure.append(caption, canvas);
  document.querySelector("#path-charts").append(figure);
  return {key, value, canvas};
});

function renderComparison(data) {
  const baseline = data.strategies[0].example;
  const intervals = data.strategies[0].ledger.length - 1;
  document.querySelector("#comparison-note").textContent =
    `All three hedges share the sale premium, settlement and ${intervals} trading intervals. Differences are in currency units per option.` +
    (data.iv_failures ? ` On ${data.iv_failures} dates implied volatility was unavailable. The Black–Scholes hedge kept its previous position, starting from zero.` : "");
  const rows = data.strategies.map((strategy, i) => {
    const row = document.createElement("tr");
    const header = document.createElement("th");
    header.scope = "row";
    header.textContent = strategy.label;
    row.append(header);
    for (const value of [strategy.ledger[0].shares, strategy.trading_gain, strategy.example]) {
      row.insertCell().textContent = priceFormat.format(value);
    }
    const gap = strategy.example - baseline;
    row.insertCell().textContent = i === 0 ? "Baseline" :
      (Math.abs(gap) < .00005 ? "0.0000" : (gap > 0 ? "+" : "") + priceFormat.format(gap));
    return row;
  });
  document.querySelector("#comparison-rows").replaceChildren(...rows);
  showLegend(document.querySelector("#comparison-legend"), data.strategies.map(s => s.label));
}

function drawObservation() {
  const index = Number(observation.value);
  const ledger = hedgeData.strategies[strategyPicker.value].ledger;
  const row = ledger[index];
  if (hedgeData.model === "compare") {
    drawChart(document.querySelector("#comparison-chart"), {
      x: ledger.map(point => point.time),
      series: hedgeData.strategies.map(s => ({values: s.ledger.map(point => point.pnl)})),
      dots: hedgeData.strategies.map((s, series) => ({x: row.time, y: s.ledger[index].pnl, series})),
      guides: [{axis: "x", value: row.time}, {axis: "y", value: 0}],
      xLabel: "Time in years", yLabel: "Cumulative P&L",
    });
  }
  document.querySelector("#ledger-date").textContent = priceFormat.format(row.time) + " yr";
  ledgerBody.querySelector("[aria-current]")?.removeAttribute("aria-current");
  ledgerBody.rows[index].setAttribute("aria-current", "true");
  for (const {key, value, canvas} of pathFigures) {
    value.textContent = priceFormat.format(row[key]);
    const guides = [{axis: "x", value: row.time}];
    let x = ledger.map(point => point.time);
    let values = ledger.map(point => point[key]);
    if (key === "spot") {
      x = hedgeData.path.time;
      values = hedgeData.path.spot;
      guides.push({axis: "y", value: hedgeData.path.strike, color: "#FBBF24"});
    } else if (key === "pnl") {
      guides.push({axis: "y", value: 0});
    } else if (key === "shares") {
      // Holdings change only when the trader rebalances.
      x = ledger.flatMap((point, i) => i ? [point.time, point.time] : [point.time]);
      values = ledger.flatMap((point, i) => i ? [ledger[i - 1].shares, point.shares] : [point.shares]);
    }
    drawChart(canvas, {
      x, series: [{values}], guides, xLabel: "Time in years",
      yLabel: key === "shares" ? "Shares" : "Currency units",
      dots: [{x: row.time, y: row[key], series: 0}],
    });
  }
}

function renderStrategy(preserveDate = false) {
  const strategy = hedgeData.strategies[strategyPicker.value];
  const breakdown = [
    ["Sale premium", hedgeData.premium],
    ["Premium interest", hedgeData.premium_at_expiry - hedgeData.premium],
    ["Trading gain", strategy.trading_gain],
    ["Payoff paid", -hedgeData.payoff],
    ["Terminal P&L", strategy.example],
  ];
  document.querySelector("#pnl-breakdown").replaceChildren(...breakdown.map(([title, amount]) => {
    const item = document.createElement("div");
    const term = document.createElement("dt");
    const value = document.createElement("dd");
    term.textContent = title;
    value.textContent = priceFormat.format(Math.abs(amount) < 0.00005 ? 0 : amount);
    item.append(term, value);
    return item;
  }));
  ledgerBody.replaceChildren(...strategy.ledger.map(point => {
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = priceFormat.format(point.time);
    row.append(heading);
    for (const key of ["spot", "option", "delta", "trade", "shares", "cash", "portfolio", "pnl"]) {
      row.insertCell().textContent = point[key] === null ? "—" : priceFormat.format(point[key]);
    }
    return row;
  }));
  observation.max = strategy.ledger.length - 1;
  if (!preserveDate) observation.value = 0;
  document.querySelector(".ledger").scrollTop = 0;
  drawDistribution();
  drawObservation();
}

function renderHedge(inputs) {
  const data = hedgeData;
  hedgeStatus.textContent = [
    "Short " + inputs.get("option_type"), "Spot " + inputs.get("spot"),
    "Strike " + inputs.get("strike"), inputs.get("maturity") + " yr",
    "Rate " + inputs.get("rate") + "%", "Sale premium " + priceFormat.format(data.premium),
  ].join(" · ");
  const comparing = data.model === "compare";
  document.querySelector("#sample-results").hidden = comparing;
  document.querySelector("#comparison").hidden = !comparing;
  if (comparing) {
    document.querySelector("#path-inspector").open = true;
    renderComparison(data);
  }
  else renderSample(data);
  renderPath(data);
}

function renderSample(data) {
  document.querySelector("#sample-heading").textContent =
    "Results across " + data.n_paths.toLocaleString("en") + " paths";
  const expectation = priceFormat.format(data.expected_pnl);
  document.querySelector("#hedge-benchmark").textContent =
    "Fair premium " + priceFormat.format(data.fair_premium) +
    " · Expected P&L " + expectation + " for all strategies under risk-neutral pricing." +
    (data.model === "heston" ? " The simulated paths use a time grid that can introduce bias." : "");
  document.querySelector("#path-column").textContent = "Path " + data.path_index + " P&L";
  document.querySelector("#hedge-statistics").replaceChildren(...data.strategies.map(strategy => {
    const row = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = strategy.label;
    row.append(label);
    for (const [index, metric] of [strategy.mean, strategy.std, strategy.rmse].entries()) {
      const cell = row.insertCell();
      cell.textContent = priceFormat.format(metric);
      if (index === 2) {
        cell.classList.add("rmse-column");
        if (strategy.rmse === Math.min(...data.strategies.map(item => item.rmse))) cell.classList.add("rmse-best");
      }
    }
    row.insertCell().textContent = percentFormat.format(strategy.loss_probability);
    row.insertCell().textContent = priceFormat.format(strategy.example);
    return row;
  }));
}

function renderPath(data) {
  pathPicker.max = data.n_paths;
  pathPicker.value = data.path_index;
  document.querySelector("#path-count").textContent = "of " + data.n_paths.toLocaleString("en");
  document.querySelector("#path-prev").disabled = data.path_index === 1;
  document.querySelector("#path-next").disabled = data.path_index === data.n_paths;
  const selected = strategyPicker.value || "1";
  strategyPicker.replaceChildren(...data.strategies.map((strategy, i) => new Option(strategy.label, i)));
  strategyPicker.value = selected;
  document.querySelector("#path-status").textContent =
    "Path " + data.path_index + " · Terminal spot " + priceFormat.format(data.path.spot.at(-1)) +
    " · Strike " + priceFormat.format(data.path.strike) + " (dashed horizontal line). Option marks use the simulated market model.";
  hedgeResults.hidden = false;
  renderStrategy();
}

async function runHedge(path = pathPicker.valueAsNumber || 1) {
  const usesHeston = ["heston", "compare"].includes(hedgeModel.value);
  if (usesHeston && path > 512) path = 1;
  if (hedgeData && path !== hedgeData.path_index) {
    hedgeRequest?.abort();
    document.querySelector("#path-status").textContent =
      "Loading path " + path + "… Showing path " + hedgeData.path_index + " until it loads.";
  } else {
    clearHedge("Running the experiment…");
  }
  if (!scenario || !hedgeForm.checkValidity()) {
    hedgeStatus.textContent = "Check your inputs and calculate prices before running the experiment.";
    return;
  }
  const inputs = new URLSearchParams(new FormData(hedgeForm));
  const current = new FormData(document.querySelector("#pricing-form"));
  for (const key of ["spot", "strike", "maturity", "rate", "option_type"]) {
    if (current.get(key) !== scenario.get(key)) {
      clearHedge("Calculate prices above to update the contract.");
      return;
    }
    inputs.set(key, scenario.get(key));
  }
  inputs.set("path", path);
  if (usesHeston) {
    const parameters = document.querySelector("#heston-form");
    if (!parameters.checkValidity()) {
      hedgeStatus.textContent = "Check the Heston parameters above.";
      return;
    }
    for (const [key, value] of new FormData(parameters)) inputs.set(key, value);
  }
  const controller = new AbortController();
  hedgeRequest = controller;
  hedgeResults.setAttribute("aria-busy", "true");
  try {
    const response = await fetch("/api/hedge?" + inputs, {signal: controller.signal});
    const data = await response.json();
    if (controller.signal.aborted) return;
    if (!response.ok) throw new Error(data.error);
    if (!data.strategies?.every(strategy => strategy.ledger?.length)) {
      throw new Error("Restart python -m demo.app to load the updated hedge ledger.");
    }
    hedgeData = data;
    renderHedge(inputs);
  } catch (problem) {
    if (controller.signal.aborted) return;
    clearHedge("");
    hedgeError.textContent = problem.message;
    hedgeError.hidden = false;
  } finally {
    if (hedgeRequest === controller) hedgeResults.setAttribute("aria-busy", "false");
  }
}

configureHedge();
hedgeForm.addEventListener("input", () => {
  configureHedge();
  clearHedge("Run the experiment to apply these settings.");
});
hedgeForm.addEventListener("submit", event => {
  event.preventDefault();
  runHedge();
});
document.querySelector("#heston-form").addEventListener("input", () => {
  if (["heston", "compare"].includes(hedgeModel.value)) clearHedge("Run the experiment to apply the Heston parameters.");
});
document.querySelector("#pricing-form").addEventListener("input", () => {
  clearHedge("Calculate prices above to update the contract.");
});
strategyPicker.addEventListener("change", () => renderStrategy(hedgeData.model === "compare"));
histogramMode.addEventListener("change", drawDistribution);
observation.addEventListener("input", drawObservation);
ledgerBody.addEventListener("click", event => {
  const row = event.target.closest("tr");
  if (row) {
    observation.value = row.sectionRowIndex;
    drawObservation();
  }
});
pathPicker.addEventListener("change", () => {
  if (pathPicker.reportValidity()) runHedge(pathPicker.valueAsNumber);
  else pathPicker.value = hedgeData.path_index;
});
document.querySelector("#path-prev").addEventListener("click", () => runHedge(hedgeData.path_index - 1));
document.querySelector("#path-next").addEventListener("click", () => runHedge(hedgeData.path_index + 1));
new ResizeObserver(() => {
  if (hedgeData) {
    drawDistribution();
    drawObservation();
  }
}).observe(document.querySelector("#hedging"));
