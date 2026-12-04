const form = document.querySelector("#pricing-form");
const results = document.querySelector("#results");
const contract = document.querySelector("#contract");
const errorMessage = document.querySelector("#pricing-error");
const button = form.querySelector("button");
const priceFormat = new Intl.NumberFormat("en", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const inputFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 4 });
const percentFormat = new Intl.NumberFormat("en", {
  style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 4,
});
const curveMode = document.querySelector("#curve-mode");
const curveSlider = document.querySelector("#curve-position");
const priceChart = document.querySelector("#price-chart");
const hedgeForm = document.querySelector("#hedge-form");
const hedgeResults = document.querySelector("#hedge-results");
const pnlChart = document.querySelector("#pnl-chart");
const pathChart = document.querySelector("#path-chart");
let scenario;
let curves;
let experiment;
let pendingHedge;

function activeCurve() {
  return curveMode.querySelector("input:checked").value;
}

function resetCurve() {
  if (!curves) return;
  const curve = curves[activeCurve()];
  curveSlider.max = curve.x.length - 1;
  curveSlider.value = curve.x.indexOf(curve.current);
  renderCurve();
}

function renderCurve() {
  if (!curves) return;
  const variable = activeCurve();
  const curve = curves[variable];
  const position = Number(curveSlider.value);
  const selected = curve.x[position];
  const isStrike = variable === "strike";
  const formatX = value => isStrike ? inputFormat.format(value) : percentFormat.format(value / 100);
  const guides = [{axis: "x", value: curve.current}];
  if (isStrike && curve.spot !== curve.current) guides.push({axis: "x", value: curve.spot, color: "#b67746"});
  const dots = curve.series.map((line, index) => ({x: selected, y: line.values[position], series: index}));
  drawChart(priceChart, {
    ...curve, guides, dots, floor: 0,
    xLabel: isStrike ? "Strike price" : "Annualized volatility",
    xUnit: isStrike ? "" : "%",
  });
  showLegend(document.querySelector("#price-legend"), curve.series.map(line => line.label));
  const value = formatX(selected);
  const prices = curve.series.map(line => line.label + " " + priceFormat.format(line.values[position]));
  curveSlider.setAttribute("aria-valuetext", value + ", " + prices.join(", "));
  document.querySelector("#curve-reading").textContent = [value, ...prices].join(" · ");
  document.querySelector("#curve-note").textContent = isStrike
    ? `Selected strike ${formatX(curve.current)} · Spot ${formatX(curve.spot)}. The dashed lines mark these levels.`
    : `At ${formatX(curve.current)}, a one-percentage-point rise in volatility changes the price by ${priceFormat.format(curve.actual_change)}. Vega predicts ${priceFormat.format(curve.vega_change)}.`;
}

function renderHedgeCharts() {
  if (!experiment) return;
  drawChart(pnlChart, {
    ...experiment.distribution, xLabel: "Terminal P&L per option",
    yUnit: "%", floor: 0, guides: [{axis: "x", value: 0}],
  });
  const path = experiment.path;
  drawChart(pathChart, {
    x: path.time, series: [{values: path.spot}], xLabel: "Time in years",
    guides: [{axis: "y", value: path.strike}],
  });
}

async function runHedge() {
  if (!scenario || !hedgeForm.checkValidity()) return;
  pendingHedge?.abort();
  const controller = new AbortController();
  pendingHedge = controller;
  const inputs = new URLSearchParams(new FormData(hedgeForm));
  for (const key of ["spot", "strike", "maturity", "rate", "option_type"]) {
    inputs.set(key, scenario.get(key));
  }
  const error = document.querySelector("#hedge-error");
  const context = document.querySelector("#hedge-context");
  hedgeResults.setAttribute("aria-busy", "true");
  error.hidden = true;
  try {
    const response = await fetch("/api/hedge?" + inputs, {signal: controller.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (pendingHedge !== controller) return;
    if (!Number.isFinite(data.pricing_volatility) || !Number.isFinite(data.hedge_volatility)) {
      hedgeResults.hidden = true;
      throw new Error("The running server uses an older hedge calculation. Restart python -m demo.app, then reload this page.");
    }
    hedgeResults.hidden = false;
    experiment = {...data, distribution: histogram(data.pnl)};
    const rows = data.strategies.map(strategy => {
      const row = document.createElement("tr");
      const header = document.createElement("th");
      header.scope = "row";
      header.textContent = strategy.label;
      row.append(header);
      for (const value of [strategy.mean, strategy.std, strategy.example]) {
        row.insertCell().textContent = priceFormat.format(value);
      }
      return row;
    });
    document.querySelector("#hedge-statistics").replaceChildren(...rows);
    showLegend(document.querySelector("#hedge-legend"), data.strategies.map(strategy => strategy.label));
    const strike = inputFormat.format(Number(inputs.get("strike")));
    const maturity = inputFormat.format(Number(inputs.get("maturity")));
    context.textContent = `Short ${inputs.get("option_type")} · Strike ${strike} · ${maturity} yr · Sale premium ${priceFormat.format(data.premium)} at ${percentFormat.format(data.pricing_volatility)} pricing volatility · Realized ${inputs.get("realized")}% · Hedge volatility ${percentFormat.format(data.hedge_volatility)}`;
    const benchmark = document.querySelector("#hedge-benchmark");
    benchmark.hidden = !Number.isFinite(data.expected_pnl);
    if (!benchmark.hidden) {
      benchmark.textContent = `Expected P&L at expiry: ${priceFormat.format(data.expected_pnl)} for all three strategies. The fair premium under the simulated volatility is ${priceFormat.format(data.fair_premium)}. Hedging changes the spread of P&L across paths.`;
    }
    renderHedgeCharts();
  } catch (problem) {
    if (pendingHedge !== controller || problem.name === "AbortError") return;
    error.textContent = problem instanceof TypeError ? "Could not reach the simulation server." : problem.message;
    error.hidden = false;
    if (!experiment) context.textContent = "No simulation results available";
  } finally {
    if (pendingHedge === controller) hedgeResults.setAttribute("aria-busy", "false");
  }
}

function showValue(id, value) {
  document.getElementById(id).textContent = priceFormat.format(value === 0 ? 0 : value);
}

async function updatePrices() {
  const inputs = new URLSearchParams(new FormData(form));
  results.setAttribute("aria-busy", "true");
  button.disabled = true;
  errorMessage.hidden = true;

  try {
    const response = await fetch("/api/price?" + inputs);
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Unable to calculate prices.");
    }

    showValue("black-scholes", data.black_scholes);
    showValue("monte-carlo", data.monte_carlo.price);
    const crrNote = document.querySelector("#crr-note");
    if (data.crr === null) {
      document.querySelector("#crr").textContent = "—";
      crrNote.textContent = "500 steps are too few for these inputs.";
    } else {
      showValue("crr", data.crr);
      crrNote.textContent = "500 time steps";
    }

    const interval = data.monte_carlo.confidence_interval.map(value => priceFormat.format(value));
    document.querySelector("#confidence").textContent = interval.join(" to ");

    const greeks = data.greeks;
    showValue("delta", greeks.delta);
    showValue("gamma", greeks.gamma);
    showValue("theta", greeks.theta);
    showValue("vega", greeks.vega / 100);
    showValue("rho", greeks.rho / 100);

    curves = data.curves;
    resetCurve();
    scenario = inputs;
    runHedge();

    const option = inputs.get("option_type");
    const strike = inputFormat.format(Number(inputs.get("strike")));
    const maturity = inputFormat.format(Number(inputs.get("maturity")));
    contract.textContent = `European ${option} · Strike ${strike} · ${maturity} yr`;
  } catch (error) {
    if (contract.textContent === "Calculating…") {
      contract.textContent = "No prices available";
    }
    errorMessage.textContent = error instanceof TypeError
      ? "Could not reach the pricing server. Try again."
      : error.message;
    errorMessage.hidden = false;
  } finally {
    button.disabled = false;
    results.setAttribute("aria-busy", "false");
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  updatePrices();
});
curveMode.addEventListener("change", resetCurve);
curveSlider.addEventListener("input", renderCurve);
priceChart.addEventListener("pointermove", event => {
  if (!curves || event.pointerType !== "mouse") return;
  const curve = curves[activeCurve()];
  const bounds = priceChart.getBoundingClientRect();
  const plotWidth = bounds.width - chartInsets.left - chartInsets.right;
  const fraction = Math.max(0, Math.min(1, (event.clientX - bounds.left - chartInsets.left) / plotWidth));
  const target = curve.x[0] + fraction * (curve.x.at(-1) - curve.x[0]);
  const index = curve.x.reduce((closest, value, candidate) =>
    Math.abs(value - target) < Math.abs(curve.x[closest] - target) ? candidate : closest, 0);
  if (Number(curveSlider.value) === index) return;
  curveSlider.value = index;
  renderCurve();
});
hedgeForm.addEventListener("submit", event => {
  event.preventDefault();
  runHedge();
});
const resizeObserver = new ResizeObserver(entries => {
  if (entries.some(entry => entry.target === priceChart)) renderCurve();
  if (entries.some(entry => entry.target !== priceChart)) renderHedgeCharts();
});
for (const canvas of [priceChart, pnlChart, pathChart]) resizeObserver.observe(canvas);
updatePrices();
