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
let scenario;
let curves;
const hestonForm = document.querySelector("#heston-form");
let pendingHeston;

async function updateHeston() {
  pendingHeston?.abort();
  const error = document.querySelector("#heston-error");
  error.hidden = true;
  for (const field of document.querySelectorAll("dd[id^='heston-']")) field.textContent = "—";
  if (!scenario || !hestonForm.checkValidity()) return;
  const controller = new AbortController();
  pendingHeston = controller;
  const inputs = new URLSearchParams(scenario);
  for (const [key, value] of new FormData(hestonForm)) inputs.set(key, value);
  try {
    const response = await fetch("/api/heston?" + inputs, {signal: controller.signal});
    const data = await response.json();
    if (controller.signal.aborted) return;
    if (!response.ok) throw new Error(data.error);
    for (const [key, value] of Object.entries(data)) showValue("heston-" + key, value);
  } catch (failure) {
    if (controller.signal.aborted) return;
    error.textContent = failure.message;
    error.hidden = false;
  }
}

hestonForm.addEventListener("submit", event => {
  event.preventDefault();
  updateHeston();
});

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
  if (isStrike && curve.spot !== curve.current) guides.push({axis: "x", value: curve.spot, color: "#FBBF24"});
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
    updateHeston();
    runHedge();

    const option = inputs.get("option_type");
    const strike = inputFormat.format(Number(inputs.get("strike")));
    const maturity = inputFormat.format(Number(inputs.get("maturity")));
    contract.textContent = `European ${option} | Spot ${inputFormat.format(Number(inputs.get("spot")))} | Strike ${strike} | ${maturity} yr | Rate ${inputs.get("rate")}% | Vol ${inputs.get("volatility")}%`;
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
const resizeObserver = new ResizeObserver(renderCurve);
resizeObserver.observe(priceChart);
updatePrices();

// The workspace switcher is presentation-only; forms and model state stay mounted.
const workspaceLinks = [...document.querySelectorAll("[data-view]")];
function activateWorkspace() {
  const requested = location.hash.slice(1);
  const active = workspaceLinks.some(link => link.dataset.view === requested) ? requested : "pricing";
  const descriptions = {
    pricing: ["Option pricing lab", "Compare valuation methods and measure price sensitivity."],
    heston: ["Stochastic volatility", "Price the active contract with mean-reverting stochastic variance."],
    hedging: ["Hedging experiment", "Compare hedging strategies and inspect their realized P&L."],
  };
  document.querySelector("#workspace-title").textContent = descriptions[active][0];
  document.querySelector("#workspace-description").textContent = descriptions[active][1];
  document.querySelectorAll("[data-workspace]").forEach(panel => {
    panel.hidden = panel.id !== active;
  });
  workspaceLinks.forEach(link => {
    if (link.dataset.view === active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (active === "pricing") requestAnimationFrame(renderCurve);
  if (active === "hedging" && hedgeData) requestAnimationFrame(() => { drawDistribution(); drawObservation(); });
}
workspaceLinks.forEach(link => link.addEventListener("click", event => {
  event.preventDefault();
  history.pushState(null, "", link.getAttribute("href"));
  activateWorkspace();
  window.scrollTo(0, 0);
}));
window.addEventListener("hashchange", activateWorkspace);
window.addEventListener("popstate", activateWorkspace);
activateWorkspace();
document.querySelector("#path-inspector").addEventListener("toggle", () => {
  if (hedgeData) requestAnimationFrame(drawObservation);
});
