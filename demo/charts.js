const chartColors = ["#38BDF8", "#FBBF24", "#A78BFA"];
const axisNumber = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 2 });
const chartInsets = { left: 48, right: 18, top: 16, bottom: 40 };

function drawChart(canvas, { x, series, xLabel, yLabel, yUnit = "", xUnit = "", guides = [], dots = [], floor }) {
  const width = Math.max(canvas.clientWidth, 1);
  const height = Math.max(canvas.clientHeight, 1);
  const density = window.devicePixelRatio || 1;
  canvas.width = width * density;
  canvas.height = height * density;
  const context = canvas.getContext("2d");
  context.scale(density, density);

  const { right, top, bottom } = chartInsets;
  const left = chartInsets.left + (yLabel ? 18 : 0);
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  if (plotWidth < 1 || plotHeight < 1) return;

  const minX = x[0];
  const maxX = x.at(-1);
  const values = series.flatMap(line => line.values).concat(guides.filter(guide => guide.axis === "y").map(guide => guide.value));
  let minY = floor ?? Math.min(...values);
  let maxY = Math.max(...values);
  if (maxY <= minY + 1e-10) {
    const pad = Math.max(0.1, Math.abs(minY) * 0.05);
    if (floor === undefined) minY -= pad;
    maxY += pad;
  }
  const mapX = value => left + (value - minX) / (maxX - minX) * plotWidth;
  const mapY = value => top + (maxY - value) / (maxY - minY) * plotHeight;
  const baseline = top + plotHeight;
  const ticks = width < 400 ? 3 : 4;

  context.font = "11px Consolas, monospace";
  context.fillStyle = "#9CAFC5";
  context.strokeStyle = "#293B50";
  for (let tick = 0; tick <= ticks; tick++) {
    const fraction = tick / ticks;
    const yValue = minY + fraction * (maxY - minY);
    const y = mapY(yValue);
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(width - right, y);
    context.stroke();
    context.textAlign = "right";
    context.fillText(axisNumber.format(yValue) + yUnit, left - 6, y + 4);

    const xValue = minX + fraction * (maxX - minX);
    context.textAlign = "center";
    context.fillText(axisNumber.format(xValue) + xUnit, mapX(xValue), baseline + 15);
  }
  context.fillText(xLabel, left + plotWidth / 2, height - 5);
  if (yLabel) {
    context.save();
    context.translate(12, top + plotHeight / 2);
    context.rotate(-Math.PI / 2);
    context.fillText(yLabel, 0, 0);
    context.restore();
  }

  for (const guide of guides) {
    context.beginPath();
    context.strokeStyle = guide.color ?? "#8296B0";
    context.setLineDash([4, 4]);
    if (guide.axis === "y") {
      context.moveTo(left, mapY(guide.value));
      context.lineTo(width - right, mapY(guide.value));
    } else {
      context.moveTo(mapX(guide.value), top);
      context.lineTo(mapX(guide.value), baseline);
    }
    context.stroke();
  }
  context.setLineDash([]);

  series.forEach((line, index) => {
    context.beginPath();
    context.strokeStyle = line.color ?? chartColors[index];
    context.lineWidth = 2;
    line.values.forEach((value, position) => {
      if (position === 0) context.moveTo(mapX(x[position]), mapY(value));
      else context.lineTo(mapX(x[position]), mapY(value));
    });
    context.stroke();
  });
  dots.forEach(dot => {
    context.fillStyle = chartColors[dot.series];
    context.beginPath();
    context.arc(mapX(dot.x), mapY(dot.y), 4, 0, 2 * Math.PI);
    context.fill();
    context.strokeStyle = "#0B1220";
    context.lineWidth = 2;
    context.stroke();
  });
}

function showLegend(container, labels) {
  container.replaceChildren(...labels.map((label, index) => {
    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.backgroundColor = chartColors[index];
    swatch.setAttribute("aria-hidden", "true");
    item.append(swatch, label);
    return item;
  }));
}

function histogram(samples) {
  const values = samples.flat();
  const low = Math.min(0, ...values);
  const high = Math.max(0, low + 1e-8, ...values);
  const bins = 44;
  const step = (high - low) / bins;
  const edges = Array.from({length: bins + 1}, (_, index) => low + index * step);
  return {
    x: edges.slice(0, -1).flatMap((edge, index) => [edge, edges[index + 1]]),
    series: samples.map(sample => {
      const counts = Array(bins).fill(0);
      for (const value of sample) counts[Math.min(bins - 1, Math.floor((value - low) / step))]++;
      return { values: counts.flatMap(count => {
        const percent = 100 * count / sample.length;
        return [percent, percent];
      }) };
    }),
  };
}
