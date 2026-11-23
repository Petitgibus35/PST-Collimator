const CENTER = { x: 380, y: 380 };
const PRIMARY_RADIUS = 285;
const SECONDARY_RADIUS = 108;
const PRIMARY_SCREW_RADIUS = 49;
const SECONDARY_SCREW_RADIUS = 36;
const ARROW_GAP = 13;
const POLL_INTERVAL_MS = 1200;
const IS_FILE_PAGE = window.location.protocol === "file:";

const DEFAULT_JSON_URL = "outputs/collimation.json";
const FALLBACK_URLS = ["outputs/collimation.json", "collimation.json"];

const DEFAULT_ANGLES = {
  P_bas: 90,
  P_gauche: 210,
  P_droite: 330,
  S_bas: 90,
  S_gauche: 210,
  S_droite: 330
};

const els = {
  subtitle: document.getElementById("subtitle"),
  scoreBadge: document.getElementById("scoreBadge"),
  screws: document.getElementById("screws"),
  metricGrid: document.getElementById("metricGrid"),
  warningBox: document.getElementById("warningBox"),
  status: document.getElementById("status")
};

let currentSource = getInitialJsonUrl();
let pollTimer = null;

function getInitialJsonUrl() {
  const params = new URLSearchParams(window.location.search);
  return params.get("json") || DEFAULT_JSON_URL;
}

function screwDisplayName(id) {
  return String(id ?? "?").replace(/^[PS][_-]/i, "");
}

function mirrorForScrew(id, label = "") {
  return /^S/i.test(id) || /secondaire/i.test(label) ? "secondary" : "primary";
}

function asNumber(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pointOnCircle(centerX, centerY, radius, angleDegrees) {
  const angle = (angleDegrees * Math.PI) / 180;
  return {
    x: centerX + radius * Math.cos(angle),
    y: centerY + radius * Math.sin(angle)
  };
}

function statusLabel(status) {
  const labels = {
    excellent: "Excellent",
    good: "Bon",
    acceptable: "Acceptable",
    poor: "A regler",
    partial: "A verifier",
    ok: "Bon",
    adjust: "A regler"
  };
  return labels[status] || "Indisponible";
}

function formatPixels(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${number.toFixed(2)} px` : "n/a";
}

function normalizeData(data) {
  const screws = Array.isArray(data.screws) ? data.screws : [];
  return {
    title: data.title || "Reglage des vis de collimation",
    metrics: data.metrics || null,
    screws: screws.map((screw) => {
      const id = String(screw.id ?? screw.screw ?? "?");
      const mirror = mirrorForScrew(id, screw.label);
      return {
        id,
        mirror,
        direction: screw.direction || null,
        angle: asNumber(
          screw.angle_deg_image,
          DEFAULT_ANGLES[id] ?? (mirror === "secondary" ? 90 : 90)
        )
      };
    })
  };
}

function arrowArc(x, y, radius, clockwise) {
  const sweepDegrees = 130;
  const startAngle = -90;
  const endAngle = clockwise
    ? startAngle + sweepDegrees
    : startAngle - sweepDegrees;
  const start = pointOnCircle(x, y, radius, startAngle);
  const end = pointOnCircle(x, y, radius, endAngle);
  return `M ${start.x} ${start.y} A ${radius} ${radius} 0 0 ${clockwise ? 1 : 0} ${end.x} ${end.y}`;
}

function renderScrews(model) {
  els.screws.innerHTML = "";

  model.screws.forEach((screw) => {
    const secondary = screw.mirror === "secondary";
    const orbit = secondary ? SECONDARY_RADIUS : PRIMARY_RADIUS;
    const radius = secondary ? SECONDARY_SCREW_RADIUS : PRIMARY_SCREW_RADIUS;
    const position = pointOnCircle(CENTER.x, CENTER.y, orbit, screw.angle);
    const hasDirection = ["clockwise", "counterclockwise"].includes(screw.direction);
    const clockwise = screw.direction === "clockwise";

    const fill = !hasDirection
      ? "var(--neutral-fill)"
      : clockwise
        ? "var(--cw-fill)"
        : "var(--ccw-fill)";
    const stroke = !hasDirection
      ? "var(--neutral-stroke)"
      : clockwise
        ? "var(--cw-stroke)"
        : "var(--ccw-stroke)";
    const textColor = !hasDirection
      ? "var(--neutral-stroke)"
      : clockwise
        ? "var(--cw-text)"
        : "var(--ccw-text)";

    const guide = document.createElementNS("http://www.w3.org/2000/svg", "line");
    guide.setAttribute("x1", CENTER.x);
    guide.setAttribute("y1", CENTER.y);
    guide.setAttribute("x2", position.x);
    guide.setAttribute("y2", position.y);
    guide.setAttribute("stroke", secondary ? "#e7b984" : "#d8d0c1");
    guide.setAttribute("stroke-width", "1.4");
    guide.setAttribute("stroke-dasharray", secondary ? "2,7" : "5,7");
    els.screws.appendChild(guide);

    const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const marker = clockwise ? "url(#arrowCW)" : "url(#arrowCCW)";
    const arc = hasDirection
      ? `<path d="${arrowArc(position.x, position.y, radius + ARROW_GAP, clockwise)}" fill="none" stroke="${stroke}" stroke-width="4" marker-end="${marker}"/>`
      : "";
    const mirrorLabel = secondary ? "secondaire" : "primaire";
    group.innerHTML = `
      ${arc}
      <circle cx="${position.x}" cy="${position.y}" r="${radius}" fill="${fill}" stroke="${stroke}" stroke-width="2.5"/>
      <text x="${position.x}" y="${position.y - 7}" text-anchor="middle" class="screw-text" fill="${textColor}">${escapeHtml(screwDisplayName(screw.id))}</text>
      <text x="${position.x}" y="${position.y + 13}" text-anchor="middle" class="screw-value" fill="${textColor}">${hasDirection ? "sens" : "-"}</text>
      <text x="${position.x}" y="${position.y + radius + 20}" text-anchor="middle" class="screw-note" fill="${textColor}">${mirrorLabel}</text>
    `;
    els.screws.appendChild(group);
  });
}

function metricCard(label, value) {
  return `<div class="metric-card"><span class="metric-label">${escapeHtml(label)}</span><span class="metric-value">${escapeHtml(value)}</span></div>`;
}

function renderMetrics(model) {
  const metrics = model.metrics;
  const score = metrics ? asNumber(metrics.score_100, null) : null;
  const status = metrics?.status;

  els.scoreBadge.textContent = score === null ? "--" : Math.round(score);
  els.scoreBadge.className = "score-badge";
  if (score !== null) {
    els.scoreBadge.classList.add(score >= 80 ? "good" : score >= 55 ? "warn" : "bad");
  }

  els.metricGrid.innerHTML = [
    metricCard("Statut", statusLabel(status)),
    metricCard("Score", score === null ? "n/a" : `${score.toFixed(1)} / 100`),
    metricCard("Decalage primaire", formatPixels(metrics?.primary_offset_px)),
    metricCard("Decalage secondaire", formatPixels(metrics?.secondary_offset_px)),
    metricCard("Rayon detecte", formatPixels(metrics?.outer_radius_px))
  ].join("");
}

function renderAll(data) {
  const model = normalizeData(data);
  els.subtitle.textContent = model.title;
  renderScrews(model);
  renderMetrics(model);
  els.warningBox.textContent = "Tourne les vis progressivement, puis reprends une image pour verifier.";
}

function setStatus(message, isError = false) {
  els.status.textContent = message;
  els.status.classList.toggle("error", Boolean(isError));
}

async function fetchJson(url) {
  if (IS_FILE_PAGE) {
    throw new Error("lance le serveur local avec python -m http.server 8000");
  }

  const separator = url.includes("?") ? "&" : "?";
  const response = await fetch(`${url}${separator}_=${Date.now()}`, { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function loadFromUrl(url, allowFallback = false) {
  const candidates = allowFallback
    ? [url, ...FALLBACK_URLS.filter((candidate) => candidate !== url)]
    : [url];
  let lastError = null;

  for (const candidate of candidates) {
    try {
      const data = await fetchJson(candidate);
      currentSource = candidate;
      renderAll(data);
      setStatus(`Mis a jour a ${new Date().toLocaleTimeString()}`);
      return;
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError || new Error("rapport indisponible");
}

async function loadData() {
  try {
    await loadFromUrl(currentSource, true);
  } catch (error) {
    setStatus(`Erreur de chargement : ${error.message}`, true);
  }
}

function startPolling() {
  if (IS_FILE_PAGE || POLL_INTERVAL_MS <= 0 || pollTimer) return;
  pollTimer = setInterval(loadData, POLL_INTERVAL_MS);
}

if (IS_FILE_PAGE) {
  els.subtitle.textContent = "Serveur local requis";
  setStatus("Lance python -m http.server 8000 puis ouvre http://localhost:8000/collimation.html", true);
} else {
  loadData();
  startPolling();
}
