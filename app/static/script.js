const META = window.META;
const ARC_LENGTH = Math.PI * 80;

const EXAMPLES = {
  low: { pregs: 1, plas: 89, pres: 66, skin: 23, test: 94, BMI: 28.1, pedi: 0.167, Age: 21 },
  high: { pregs: 6, plas: 168, pres: 74, skin: 35, test: 210, BMI: 38.0, pedi: 0.627, Age: 50 },
  partial: { pregs: 3, plas: 140, pres: "", skin: "", test: "", BMI: 35.0, pedi: 0.4, Age: 40 },
};

const $ = (sel) => document.querySelector(sel);
const form = $("#patient-form");
const result = $("#result");
const pct = (x) => `${Math.round(x * 100)} %`;

/* ---------- Onglets ---------- */
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab, .tab-panel").forEach((el) => el.classList.remove("active"));
    tab.classList.add("active");
    $(`#tab-${tab.dataset.tab}`).classList.add("active");
  });
});

/* ---------- Exemples ---------- */
document.querySelectorAll("[data-example]").forEach((btn) => {
  btn.addEventListener("click", () => {
    Object.entries(EXAMPLES[btn.dataset.example]).forEach(([name, value]) => {
      form.elements[name].value = value;
    });
    form.requestSubmit();
  });
});

form.addEventListener("reset", () => {
  result.classList.add("empty");
  result.querySelector(".result-body").hidden = true;
  showErrors([]);
});

/* ---------- Prédiction ---------- */
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = Object.fromEntries(new FormData(form).entries());
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      showErrors(data.errors || ["Erreur inattendue."]);
      return;
    }
    showErrors([]);
    renderResult(data);
  } catch (err) {
    showErrors(["Impossible de joindre le serveur."]);
  } finally {
    button.disabled = false;
  }
});

function showErrors(errors) {
  const box = $("#form-errors");
  box.hidden = errors.length === 0;
  box.innerHTML = errors.length ? `<ul>${errors.map((e) => `<li>${e}</li>`).join("")}</ul>` : "";
}

function riskColor(level) {
  return { faible: "var(--ok)", "modéré": "var(--warn)", "élevé": "var(--bad)" }[level];
}

function renderResult(data) {
  result.classList.remove("empty");
  result.querySelector(".result-body").hidden = false;

  // Jauge
  const fill = $("#gauge-fill");
  fill.style.strokeDasharray = ARC_LENGTH;
  fill.style.strokeDashoffset = ARC_LENGTH * (1 - data.probability);
  fill.style.stroke = riskColor(data.risk_level);
  const angle = Math.PI * data.threshold;
  const thr = $("#gauge-threshold");
  thr.setAttribute("x1", 100 - 66 * Math.cos(angle));
  thr.setAttribute("y1", 100 - 66 * Math.sin(angle));
  thr.setAttribute("x2", 100 - 94 * Math.cos(angle));
  thr.setAttribute("y2", 100 - 94 * Math.sin(angle));
  $("#proba").textContent = pct(data.probability);
  $("#thr").textContent = pct(data.threshold);

  const verdict = $("#verdict");
  verdict.className = `verdict ${data.risk_level}`;
  verdict.textContent = data.prediction
    ? `Risque ${data.risk_level} : dépistage du diabète recommandé`
    : "Risque faible selon le modèle";

  // Profil K-Means
  $("#cluster-name").textContent = data.cluster.name;
  $("#cluster-desc").textContent = data.cluster.description;
  $("#cluster-rate").textContent = pct(data.cluster.diabetes_rate);

  // Facteurs
  $("#factors").innerHTML = data.factors.map((f) => {
    const left = Math.min(98, Math.max(2, 25 + f.position * 50));
    const unit = f.unit ? ` ${f.unit}` : "";
    return `<li>
      <div class="factor-top"><span>${f.label}</span><b>${f.value}${unit}</b></div>
      <div class="track" title="Médianes : ${f.median_non_diabetic} / ${f.median_diabetic}${unit}">
        <span class="m ok"></span><span class="m bad"></span><span class="v" style="left:${left}%"></span>
      </div>
    </li>`;
  }).join("");

  const imputed = $("#imputed");
  imputed.hidden = data.imputed.length === 0;
  imputed.textContent = `Non renseigné, imputé par la médiane : ${data.imputed.join(", ")}.`;
}

/* ---------- Onglet modèle ---------- */
function renderBars(container, entries, { max, format, highlight }) {
  container.innerHTML = entries.map(([label, value]) => `
    <li class="bar-row ${label === highlight ? "best" : ""}">
      <span>${label}</span>
      <span class="bar"><span style="width:${Math.max(0, value / max) * 100}%"></span></span>
      <span class="val">${format(value)}</span>
    </li>`).join("");
}

const fieldLabels = Object.fromEntries(
  [...form.querySelectorAll(".field")].map((f) => [f.querySelector("input").name, f.querySelector(".field-label").firstChild.textContent.trim()])
);

const byValueDesc = (a, b) => b[1] - a[1];
const importance = Object.entries(META.feature_importance)
  .map(([k, v]) => [fieldLabels[k] || k, v])
  .sort(byValueDesc);
renderBars($("#importance-bars"), importance, {
  max: Math.max(...importance.map(([, v]) => v)),
  format: (v) => v.toFixed(3),
});

const cv = Object.entries(META.cv_comparison)
  .map(([name, m]) => [name, m.auc])
  .sort(byValueDesc);
renderBars($("#cv-bars"), cv, { max: 1, format: (v) => v.toFixed(3), highlight: META.model_name });
