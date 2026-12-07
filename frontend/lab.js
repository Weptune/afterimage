const id = name => document.getElementById(name);
const names = ["Forward", "Back", "Left", "Right", "Wait"];
let data, liveMode, active = false, busy = false, timer, action = 0, seeking = false;

function animateState(name, values) {
  const canvas = id(name);
  const context = canvas.getContext("2d");
  const {width, height} = canvas;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#332a3c";
  context.fillRect(0, height / 2, width, 1);
  if (!values?.length) return;
  const cell = width / values.length;
  values.forEach((value, i) => {
    const amplitude = Math.min(Math.abs(value), 1) * (height / 2 - 2);
    context.fillStyle = value < 0 ? "#8780a9" : "#d5b4f3";
    context.fillRect(i * cell, value < 0 ? height / 2 : height / 2 - amplitude, Math.max(1, cell - 1), amplitude);
  });
}

function show(payload) {
  data = payload;
  liveMode = data.live_mode ?? data.mode;
  document.body.dataset.mode = liveMode;
  document.querySelectorAll("[data-mode]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.mode === liveMode));
  });
  const connected = data.live_input ?? data.observation_input;
  id("signal").textContent = connected ? "Observation input connected" :
    liveMode === "dream" ? "Observation input disconnected" : "Simulator view · model idle";
  id("checkpoint-label").textContent = data.checkpoint.name;
  id("device").textContent = data.device;
  id("training").textContent = data.training;
  id("online").textContent = data.online_learning ? "On" : "Off";
  const horizon = data.horizon ?? 0;
  id("horizon").textContent = data.mode === "dream" ? `${horizon} step${horizon === 1 ? "" : "s"}` : horizon ? "1 step" : "—";
  id("action").textContent = names[data.action] ?? "—";
  id("model-label").textContent = data.mode === "dream" ? "Imagination" : "Prediction";
  id("experiment").textContent = data.viewing_history ? `${data.experiment} · reviewing ${data.mode}` : data.experiment;
  id("resolution").textContent = `${data.shape[1]} × ${data.shape[0]}`;
  id("inference").textContent = data.latency_ms == null ? "—" : `${data.latency_ms.toFixed(1)} ms`;
  id("error-label").textContent = data.metrics ? `MAE ${data.metrics.mae.toFixed(3)}` : "[0, 1]";
  id("frame-count").textContent = `${data.step ?? 0} / ${data.frame_count}`;
  id("timeline").max = data.frame_count;
  id("timeline").value = data.step ?? 0;
  id("checkpoint").value = data.checkpoint.name;
  ["real", "predicted", "error"].forEach(key => {
    id(key).hidden = !data[key];
    if (data[key]) id(key).src = data[key];
  });
  id("no-model").hidden = Boolean(data.predicted);
  id("no-error").hidden = Boolean(data.error);
  id("no-model").textContent = liveMode === "reality" ? "Model idle in Reality" : "Step to see a prediction";
  id("latent-count").textContent = data.memory ? `${data.latent.length} z / ${data.memory.length} h` : "—";
  animateState("latent", data.latent);
  animateState("memory", data.memory);
}

async function request(command, fields = {}) {
  if (busy) return;
  busy = true;
  try {
    const response = await fetch("/api/command", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({command, ...fields}),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error);
    show(payload);
    id("feedback").textContent = payload.saved ? `Saved ${payload.saved}` : "";
  } catch (error) {
    pause();
    id("feedback").textContent = error.message;
  } finally {
    busy = false;
  }
}

function pause() {
  active = false;
  clearTimeout(timer);
  id("play").textContent = "Play";
}

function limit() {
  return Math.min(100, Math.max(1, Number(id("limit").value) || 100));
}

async function tick() {
  if (!active) return;
  if (seeking && data.step < data.frame_count) {
    await request("seek", {index: data.step + 1});
    if (data.step === data.frame_count) pause();
  } else {
    await request("step", {action, limit: limit()});
  }
  if (active) timer = setTimeout(tick, 1000 / Number(id("speed").value));
}

function play() {
  if (!data) return;
  if (active) return pause();
  active = true;
  if (data.step === data.frame_count) seeking = false;
  id("play").textContent = "Pause";
  tick();
}

function move(selected) {
  action = selected;
  seeking = false;
  request("step", {action, limit: limit()});
}

function reset() {
  pause();
  seeking = false;
  request("reset", {seed: Number(id("seed").value)});
}

id("play").onclick = play;
id("step").onclick = () => move(action);
id("reset").onclick = reset;
id("seed").onchange = reset;
id("checkpoint").onchange = () => {
  pause();
  seeking = false;
  id("seed").value = 901;
  request("load", {checkpoint: id("checkpoint").value});
};
id("save").onclick = () => request("save");
id("timeline").oninput = () => {
  pause();
  seeking = true;
  request("seek", {index: Number(id("timeline").value)});
};
id("run-branch").onclick = () => {
  pause();
  seeking = true;
  request("branch", {action: Number(id("branch").value), limit: limit()});
};
document.querySelectorAll("[data-action]").forEach(button => button.onclick = () => move(Number(button.dataset.action)));
document.querySelectorAll("button[data-mode]").forEach(button => button.onclick = () => {
  pause();
  seeking = false;
  request("mode", {mode: button.dataset.mode});
});
document.addEventListener("keydown", event => {
  if (event.target.closest("button, input, select") || event.altKey || event.ctrlKey || event.metaKey) return;
  const handler = {
    w: () => move(0), s: () => move(1), a: () => move(2), d: () => move(3),
    " ": play, ".": () => move(action), r: reset,
  }[event.key.toLowerCase()];
  if (handler) {
    event.preventDefault();
    handler();
  }
});
fetch("/api/state").then(response => response.json()).then(payload => {
  payload.checkpoints.forEach(name => id("checkpoint").append(new Option(name, name)));
  show(payload);
}).catch(error => { id("feedback").textContent = error.message; });
