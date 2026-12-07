const el = name => document.getElementById(name);
const recordings = window.AFTERIMAGE;
const actions = ["forward", "backward", "left", "right", "wait"];
const panels = ["real", "predicted", "error"];
let image, data, running, requestId = 0;

const repository = document.querySelector('meta[name="afterimage-repository"]').content.trim();
if (/^https:\/\/github\.com\/[\w.-]+\/[\w.-]+\/?$/.test(repository)) {
  el("project-repository").querySelector("a").href = repository;
  el("project-repository").hidden = false;
}

function frame() {
  if (!image || !data) return;
  const index = Number(el("scrub").value) - 1;
  panels.forEach((name, panel) => {
    const canvas = el(name);
    canvas.width = data.width;
    canvas.height = data.height;
    const context = canvas.getContext("2d");
    context.imageSmoothingEnabled = false;
    context.drawImage(image, panel * data.width, index * data.height, data.width, data.height,
      0, 0, data.width, data.height);
  });
  const status = data.frames[index];
  const metrics = status.metrics;
  el("step").value = `${index + 1} / ${data.frames.length}`;
  el("readout").textContent = `World ${data.seed} · ${actions[status.action]} · MAE ${metrics.mae.toFixed(4)} · MSE ${metrics.mse.toFixed(4)} · SSIM ${metrics.ssim.toFixed(3)}`;
}

function pause() {
  clearInterval(running);
  running = undefined;
  el("play").textContent = "Play";
}

function load() {
  pause();
  const token = ++requestId;
  el("play").disabled = true;
  el("scrub").disabled = true;
  const selected = recordings[el("rollouts").value];
  if (!selected) return;
  const sprite = new Image();
  sprite.onload = () => {
    if (token !== requestId) return;
    data = selected;
    image = sprite;
    el("condition").textContent = "Observation input disconnected · frozen weights";
    el("scrub").max = data.frames.length;
    el("scrub").value = 1;
    el("scrub").disabled = false;
    el("play").disabled = false;
    el("download-recording").href = `media/${data.recording}`;
    frame();
  };
  sprite.onerror = () => { el("readout").textContent = "Frames for this rollout are unavailable."; };
  sprite.src = `media/${selected.sprite}`;
}

if (recordings) {
  el("rollouts").disabled = false;
  el("rollouts").addEventListener("change", load);
  el("scrub").addEventListener("input", () => {
    pause();
    frame();
  });
  el("play").addEventListener("click", () => {
    if (running) return pause();
    if (el("scrub").value === el("scrub").max) el("scrub").value = 1;
    el("play").textContent = "Pause";
    frame();
    running = setInterval(() => {
      if (el("scrub").value === el("scrub").max) return pause();
      el("scrub").valueAsNumber += 1;
      frame();
    }, 140);
  });
  el("film").poster = "media/video-poster.png";
  el("film").src = "media/demo.mp4";
  el("film").hidden = false;
  el("film-status").hidden = true;
  el("film").addEventListener("error", () => {
    el("film").hidden = true;
    el("film-status").textContent = "The video has not been exported for this build.";
    el("film-status").hidden = false;
  });
  load();
}

document.querySelectorAll(".figures img").forEach(figure => {
  const fallback = () => {
    const note = document.createElement("p");
    note.className = "caption";
    note.textContent = "Figure unavailable in this build.";
    figure.replaceWith(note);
  };
  if (figure.complete && !figure.naturalWidth) fallback();
  else figure.addEventListener("error", fallback, {once: true});
});
