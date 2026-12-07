"use strict";
const study = window.wallStudy;
const byId = id => document.getElementById(id);
const [height, width] = study.shape;
study.seeds.forEach((seed,i) => byId("pair").add(new Option(String(seed), String(i))));
study.delays.forEach((delay,i) => byId("delay").add(new Option(String(delay), String(i))));
for (const lane of ["World A", "World B"]) {
  const heading = document.createElement("h2");
  heading.textContent = lane;
  const strip = document.createElement("div");
  strip.className = "lane";
  for (const label of ["Shared anchor", "Actual wall", "Blind prediction"]) {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    caption.textContent = label;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.setAttribute("aria-label", lane + " " + label);
    figure.append(caption, canvas);
    strip.append(figure);
  }
  byId("lanes").append(heading, strip);
}
const sheets = {};
function draw() {
  const trial = byId("trial").value;
  const sparse = trial === "withheld";
  const intervention = byId("edit").value;
  const pair = Number(byId("pair").value);
  const delay = Number(byId("delay").value);
  byId("delay").disabled = sparse;
  byId("protocol").textContent = sparse ?
    "The sensor saw 0°, 30°, 60° and 90°. The target at 75° was hidden on both passes. This trial has zero waits." :
    "The sensor saw the earlier 90° view. The model reconstructs that view from its stored code.";
  const img = sheets[trial];
  if (!img || !img.complete || !img.naturalWidth) return;
  const columns = sparse ? study.sparse_columns : ["anchor","truth","intact","swapped","erased"];
  const errors = [];
  document.querySelectorAll(".lane").forEach((lane, side) => {
    const row = sparse ? pair*2+side : (pair*study.delays.length+delay)*2+side;
    lane.querySelectorAll("canvas").forEach((c,i) => {
      const col = columns.indexOf(["anchor","truth",intervention][i]);
      c.getContext("2d").drawImage(img,col*width,row*height,width,height,0,0,width,height);
    });
    errors.push(sparse ? study.sparse_errors[pair][intervention].mse[side] :
      study.exact[pair][delay][side][intervention]);
  });
  byId("score").textContent = "Image error (MSE) · A " + errors[0].toFixed(5) + " · B " + errors[1].toFixed(5);
}
for (const key of ["recall","withheld"]) {
  const img = sheets[key] = new Image();
  img.onload = draw;
  img.src = "walls/" + key + ".png";
}
document.querySelectorAll("select").forEach(s => s.addEventListener("change",draw));
draw();
