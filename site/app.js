"use strict";
const MAX_SIDE = 1800;
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

// page: {image: PNG bytes, regions: [], result: PNG bytes|null, context: [], glossary: ""}
// Bytes, not Blobs: a private Safari tab refuses to store a Blob in IndexedDB.
let work = null;
let bitmap = null;
let english = null;
let view = "original";
let selected = null;
let drag = null;

// --- storage -------------------------------------------------------------
const db = new Promise((resolve, reject) => {
  const open = indexedDB.open("mangatl", 1);
  open.onupgradeneeded = () => open.result.createObjectStore("state");
  open.onsuccess = () => resolve(open.result);
  open.onerror = () => reject(open.error);
});
const stored = async (mode, run) => {
  const request = run((await db).transaction("state", mode).objectStore("state"));
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
};
const save = () =>
  stored("readwrite", (s) => s.put(work, "work")).catch((error) => say(`⚠ Unsaved: ${error.message}`));

// --- Python --------------------------------------------------------------
let worker = null;
let calls = 0;
const waiting = new Map();
function python(call, ...args) {
  if (!worker) {
    worker = new Worker("worker.js");
    worker.onmessage = ({ data }) => {
      const { resolve, reject } = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.error) reject(new Error(data.error));
      else resolve(data.result);
    };
  }
  return new Promise((resolve, reject) => {
    waiting.set(++calls, { resolve, reject });
    worker.postMessage({ id: calls, call, args });
  });
}
const say = (text) => ($("status").textContent = text);
async function busy(text, task) {
  say(worker ? text : `${text} · 10 MB`); // Python loads on first use
  document.body.classList.add("busy");
  for (const b of document.querySelectorAll("#find, #render, #copy, #apply")) b.disabled = true;
  try {
    say((await task()) || "");
  } catch (error) {
    say(`⚠ Failed: ${error.message}`);
  }
  document.body.classList.remove("busy");
  for (const b of document.querySelectorAll("#find, #render, #copy, #apply")) b.disabled = false;
}
const bytesOf = async (blob) => new Uint8Array(await blob.arrayBuffer());
const png = (bytes) => new Blob([bytes], { type: "image/png" });

// --- drawing -------------------------------------------------------------
function frames(target, scale) {
  const unit = Math.max(2, Math.round(scale * 2));
  work.regions.forEach((region, index) => {
    const [x1, y1, x2, y2] = region.box;
    target.lineWidth = unit;
    target.strokeStyle = region.id === selected ? "#f08c00" : "#3b5bdb";
    target.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const size = unit * 9;
    target.fillStyle = target.strokeStyle;
    target.fillRect(x1, y1, size, size);
    target.fillStyle = "#fff";
    target.font = `bold ${unit * 7}px system-ui, sans-serif`;
    target.textAlign = "center";
    target.textBaseline = "middle";
    target.fillText(index + 1, x1 + size / 2, y1 + size / 2);
  });
}
function draw() {
  if (!bitmap) return;
  const shown = view === "english" && english ? english : bitmap;
  canvas.width = shown.width;
  canvas.height = shown.height;
  ctx.drawImage(shown, 0, 0);
  if (view === "original") {
    frames(ctx, shown.width / (canvas.clientWidth || shown.width));
    if (drag) {
      ctx.strokeStyle = "#f08c00";
      ctx.strokeRect(drag[0], drag[1], drag[2] - drag[0], drag[3] - drag[1]);
    }
  }
}
function setView(name) {
  view = name;
  $("view-original").setAttribute("aria-pressed", name === "original");
  $("view-english").setAttribute("aria-pressed", name === "english");
  draw();
}
function stale() {
  work.result = null;
  english = null;
  $("view-english").disabled = $("download").disabled = true;
  setView("original");
}

// --- the list of lines ---------------------------------------------------
function field(region, key, label) {
  const wrap = document.createElement("label");
  const area = document.createElement("textarea");
  wrap.className = "field";
  wrap.textContent = label;
  area.rows = 2;
  area.value = region[key];
  area.dataset.key = key;
  if (key === "source") area.lang = "ja";
  area.addEventListener("input", () => {
    region[key] = area.value;
    stale();
    save();
  });
  area.addEventListener("focus", () => select(region.id));
  wrap.append(area);
  return wrap;
}
function select(id) {
  selected = id;
  for (const li of $("regions").children) li.classList.toggle("is-on", li.dataset.id === id);
  draw();
}
function list() {
  $("regions").replaceChildren(
    ...work.regions.map((region, index) => {
      const li = document.createElement("li");
      li.dataset.id = region.id;
      li.className = "card";
      const head = document.createElement("header");
      const name = document.createElement("strong");
      name.textContent = `Box ${index + 1}`;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "btn-small";
      remove.textContent = "Delete";
      remove.addEventListener("click", () => {
        work.regions = work.regions.filter((r) => r !== region);
        changed();
      });
      head.append(name, remove);
      li.append(head, field(region, "source", "Japanese"), field(region, "target", "English"));
      return li;
    }),
  );
  // The next step is the highlighted button: find boxes first, then letter them.
  $("find").classList.toggle("btn-primary", !work.regions.length);
  $("render").classList.toggle("btn-primary", work.regions.length > 0);
}
function changed() {
  stale();
  list();
  save();
}

// --- loading a page ------------------------------------------------------
async function show() {
  bitmap = await createImageBitmap(png(work.image));
  english = work.result ? await createImageBitmap(png(work.result)) : null;
  $("view-english").disabled = $("download").disabled = !english;
  $("glossary").value = work.glossary;
  $("answer").value = "";
  $("prompt").hidden = true;
  list();
  setView(english ? "english" : "original");
}
async function open(blob, regions = []) {
  const source = await createImageBitmap(blob);
  const scale = Math.min(1, MAX_SIDE / Math.max(source.width, source.height));
  const sheet = new OffscreenCanvas(Math.round(source.width * scale), Math.round(source.height * scale));
  const paint = sheet.getContext("2d");
  paint.fillStyle = "#fff";
  paint.fillRect(0, 0, sheet.width, sheet.height);
  paint.drawImage(source, 0, 0, sheet.width, sheet.height);
  // Translated lines of the page before are context for the next one.
  const before = work ? work.regions.map((r) => r.target).filter(Boolean) : [];
  work = {
    image: await bytesOf(await sheet.convertToBlob({ type: "image/png" })),
    regions,
    result: null,
    context: [...(work?.context ?? []), ...before].slice(-24),
    glossary: work?.glossary ?? "",
  };
  selected = null;
  await show();
  await save();
}
async function sample() {
  const [image, regions] = await Promise.all([
    fetch("sample.png").then((r) => r.blob()),
    fetch("sample.json").then((r) => r.json()),
  ]);
  work = null;
  await open(image, regions);
  say("");
}

// --- marking -------------------------------------------------------------
function point(event) {
  const box = canvas.getBoundingClientRect();
  return [
    Math.round(Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1) * canvas.width),
    Math.round(Math.min(Math.max((event.clientY - box.top) / box.height, 0), 1) * canvas.height),
  ];
}
const marking = () => $("mark").getAttribute("aria-pressed") === "true";
canvas.addEventListener("pointerdown", (event) => {
  if (view !== "original") return;
  const [x, y] = point(event);
  if (marking()) {
    canvas.setPointerCapture(event.pointerId);
    drag = [x, y, x, y];
    return;
  }
  const hit = work.regions.find(({ box }) => x >= box[0] && x < box[2] && y >= box[1] && y < box[3]);
  if (hit) {
    select(hit.id);
    $("regions").querySelector(".is-on").scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
});
canvas.addEventListener("pointermove", (event) => {
  if (!drag) return;
  [drag[2], drag[3]] = point(event);
  draw();
});
canvas.addEventListener("pointercancel", () => {
  drag = null;
  draw();
});
canvas.addEventListener("pointerup", async () => {
  if (!drag) return;
  const [ax, ay, bx, by] = drag;
  drag = null;
  const box = [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
  if (box[2] - box[0] < 12 || box[3] - box[1] < 12) return draw();
  selected = `m${Date.now()}`;
  work.regions.push({ id: selected, box, polygon: [], source: "", target: "" });
  changed();
  draw();
});

// --- buttons -------------------------------------------------------------
function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}
// Reading order is Python's job; it runs once Python is needed anyway.
async function ordered() {
  if (work.regions.length) work.regions = JSON.parse(await python("order", JSON.stringify(work.regions)));
  list();
  draw();
  await save();
}

$("file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  try {
    await open(file);
    say("");
  } catch {
    say(`⚠ Unreadable: ${file.name}`);
  }
});
$("sample").addEventListener("click", sample);
$("view-original").addEventListener("click", () => setView("original"));
$("view-english").addEventListener("click", () => setView("english"));
$("mark").addEventListener("click", () => {
  const on = !marking();
  $("mark").setAttribute("aria-pressed", on);
  canvas.classList.toggle("marking", on);
  if (on) setView("original");
  say(on ? "✏️ Drag" : "");
});
$("find").addEventListener("click", () =>
  busy("⏳ Finding", async () => {
    const found = JSON.parse(await python("detect", work.image));
    const overlaps = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
    const fresh = found
      .filter((f) => !work.regions.some((r) => overlaps(f.box, r.box)))
      .map((f, i) => ({ ...f, id: `d${Date.now()}-${i}` }));
    work.regions.push(...fresh);
    stale();
    await ordered();
    return fresh.length ? `🔍 +${fresh.length}` : "🔍 +0 · ✏️";
  }),
);
$("render").addEventListener("click", () =>
  busy("⏳ Typesetting", async () => {
    if (!work.regions.some((r) => r.target.trim())) return "⚠ Untranslated";
    work.result = await python("render", work.image, JSON.stringify(work.regions));
    english = await createImageBitmap(png(work.result));
    $("view-english").disabled = $("download").disabled = false;
    setView("english");
    await save();
    canvas.scrollIntoView({ block: "nearest", behavior: "smooth" });
    return "✓ Done";
  }),
);
$("download").addEventListener("click", () => download(png(work.result), "page-english.png"));
$("glossary").addEventListener("input", () => {
  work.glossary = $("glossary").value;
  save();
});
$("copy").addEventListener("click", () =>
  busy("⏳ Writing", async () => {
    if (!work.regions.length) return "⚠ Unmarked";
    await ordered();
    const text = await python("prompt", JSON.stringify(work.regions), work.glossary, JSON.stringify(work.context));
    $("prompt").value = text;
    $("prompt").hidden = false;
    try {
      await navigator.clipboard.writeText(text);
      return "✓ Copied";
    } catch {
      $("prompt").select();
      return "⚠ Copy";
    }
  }),
);
$("numbered").addEventListener("click", async () => {
  if (!work.regions.length) return say("⚠ Unmarked");
  const sheet = new OffscreenCanvas(bitmap.width, bitmap.height);
  const paint = sheet.getContext("2d");
  paint.drawImage(bitmap, 0, 0);
  selected = null;
  frames(paint, bitmap.width / 600);
  download(await sheet.convertToBlob({ type: "image/png" }), "page-numbered.png");
});
$("apply").addEventListener("click", () =>
  busy("⏳ Reading", async () => {
    work.regions = JSON.parse(await python("apply", $("answer").value, JSON.stringify(work.regions)));
    changed();
    return "✓ Filled";
  }),
);

stored("readonly", (s) => s.get("work"))
  .catch(() => null)
  .then(async (kept) => {
    if (!kept) return sample();
    // Pages saved before 2026-12-23 hold Blobs.
    for (const key of ["image", "result"]) if (kept[key] instanceof Blob) kept[key] = await bytesOf(kept[key]);
    work = kept;
    await show();
  });

// A file button is a label: Enter and Space open it too (WCAG 2.1.3).
for (const label of document.querySelectorAll("label.btn")) {
  label.onkeydown = (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    label.control.click();
  };
}
