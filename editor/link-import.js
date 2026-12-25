"use strict";

// The app sends only an ID and user-selected PNGs. Never accept a remote image
// URL or trust geometry supplied by a capture file.
function parseCapture(data) {
  const fail = () => { throw Error("Ungültiges RH19-Paket. Bitte erneut aus Layout Bridge exportieren."); };
  if (data?.format !== "coc-ai-capture" || data.version !== 1 ||
      typeof data.layoutId !== "string" || !/^TH19:(HV|WB):[A-Za-z0-9_-]{32}$/.test(data.layoutId) ||
      !Array.isArray(data.frames) || data.frames.length > 4) fail();
  let total = 0;
  const seen = new Set();
  for (const frame of data.frames) {
    if (!frame || ![0,1,2,3].includes(frame.n) || seen.has(frame.n) ||
        typeof frame.src !== "string" || !frame.src.startsWith("data:image/png;base64,iVBORw0KGgo")) fail();
    total += frame.src.length;
    seen.add(frame.n);
  }
  if (total > 90_000_000 || (seen.size && !seen.has(0))) fail();
  return {
    id:data.layoutId,
    url:"https://link.clashofclans.com/en?action=OpenLayout&id=" + encodeURIComponent(data.layoutId),
    frames:[...data.frames].sort((a,b) => a.n-b.n)
  };
}

if (typeof module !== "undefined") module.exports = parseCapture;

if (typeof document !== 'undefined') (() => {
  const hint = $("webstatus"), button = $("getbase"), input = $("baseurl");
  const needsServer = "Für Links Layout-Editor.command starten. Bilder kannst du hier auch direkt einfügen.";
  if (location.protocol === "file:") hint.textContent = needsServer;
  hint.defaultHint = hint.textContent;
  let waiting = null;

  function reset() {
    waiting = null;
    showGame(layoutId);
  }
  const picker = $("cataloglinks");
  input.addEventListener("input", () => { picker.value = ""; reset(); });
  if (location.protocol !== "file:") fetch("/catalog").then(response => response.json()).then(index => {
    const rows = Object.entries(index);
    if (!rows.length) return;
    const titles = {war:"Krieg", defence:"Verteidigung", farm:"Farm", troll:"Troll"};
    picker.add(new Option("Katalog (" + rows.length + ")", ""));
    for (const [id,path] of rows.sort((a,b) => a[1].localeCompare(b[1], "de", {numeric:true}))) {
      const [,category,number] = path.match(/([a-z]+)_(\d+)\.html$/);
      picker.add(new Option(titles[category] + " " + number, id));
    }
    picker.hidden = false;
  }).catch(() => { /* Bild- und Linkimport bleiben unabhängig vom Katalog verfügbar. */ });
  picker.onchange = () => {
    reset();
    if (picker.value) input.value = "https://link.clashofclans.com/en?action=OpenLayout&id=" + encodeURIComponent(picker.value);
  };
  window.resetPendingLink = reset;

  async function start(img, source = {}) {
    if (busy) throw Error("Die Erkennung läuft noch. Bitte kurz warten.");
    const empty = {format: FORMAT, kind: "home", version: 1, boards: [{id:"home", items:[]}]};
    if (!await load(empty, source.id ? "RH19-" + source.id : "RH19")) {
      hint.textContent = "Import abgebrochen. Der bisherige Entwurf bleibt geöffnet.";
      return;
    }
    layoutId = source.layoutId || null;
    reset();
    webPhotos.set(img, source);
    calibrate(img);
    dirty = true;
    const g = source.frames?.[0]?.geo || gridOf(img);
    const standard = source.url?.startsWith("https://clash-bases.com/") &&
      Math.abs(img.width/img.height - 4/3) < 0.005 && (!g || g.dx > captureWidth / 91);
    const dx = captureWidth / 101;
    const rough = standard ? { x:captureWidth*.5055, y:captureWidth*.059, dx, dy:dx*.75 }
      : g || estimatedGrid(img);
    source.estimated = source.estimated || (!!rough && !standard && !g);
    applyGrid(rough);
    if (source.frames?.length > 1) {
      syncViews(source.frames);
      points = framePoints(0);
      showView(0);
    }
    checkPicture();
    hint.textContent = "Bild geladen. " + (calibrating
      ? "Kein eindeutiges Raster. Vier sichtbare Ecken setzen oder ein vollständigeres Bild laden."
      : !library ? "Für die Erkennung fehlt drafts/vorlagen.js." : "Bitte das Raster prüfen.");
    if (!calibrating && library && typeof createVision === "function")
      await $("detect").onclick();
  }

  async function run(task) {
    if (button.disabled || busy) return;
    picker.disabled = button.disabled = true;
    input.readOnly = true;
    hint.textContent = "Quelle prüfen …";
    try {
      await task();
    } catch (error) {
      hint.textContent = error.message || "Das Bild konnte nicht geladen werden.";
    } finally {
      picker.disabled = button.disabled = false;
      input.readOnly = false;
    }
  }

  $("webimport").onsubmit = event => {
    event.preventDefault();
    run(async () => {
      reset();
      const url = new URL(input.value.trim());
      if (location.protocol === "file:") throw Error(needsServer);
      const response = await fetch("/import", {method:"POST", body:url.href});
      if (!response.headers.get("content-type")?.includes("application/json")) throw Error(needsServer);
      const data = await response.json();
      if (!response.ok) throw Error(data.error);
      if (data.missing) {
        waiting = data.layoutId;
        showGame(waiting);
        hint.textContent = "Diese ID fehlt im lokalen Katalog. In Clash öffnen und ein Bild mit ⌘V oder Strg+V einfügen. Der aktuelle Entwurf bleibt bis dahin erhalten.";
        return;
      }
      if (data.record) {
        if (!await load(data.record, "RH19-" + data.layoutId.slice(-8))) {
          hint.textContent = "Import abgebrochen.";
          return;
        }
        layoutId = data.layoutId;
        showGame(layoutId);
        hint.textContent = "Exakter ID-Treffer im lokalen JSON-Bestand. " + items.length +
          " Positionen übernommen. Fehlende Level auf Maximum gesetzt. Einstellungen prüfen.";
        return;
      }
      const [main, second] = await Promise.all(data.images.map(image));
      await start(main, {id:data.id, url:data.source, layoutId:data.layoutId, second});
    });
  };

  window.importCapture = async capture => {
    if (button.disabled || busy) throw Error("Bitte das Ende der Erkennung abwarten.");
    const {url, id, frames} = capture;
    if (!frames.length) {
      input.value = url;
      picker.value = id;
      $("webimport").requestSubmit();
      return;
    }
    await run(async () => {
      const shots = [];
      let estimated = false;
      for (const {n,src} of frames) {
        const img = frameCheck(await image(src), true);
        let geo = gridOf(img);
        if (!geo && frames.length > 1) {
          geo = estimatedGrid(img);
          if (!geo) throw Error("Raster bei " + n*90 + "° fehlt. Diese Ansicht ersetzen oder einzeln importieren.");
          estimated = true;
        }
        shots.push({n,img,geo});
      }
      await start(shots[0].img, {id:id.slice(-8),layoutId:id,frames:shots,mobile:true,estimated});
      if (layoutId === id) { input.value = url; picker.value = id; }
    });
  };

  document.addEventListener("paste", event => {
    const file = Array.from(event.clipboardData?.files || []).find(f => /^image\/(png|jpeg|webp)$/.test(f.type));
    if (!file || event.clipboardData.getData("text/plain")) return;
    event.preventDefault();
    const id = waiting;
    if (id && !confirm("Dieses Bild dem zuletzt gesuchten OpenLayout-Link zuordnen?")) return;
    run(async () => {
      const src = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(file);
      });
      await start(await image(src), {layoutId:id, id:id?.slice(-8)});
    });
  });
})();
