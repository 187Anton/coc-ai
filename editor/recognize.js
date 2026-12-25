"use strict";
/*
 * Gebäude-Erkennung für den Layout-Editor.
 *
 * DIE IDEE
 * Clash of Clans zeichnet jedes Gebäude immer aus derselben Blickrichtung. Eine Goldmine sieht auf
 * jeder Basis fast Pixel für Pixel gleich aus. Deshalb reicht hier "Schablonen vergleichen"
 * (englisch: template matching), ein neuronales Netz ist nicht nötig:
 *
 *   1. normalise  Jeder Screenshot wird auf dieselbe Größe gebracht. Danach ist eine Kachel immer
 *                 32 x 24 Pixel groß und der Boden hat immer dieselbe Farbe.
 *   2. learn      Aus einer fertig beschrifteten Basis wird jedes Gebäude ausgeschnitten. Mehrere
 *                 Ausschnitte desselben Gebäudes werden zu einer Schablone verschmolzen. Was in allen
 *                 Ausschnitten gleich ist, gehört zum Gebäude und bekommt viel Gewicht. Was sich
 *                 ändert (Nachbarn, Hintergrund, drehende Rohre), bekommt wenig Gewicht.
 *   3. recognise  Jede Schablone wird auf jede Rasterposition gelegt. Der Wert (score) sagt, welcher
 *                 Anteil der Schablone passt: 1 = alles, ungefähr 0,3 = Zufall.
 *
 * GRENZEN
 * Erkannt wird nur, was schon einmal gelernt wurde. Ein anderes Level oder ein anderer Skin sieht
 * anders aus und braucht eine eigene Schablone. Das Level kommt deshalb auch aus der Vorlage.
 *
 * Alles steckt in einer Funktion, damit der Editor denselben Code in einem Web Worker starten kann.
 * Ein Worker rechnet im Hintergrund, die Seite friert dabei nicht ein.
 */
function createVision() {
  const N = 44; // Felder pro Seite
  // Normbild: halbe Breite und halbe Höhe einer Kachel, dazu Rand für hohe Gebäude
  const TX = 16,
    TY = 12,
    PAD_X = 48,
    PAD_Y = 100,
    W = 2 * N * TX + 2 * PAD_X,
    H = 2 * N * TY + PAD_Y + 40;
  const GROUND = [151, 143, 77]; // Bodenfarbe im Normbild
  const SAME = 18, // bis zu diesem Farbabstand gilt ein Pixel als gleich
    SECOND_LOOK = 0.72, // darunter gilt ein Ausschnitt als anderes Aussehen
    DIFFERENT = 54; // ab hier als völlig verschieden, dazwischen anteilig
  const agreement = (d) =>
    d < SAME ? 1 : d > DIFFERENT ? 0 : (DIFFERENT - d) / (DIFFERENT - SAME);
  const colourDistance = (a, i, b, j) =>
    (Math.abs(a[i] - b[j]) +
      Math.abs(a[i + 1] - b[j + 1]) +
      Math.abs(a[i + 2] - b[j + 2])) /
    3;

  // ---------------------------------------------------------------- 1. Normbild

  // geo beschreibt das Raster im Screenshot: x,y = obere Ecke, dx,dy = halbe Kachel in Pixeln.
  // Rückgabe: drei Farbwerte je Pixel, -1 bedeutet "liegt außerhalb des Screenshots".
  function normalise({ rgba, width, height }, geo, gallery = false) {
    const out = new Float32Array(W * H * 3).fill(-1),
      kx = geo.dx / TX,
      ky = geo.dy / TY,
      // Beim Verkleinern über mehrere Punkte mitteln, sonst flimmern feine Linien
      m = Math.max(1, Math.round(kx * 1.5)),
      steps = Array.from({ length: m }, (_, i) => ((i + 0.5) / m - 0.5) * 1.5);
    for (let v = 0; v < H; v++)
      for (let u = 0; u < W; u++) {
        const cx = geo.x + (u - PAD_X - N * TX) * kx,
          cy = geo.y + (v - PAD_Y) * ky;
        if (cx < 2 || cy < 2 || cx >= width - 3 || cy >= height - 3) continue;
        let r = 0,
          g = 0,
          b = 0;
        for (const sy of steps)
          for (const sx of steps) {
            // Bilinear: Mischung der vier Nachbarpixel
            const x = cx + sx * kx,
              y = cy + sy * ky,
              x0 = Math.floor(x),
              y0 = Math.floor(y),
              fx = x - x0,
              fy = y - y0,
              p = 4 * (y0 * width + x0),
              q = p + 4 * width,
              a = (1 - fx) * (1 - fy),
              c = fx * (1 - fy),
              d = (1 - fx) * fy,
              e = fx * fy;
            r += a * rgba[p] + c * rgba[p + 4] + d * rgba[q] + e * rgba[q + 4];
            g += a * rgba[p + 1] + c * rgba[p + 5] + d * rgba[q + 1] + e * rgba[q + 5];
            b += a * rgba[p + 2] + c * rgba[p + 6] + d * rgba[q + 2] + e * rgba[q + 6];
          }
        const o = 3 * (v * W + u);
        out[o] = r / (m * m);
        out[o + 1] = g / (m * m);
        out[o + 2] = b / (m * m);
      }
    // Die häufigste Farbe im Raster ist der Boden. Damit gleichen wir die Helligkeit an.
    const histogram = new Map();
    for (let v = PAD_Y; v < H - 40; v += 2)
      for (let u = PAD_X; u < W - PAD_X; u += 2) {
        const o = 3 * (v * W + u);
        if (
          out[o] < 0 ||
          Math.abs(u - PAD_X - N * TX) / TX + Math.abs(v - PAD_Y - N * TY) / TY > N - 1
        )
          continue;
        const key = ((out[o] >> 3) << 10) | ((out[o + 1] >> 3) << 5) | (out[o + 2] >> 3);
        let e = histogram.get(key);
        if (!e) histogram.set(key, (e = [0, 0, 0, 0]));
        e[0]++;
        for (let c = 0; c < 3; c++) e[c + 1] += out[o + c];
      }
    const top = [...histogram.values()].sort((a, b) => b[0] - a[0])[0];
    if (!top) throw Error("Das Raster liegt außerhalb des Bildes.");
    const ground = top.slice(1).map((v) => Math.max(1, v / top[0])),
      gain = GROUND.map((v, c) => v / ground[c]);
    // On bright sand the global gain darkens every building as if it were grass.
    if (gallery && ground[0] > 170 && ground[0] > ground[1] && ground[1] > ground[2]) {
      for (let i = 0; i < out.length; i++) if (out[i] >= 0) out[i] *= 0.9;
      return out;
    }
    if (Math.max(...gain) < 1.3 * Math.min(...gain)) {
      // Gewohnte Landschaft, nur heller oder dunkler
      for (let o = 0; o < out.length; o += 3)
        if (out[o] >= 0) for (let c = 0; c < 3; c++) out[o + c] *= gain[c];
      return out;
    }
    // Andere Landschaft, zum Beispiel sattgrüne Wiese. Die Gebäude haben dort trotzdem ihre normalen
    // Farben, deshalb färben wir nur den Boden um. Boden erkennen wir am Farbton (Rot und Blau im
    // Verhältnis zu Grün), Schatten und Helligkeit dürfen abweichen.
    const red = ground[0] / ground[1],
      blue = ground[2] / ground[1];
    for (let o = 0; o < out.length; o += 3) {
      const light = out[o + 1] / ground[1];
      if (
        out[o] >= 0 &&
        light > 0.4 &&
        light < 1.6 &&
        Math.abs(out[o] / out[o + 1] - red) < 0.22 &&
        Math.abs(out[o + 2] / out[o + 1] - blue) < 0.22
      )
        for (let c = 0; c < 3; c++) out[o + c] = GROUND[c];
    }
    return out;
  }

  // ---------------------------------------------------------------- Raster-Rechnung

  // Position nach n Vierteldrehungen der Kamera (gleiche Drehung wie im Editor)
  function rotate(x, y, size, n) {
    for (let i = 0; i < n; i++) [x, y] = [N - y - size, x];
    return [x, y];
  }
  // Mitte der Grundfläche im Normbild
  const centre = (x, y, size) => [
    PAD_X + N * TX + TX * (x - y),
    PAD_Y + TY * (x + y + size),
  ];
  // Alle Pixel, die ein Objekt dieser Größe bedecken kann, relativ zur Mitte.
  // Nach oben ist Platz für hohe Gebäude. Große Objekte tasten wir nur auf jedem 2. Pixel ab.
  const offsetCache = {};
  function offsets(size) {
    if (offsetCache[size]) return offsetCache[size];
    const list = [],
      step = size === 1 ? 1 : 2,
      half = size === 1 ? 15 : size * TX + 4,
      top = size === 1 ? 30 : size * TY + 46,
      bottom = size === 1 ? 10 : size * TY + 4;
    for (let dy = -top; dy <= bottom; dy += step)
      for (let dx = -half; dx <= half; dx += step)
        if (dy <= 0 || Math.abs(dx) / TX + dy / TY <= size + 0.4) list.push([dx, dy]);
    return (offsetCache[size] = list);
  }
  function crop(px, x, y, size) {
    const list = offsets(size),
      [u, v] = centre(x, y, size),
      out = new Float32Array(list.length * 3).fill(-1);
    list.forEach(([dx, dy], i) => {
      const X = u + dx,
        Y = v + dy;
      if (X < 0 || Y < 0 || X >= W || Y >= H) return;
      const o = 3 * (Y * W + X);
      for (let c = 0; c < 3; c++) out[3 * i + c] = px[o + c];
    });
    return out;
  }

  // ---------------------------------------------------------------- 2. Lernen

  // Mehrere Ausschnitte verschmelzen. Je Pixel gewinnt der Ausschnitt, der am besten zur Mehrheit
  // passt. So verschwinden Nachbargebäude, die nur in einer Drehung davor stehen.
  // keepGround: Bei Mauerfeldern zählt auch der Boden, denn "leer" ist dort eine Antwort.
  function fuse(crops, keepGround = false) {
    const length = crops[0].length / 3,
      colour = new Float32Array(length * 3),
      weight = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      const valid = crops.filter((c) => c[3 * i] >= 0);
      if (!valid.length || valid.length < crops.length / 2) continue;
      const majority = Math.max(2, Math.ceil(valid.length * 0.55));
      let spread = Infinity,
        best = valid[0];
      if (valid.length === 1) spread = 0;
      else
        for (const candidate of valid) {
          const distances = valid
            .map((c) => colourDistance(c, 3 * i, candidate, 3 * i))
            .sort((a, b) => a - b);
          if (distances[majority - 1] < spread) {
            spread = distances[majority - 1];
            best = candidate;
          }
        }
      for (let c = 0; c < 3; c++) colour[3 * i + c] = best[3 * i + c];
      const notGround = keepGround
        ? 1
        : // Pixel, die fast wie Boden aussehen (Schatten), zählen nicht. Sonst passt die Vorlage
          // auch auf ein leeres Feld.
          1 - agreement(colourDistance(best, 3 * i, GROUND, 0));
      weight[i] = Math.exp(-((spread / 16) ** 2)) * notGround;
    }
    return { colour, weight };
  }
  // Anteil, zu dem ein Ausschnitt zu einer verschmolzenen Vorlage passt
  function similarity(fused, colour, weight) {
    let hit = 0,
      total = 0;
    for (let i = 0; i < fused.weight.length; i++) {
      const w = fused.weight[i] * (weight ? weight[i] : 1);
      if (w < 0.08 || colour[3 * i] < 0) continue;
      total += w;
      hit += w * agreement(colourDistance(fused.colour, 3 * i, colour, 3 * i));
    }
    return total ? hit / total : 0;
  }
  // Nur die wichtigen Pixel behalten. extra: key, level, trap ...
  function pack(fused, size, extra) {
    const index = [];
    fused.weight.forEach((w, i) => w > 0.08 && index.push(i));
    return prepare({
      ...extra,
      size,
      index: Uint16Array.from(index),
      colour: Uint8ClampedArray.from(index.flatMap((i) => [...fused.colour.slice(3 * i, 3 * i + 3)])),
      weight: Uint8ClampedArray.from(index.map((i) => fused.weight[i] * 255)),
    });
  }
  // Rechnet aus den gespeicherten Pixelnummern die Sprünge im Normbild und die Summe der Gewichte
  function prepare(t) {
    const list = offsets(t.size);
    t.jump = Int32Array.from(t.index, (i) => 3 * (list[i][1] * W + list[i][0]));
    t.total = t.weight.reduce((a, b) => a + b, 0);
    return t;
  }
  function unpack(t) {
    const length = offsets(t.size).length,
      colour = new Float32Array(length * 3),
      weight = new Float32Array(length);
    t.index.forEach((i, k) => {
      weight[i] = t.weight[k] / 255;
      for (let c = 0; c < 3; c++) colour[3 * i + c] = t.colour[3 * k + c];
    });
    return { colour, weight };
  }

  // Bei einem einzelnen Ausschnitt fehlt die Mehrheit, die Nachbarn aussortiert. Darum behalten wir
  // nur den Bereich direkt über der eigenen Grundfläche.
  function onlyAbove(pixels, size) {
    const out = pixels.slice();
    offsets(size).forEach(([dx, dy], i) => {
      const side = Math.abs(dx) / TX;
      if (side > size - 0.5 || (dy > 0 && side + dy / TY > size) || dy < -size * TY - 22)
        out.fill(-1, 3 * i, 3 * i + 3);
    });
    return out;
  }

  // views: [{n: Vierteldrehungen, px: Normbild}], items: die beschrifteten Objekte
  function learnObjects(views, items, palette) {
    const groups = [];
    for (const item of items) {
      if (item.key === "Wall") continue;
      const { w: size, group } = palette[item.key],
        crops = views.map((v) => crop(v.px, ...rotate(item.x, item.y, size, v.n), size)),
        fused = fuse(crops);
      // Gleiches Aussehen kommt in dieselbe Gruppe, ein anderer Skin bekommt eine eigene
      let match = null,
        best = 0.72;
      for (const g of groups) {
        if (g.key !== item.key || g.level !== item.level || g.variant !== item.variant) continue;
        const s = similarity(g.fused, fused.colour, fused.weight);
        if (s > best) [best, match] = [s, g];
      }
      if (match) {
        match.crops.push(...crops);
        match.fused = fuse(match.crops);
      } else
        groups.push({
          key: item.key,
          level: item.level,
          variant: item.variant,
          trap: group === "trap",
          size,
          crops,
          fused,
        });
    }
    return groups.flatMap(({ key, level, variant, trap, size, fused, crops }) => {
      const extra = { key, level, variant, trap },
        looks = [fused];
      // Zweites Aussehen: Der Revenge Tower wechselt die Form, Kanonen drehen sich. Passt ein
      // einzelner Ausschnitt schlecht zur gemeinsamen Vorlage, bekommt er eine eigene.
      if (size > 2)
        for (const c of crops)
          if (looks.every((f) => similarity(f, c) < SECOND_LOOK)) looks.push(fuse([onlyAbove(c, size)]));
      return looks.map((f) => pack(f, size, extra));
    });
  }

  // Mauern sehen je nach Nachbarmauer anders aus. Darum lernen wir pro Nachbarschaft eigene
  // Vorlagen, und zwar für Mauerfelder UND für leere Felder. Entscheidend ist später der Vergleich.
  function learnCells(views, items, palette) {
    const covered = new Set(),
      walls = new Set();
    let level = 1;
    for (const i of items) {
      if (i.key === "Wall") {
        walls.add(i.x + "," + i.y);
        level = i.level;
        continue;
      }
      const size = palette[i.key].w;
      for (let a = 0; a < size; a++)
        for (let b = 0; b < size; b++) covered.add(i.x + a + "," + (i.y + b));
    }
    const byPattern = new Map();
    for (const view of views) {
      const turned = new Set(
        [...walls].map((k) => rotate(...k.split(",").map(Number), 1, view.n).join()),
      );
      for (let a = 0; a < N; a++)
        for (let b = 0; b < N; b++) {
          if (covered.has(a + "," + b)) continue;
          const [x, y] = rotate(a, b, 1, view.n),
            has = (u, v) => (turned.has(x + u + "," + (y + v)) ? "1" : "0"),
            pattern = has(0, 0) + has(1, 0) + has(-1, 0) + has(0, 1) + has(0, -1);
          if (!byPattern.has(pattern)) byPattern.set(pattern, []);
          byPattern.get(pattern).push(crop(view.px, x, y, 1));
        }
    }
    const cells = [];
    for (const [pattern, all] of byPattern) {
      let rest = all;
      for (let round = 0; round < 8 && rest.length > 1; round++) {
        // 30 gleichmäßig verteilte Ausschnitte genügen und sparen viel Rechenzeit
        const every = Math.ceil(rest.length / 30),
          fused = fuse(
            rest.filter((_, i) => i % every === 0),
            true,
          ),
          other = rest.filter((c) => similarity(fused, c) < 0.72);
        if (rest.length - other.length > 1)
          cells.push(pack(fused, 1, { wall: pattern[0] === "1", level }));
        if (other.length === rest.length) break;
        rest = other;
      }
    }
    return cells;
  }
  // Kleine Muster der Maueroberseite. Anders als bei ganzen Feldern stören
  // die Verbindungen und Schatten der Nachbarfelder hier kaum.
  function cap({px, n}, x, y) {
    const [u, v] = centre(...rotate(x, y, 1, n), 1);
    const values = [];
    for (let dy = -18; dy <= -6; dy += 3)
      for (let dx = -6; dx <= 6; dx += 3)
        for (let c = 0; c < 3; c++) {
          const i = 3 * ((v + dy) * W + u + dx) + c;
          if (px[i] < 0) return null;
          values.push(Math.round((px[i] + px[i-3] + px[i+3] + px[i-3*W] + px[i+3*W]) / 5));
        }
    return values;
  }
  function distance(a, b, limit = Infinity) {
    let d = 0;
    for (let j = 0; j < a.length && d < limit; j++) d += (a[j] - b[j]) ** 2;
    return d;
  }
  function mergeCaps(old = [], fresh = []) {
    const refs = old.slice();
    for (const sample of fresh) {
      if (refs.length >= 512) break;
      const limit = 10 ** 2 * sample.length;
      if (!refs.some((ref) => distance(sample, ref, limit) < limit)) refs.push(sample);
    }
    return refs;
  }
  function learnCaps(views, items) {
    const samples = [];
    for (const {key, x, y} of items) {
      if (key !== "Wall") continue;
      const looks = views.map((view) => cap(view, x, y)).filter(Boolean);
      // Nur in mehreren Drehungen ähnliche Ausschnitte lernen.
      for (const a of looks)
        if (looks.some((b) => a !== b && distance(a,b) < 18 ** 2 * a.length)) samples.push(a);
    }
    return mergeCaps([], samples);
  }
  // Eine Gruppe Entscheidungsbäume pro korrigierter Basis. Merkmale enthalten
  // nur lokale Bildwerte, keine Koordinaten oder Basisnamen.
  const classes = ["", "Wall", "Bomb", "Spring Trap", "Air Bomb", "Seeking Air Mine",
    "Skeleton Trap", "Tornado Trap", "Giant Bomb", "Giga Bomb"];
  function features(view, x, y, size) {
    const [u,v] = centre(...rotate(x, y, size, view.n), size);
    const a = new Uint8ClampedArray(7 * 7 * 5);
    let j = 0;
    for (let dy = -5; dy <= 1; dy++)
      for (let dx = -3; dx <= 3; dx++) {
        const i = 3 * ((v + 4 * dy * size) * W + u + 4 * dx * size);
        const px = view.px;
        for (let c = i; c < i + 3; c++)
          a[j++] = (px[c] + px[c-3] + px[c+3] + px[c-3*W] + px[c+3*W]) / 5;
        a[j] = 128 + a[j-3] - a[j-2];
        a[j+1] = 128 + a[j-2] - a[j-1];
        j += 2;
      }
    return a;
  }

  function trainTiles(views, items, palette) {
    if (views.length !== 4) return null;
    // Dieselbe Bildserie erneut zu lernen ersetzt ihre Bäume.
    let hash = 2166136261;
    for (const {px} of [...views].sort((a,b) => a.n-b.n))
      for (let i=0; i<px.length; i+=997)
        hash = Math.imul(hash ^ Math.round(px[i]), 16777619);
    let seed = 42;
    const random = (n) => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return Math.floor(n * seed / 4294967296);
    };
    function fit(size) {
      const tiles = new Uint8Array(N*N);
      for (const it of items) {
        const id = classes.indexOf(it.key);
        if (id > 0 && palette[it.key].w === size) tiles[it.x + N*it.y] = id;
      }
      const rows = [];
      for (let x=0; x<=N-size; x++)
        for (let y=0; y<=N-size; y++)
          for (const view of views)
            rows.push({a: features(view,x,y,size), label: tiles[x+N*y]});
      // Zufällige Merkmale, Trennwert mit größtem Gini-Gewinn.
      function grow(set, depth) {
        const totals = new Float64Array(classes.length);
        for (const row of set) totals[row.label]++;
        const winner = totals.indexOf(Math.max(...totals));
        if (totals[winner] === set.length || depth === 16 || set.length < 3) return winner;
        let best = -1, feature, split;
        for (let trial=0; trial<32; trial++) {
          const f = random(set[0].a.length);
          const cut = set[random(set.length)].a[f];
          const left = new Float64Array(classes.length);
          let n = 0;
          for (const row of set)
            if (row.a[f] <= cut) { left[row.label]++; n++; }
          if (n === set.length) continue;
          let gain = 0;
          for (let k=0; k<left.length; k++)
            gain += left[k]**2 / n + (totals[k]-left[k])**2 / (set.length-n);
          if (gain > best) { best=gain; feature=f; split=cut; }
        }
        if (best < 0) return winner;
        const lo=[], hi=[];
        for (const row of set) (row.a[feature] <= split ? lo : hi).push(row);
        return [feature,split,grow(lo,depth+1),grow(hi,depth+1)];
      }
      return Array.from({length: 12}, () => {
        const sample = [];
        for (const row of rows) {
          if (row.label > 1) {
            for (let n=0; n<5; n++) sample.push(row);
          } else if (random(row.label ? 3 : 6) === 0) sample.push(row);
        }
        return grow(sample,0);
      });
    }
    return {id: hash >>> 0, small: fit(1), large: fit(2)};
  }

  function predictTiles(views, trees, size, x, y) {
    const votes = classes.map(() => []);
    for (const view of views) {
      const a = features(view,x,y,size), counts = new Uint16Array(classes.length);
      for (let node of trees) {
        while (Array.isArray(node)) node = node[a[node[0]] <= node[1] ? 2 : 3];
        counts[node]++;
      }
      counts.forEach((v,k) => votes[k].push(v / trees.length));
    }
    return votes.map((scores) => {
      scores.sort((a,b) => b-a);
      return scores.length === 1 ? scores[0] : (scores[0]+scores[1])/2;
    });
  }

  function learn(views, items, palette, complete = false) {
    return {
      forest: complete ? [trainTiles(views, items, palette)].filter(Boolean) : [],
      caps: learnCaps(views, items),
      objects: learnObjects(views, items, palette),
      // Aus einem einzigen Bild lernen wir keine Mauern: zu viele stehen halb verdeckt
      cells: views.length > 1 ? learnCells(views, items, palette) : [],
    };
  }
  // Neue Vorlagen dazunehmen. Was fast gleich schon da ist, bleibt draußen, sonst wird es langsam.
  function merge(library, extra) {
    const add = (old, fresh, same) => {
      const known = old.map((t) => [t, unpack(t)]);
      return old.concat(
        fresh.filter((t) => {
          const f = unpack(t);
          return !known.some(
            ([k, u]) =>
              same(k, t) &&
              similarity(u, f.colour, f.weight) > 0.85 &&
              // Beide Richtungen: Der eine Umriss darf nicht nur ein Teil des anderen sein
              Math.min(k.total, t.total) > 0.6 * Math.max(k.total, t.total),
          );
        }),
      );
    };
    return {
      forest: [...new Map([...(library.forest || []), ...(extra.forest || [])]
        .map((group) => [group.id,group])).values()].slice(-32),
      caps: mergeCaps(library.caps, extra.caps),
      objects: add(
        library.objects,
        extra.objects,
        (a, b) => a.key === b.key && a.level === b.level && a.variant === b.variant,
      ),
      cells: add(library.cells, extra.cells, (a, b) => a.wall === b.wall && a.level === b.level),
    };
  }

  // ---------------------------------------------------------------- 3. Erkennen

  // Anteil der Vorlage, der an dieser Stelle passt. step > 1 = grobe, schnelle Vorprüfung.
  // Diese Funktion läuft viele Millionen Mal, darum ist sie auf Tempo geschrieben: "start" und
  // t.jump sind direkte Positionen im Zahlenfeld, der Rand des Normbilds fängt alles ab.
  function scoreAt(t, px, start, step) {
    const { jump, colour, weight } = t;
    let hit = 0,
      seen = 0;
    for (let i = 0; i < weight.length; i += step) {
      const o = start + jump[i],
        r = px[o];
      if (r < 0) continue;
      const w = weight[i],
        d =
          (Math.abs(r - colour[3 * i]) +
            Math.abs(px[o + 1] - colour[3 * i + 1]) +
            Math.abs(px[o + 2] - colour[3 * i + 2])) /
          3;
      seen += w;
      if (d < SAME) hit += w;
      else if (d < DIFFERENT) hit += (w * (DIFFERENT - d)) / (DIFFERENT - SAME);
    }
    // Weniger als die Hälfte im Bild: keine Aussage möglich (-1)
    return seen * step < 0.5 * t.total ? -1 : hit / seen;
  }
  function startOf(x, y, size, du = 0, dv = 0) {
    const [u, v] = centre(x, y, size);
    return 3 * ((v + dv) * W + u + du);
  }
  const score = (t, px, x, y, step = 1, du = 0, dv = 0) =>
    scoreAt(t, px, startOf(x, y, t.size, du, dv), step);
  // Startpositionen für jede Rasterposition und Drehung nur einmal je Größe ausrechnen
  function startTable(size, views) {
    const table = new Int32Array(N * N * views.length);
    for (let x = 0; x <= N - size; x++)
      for (let y = 0; y <= N - size; y++)
        views.forEach((v, k) => {
          table[(x + N * y) * views.length + k] = startOf(...rotate(x, y, size, v.n), size);
        });
    return table;
  }

  // Raster ohne Vorwissen finden. Der grüne Boden hört genau an der Rastergrenze auf. Wir suchen
  // also nur, wo die Bodenfarbe anfängt und endet. Zoom und Bildausschnitt sind dadurch egal.
  // Rückgabe: geo wie bei normalise oder null, wenn die Grenzen nicht eindeutig sind.
  // Manchmal hat die Umgebung dieselbe Farbe wie der Boden. Dann zählt nur glatter Boden, denn die
  // Wiese außerhalb des Rasters ist mit Grashalmen gezeichnet und deshalb rau.
  const findGrid = (image) => groundEdges(image, false) || groundEdges(image, true);
  function groundEdges({ rgba, width, height }, smoothOnly) {
    const at = (x, y) => 4 * (y * width + x),
      counts = new Map();
    // Häufigste Farbe in der Bildmitte = Boden
    for (let y = height >> 2; y < (3 * height) >> 2; y += 2)
      for (let x = width >> 2; x < (3 * width) >> 2; x += 2) {
        const o = at(x, y),
          key = ((rgba[o] >> 3) << 10) | ((rgba[o + 1] >> 3) << 5) | (rgba[o + 2] >> 3);
        let e = counts.get(key);
        if (!e) counts.set(key, (e = [0, 0, 0, 0]));
        e[0]++;
        for (let c = 0; c < 3; c++) e[c + 1] += rgba[o + c];
      }
    const top = [...counts.values()].sort((a, b) => b[0] - a[0])[0],
      ground = top.slice(1).map((v) => v / top[0]);
    // Schräge Achsen: p wächst nur mit x im Raster, q nur mit y. Auf ihnen ist das Raster ein
    // einfaches Quadrat. 0,75 ist das feste Verhältnis von Kachelhöhe zu Kachelbreite.
    const shift = Math.ceil(0.75 * width),
      p = new Float64Array(shift + height),
      q = new Float64Array(shift + height);
    const isGround = (x, y) => colourDistance(rgba, at(x, y), ground, 0) < 16,
      isSmooth = (x, y) => {
        // links gegen rechts und oben gegen unten, damit keine Seite bevorzugt wird
        const green = (u, v) =>
          rgba[at(Math.min(width - 1, Math.max(0, u)), Math.min(height - 1, Math.max(0, v))) + 1];
        return (
          Math.abs(green(x - 3, y) - green(x + 3, y)) < 7 &&
          Math.abs(green(x, y - 3) - green(x, y + 3)) < 7
        );
      };
    const count = (x, y) => {
      p[Math.round(0.75 * x + y)]++;
      q[Math.round(shift - 0.75 * x + y)]++;
    };
    const block = smoothOnly ? 16 : 2; // Kantenlänge der Bildstücke, über die gemeinsam entschieden wird
    for (let top = 0; top < height; top += block)
      for (let left = 0; left < width; left += block) {
        const hits = [];
        for (let y = top; y < Math.min(height, top + block); y += 2)
          for (let x = left; x < Math.min(width, left + block); x += 2)
            if (isGround(x, y) && (!smoothOnly || isSmooth(x, y))) hits.push([x, y]);
        if (hits.length >= (block * block) / 8) hits.forEach(([x, y]) => count(x, y));
      }
    // Von der Mitte nach außen laufen, bis eine Kachel lang fast kein Boden mehr kommt
    const range = (line) => {
      const total = line.reduce((a, b) => a + b, 0),
        gap = Math.round(height / 45);
      let sum = 0,
        middle = 0;
      while (sum < total / 2) sum += line[middle++];
      const limit = ((total / line.length) * gap) / 25;
      const edge = (step) => {
        let at = middle;
        for (; at > 0 && at < line.length; at += step) {
          let inside = 0;
          for (let k = 1; k <= gap; k++) inside += line[at + step * k] || 0;
          if (inside < limit) break;
        }
        return at;
      };
      return [edge(-1), edge(1)];
    };
    const [p0, p1] = range(p),
      [q0, q1] = range(q).map((v) => v - shift),
      sideP = p1 - p0,
      sideQ = q1 - q0,
      side = (sideP + sideQ) / 2;
    if (side < height / 3 || Math.abs(sideP - sideQ) > 0.04 * side) return null;
    const dy = side / (2 * N),
      dx = dy / 0.75,
      // Rastermitte, zurück in normale Bildkoordinaten
      cp = (p0 + p1) / 2,
      cq = (q0 + q1) / 2;
    const x = (cp - cq) / 1.5,
      y = (cp + cq) / 2 - N * dy;
    // Die ganze Basis soll zu sehen sein. Ragt das Raster weit aus dem Bild, war es nicht der Boden.
    const outside = Math.max(N * dx - x, x + N * dx - width, -y, y + 2 * N * dy - height);
    if (outside > 0.1 * height) return null;
    return { x, y, dx, dy };
  }

  // Bei abgeschnittenen Bildrändern bleibt der Abstand der Kacheln messbar.
  // Kontrast auf beide Diagonalen projizieren und die gemeinsame Periode suchen.
  // Die absolute Position ist nur eine Schätzung, ein ganzer Kachelversatz ist möglich.
  function periodicGrid({width:w, height:h, rgba}) {
    if (w < 700 || h < 360 || w/h < 1.15 || w/h > 2.8) return null;
    const center = w+h, a = new Float64Array(2*center), b = a.slice();
    let mass = 0;
    for (let y=2; y<h-2; y++)
      for (let x=Math.round(w*.15); x<w*.85; x++) {
        const i = 4*(x+y*w), d = Math.abs(rgba[i+4]-rgba[i-4])+Math.abs(rgba[i+4*w]-rgba[i-4*w]);
        const u = (x-w/2)*.75, v = y-h/2;
        a[center+Math.round(v+u)] += d;
        b[center+Math.round(v-u)] += d;
        mass += d;
      }
    if (mass < w*h*2) return null;
    let peak = 0, dx = 0;
    for (let half=w/140; half<w/82; half+=w/90000) {
      let ac=0, as=0, bc=0, bs=0;
      const freq = 2*Math.PI/(1.5*half);
      for (let j=0; j<a.length; j++) {
        if (!a[j] && !b[j]) continue;
        const c = Math.cos(freq*j), s = Math.sin(freq*j);
        ac+=a[j]*c; as+=a[j]*s; bc+=b[j]*c; bs+=b[j]*s;
      }
      const strength = (Math.hypot(ac,as)+Math.hypot(bc,bs))/mass;
      if (strength > peak) { peak = strength; dx = half; }
    }
    if (peak < .018) return null;
    const dy = dx*.75;
    return {x:w*.498, y:h*.48-N*dy, dx, dy};
  }

  function coverage({width,height}, {x,y,dx,dy}) {
    const edges = [];
    if (y < 0) edges.push("oben");
    if (x + N*dx > width) edges.push("rechts");
    if (y + 2*N*dy > height) edges.push("unten");
    if (x - N*dx < 0) edges.push("links");
    let missing=0;
    for (let i=0;i<N;i++) for (let j=0;j<N;j++) {
      const u=x+(i-j)*dx, v=y+(i+j+1)*dy;
      if (u<0 || u>=width || v<0 || v>=height) missing++;
    }
    return {edges, missing, small:dx<10};
  }

  // Raster nachziehen. Zoom oder Ausschnitt weichen oft um ein paar Pixel ab. Wir suchen sichere
  // Treffer auch leicht versetzt und rechnen aus den Versätzen Maßstab und Verschiebung aus.
  function refine(image, geo, library, gallery = false) {
    const objects = library.objects.filter((t) => !t.trap && t.size > 1 && t.weight.length > 600);
    let px = normalise(image, geo, gallery);
    let wide = false; // Erst nur nah suchen. Passt das Raster schon, ist das nach Sekunden fertig.
    for (let round = 0; round < 6; round++) {
      const shifts = wide ? (gallery ? [-12,-8,-4,0,4,8,12] : [-9,-6,-3,0,3,6,9]) : [0],
        rough = [];
      for (const t of objects.filter(t => !(wide && gallery) ||
          ["Blacksmith","Army Camp","Super Wizard Tower","Barracks","Elixir Collector",
           "Spiky Tower","Firecracker Tower","Firespitter","Dark Barracks","Crafting Station",
           "Revenge Tower","Multi Gear Tower","Multi Archer Tower","Hero Hall"].includes(t.key)))
        for (let x = 0; x <= N - t.size; x++)
          for (let y = 0; y <= N - t.size; y++)
            for (const du of shifts)
              for (const dv of shifts) {
                const s = score(t, px, x, y, 31, du, dv);
                if (s > 0.6) rough.push({ t, x, y, du, dv, s });
              }
      rough.sort((a, b) => b.s - a.s);
      const hits = [],
        near = (a, b) => Math.abs(a.x - b.x) < 3 && Math.abs(a.y - b.y) < 3;
      for (const r of rough.slice(0, 1500)) {
        if (hits.length >= 45) break;
        if (hits.some((h) => near(h, r)) || !(score(r.t, px, r.x, r.y, 5, r.du, r.dv) > 0.5)) continue;
        let best = { s: 0 };
        for (let du = r.du - 3; du <= r.du + 3; du++)
          for (let dv = r.dv - 3; dv <= r.dv + 3; dv++) {
            const s = score(r.t, px, r.x, r.y, 3, du, dv);
            if (s > best.s) best = { s, du, dv };
          }
        if (best.s > (gallery ? 0.68 : 0.75)) hits.push({ x: r.x, y: r.y, size: r.t.size, ...best });
      }
      if (hits.length < (wide ? 8 : gallery ? 14 : 25)) {
        // Zu wenig Treffer in der Nähe: einmal in weitem Umkreis suchen
        if (wide || round > 3) return { geo, px, hits: hits.length, ok: false };
        wide = true;
        continue;
      }
      wide = false;
      // Versatz = Maßstabsfehler * Abstand + Verschiebung. Zwei Treffer legen das fest, wir nehmen
      // das Paar, dem die meisten anderen zustimmen (RANSAC). Einzelne Fehltreffer stören so nicht.
      const points = hits.map((h) => {
        const [u, v] = centre(h.x, h.y, h.size);
        return { u: u - PAD_X - N * TX, v: v - PAD_Y, du: h.du, dv: h.dv };
      });
      const fit = (list) => {
        const mean = (k) => list.reduce((s, p) => s + p[k], 0) / list.length,
          [mu, mv, mdu, mdv] = ["u", "v", "du", "dv"].map(mean);
        let top = 0,
          bottom = 0;
        for (const p of list) {
          top += (p.u - mu) * (p.du - mdu) + (p.v - mv) * (p.dv - mdv);
          bottom += (p.u - mu) ** 2 + (p.v - mv) ** 2;
        }
        const scale = bottom ? top / bottom : 0;
        return { scale, du: mdu - scale * mu, dv: mdv - scale * mv };
      };
      let inliers = [];
      for (let a = 0; a < points.length; a++)
        for (let b = a + 1; b < points.length; b++) {
          const f = fit([points[a], points[b]]);
          if (Math.abs(f.scale) > 0.03) continue;
          const agree = points.filter(
            (p) =>
              Math.hypot(p.du - f.scale * p.u - f.du, p.dv - f.scale * p.v - f.dv) < 1.6,
          );
          if (agree.length > inliers.length) inliers = agree;
        }
      if (inliers.length < 6) return { geo, px, hits: inliers.length, ok: false };
      const f = fit(inliers);
      geo = {
        x: geo.x + (f.du * geo.dx) / TX,
        y: geo.y + (f.dv * geo.dy) / TY,
        dx: geo.dx * (1 + f.scale),
        dy: geo.dy * (1 + f.scale),
      };
      const moved = Math.hypot(f.du, f.dv) + Math.abs(f.scale) * N * TX;
      if (moved > 0.3) px = normalise(image, geo, gallery);
      if (moved < 0.8) return { geo, px, hits: inliers.length, ok: true };
    }
    return { geo, px, hits: 0, ok: false };
  }

  // limits: Höchstzahl je Typ. fixed: schon gesetzte Objekte, sie bleiben unberührt.
  // Rückgabe: [{key, level, x, y, score, sure}]. sure = false sind Vorschläge zum Prüfen.
  // Die Kamera dreht die Blickrichtung je Bild um zwei Achtelschritte.
  // Flaggen zeigen ihr Symbol in allen Ansichten frontal.
  function readDefense(views, item, model, directions) {
    const spec = model?.[item.key];
    if (!spec || !views.length) return null;
    const { names, points, colors } = spec;
    const flag = item.key === "EmptyHeroFlag", size = item.key === "Firespitter" ? 3 : 2;
    const scores = names.map(() => []);
    for (const {px,n,ok} of views) {
      if (ok === false) continue;
      const [u,v] = centre(...rotate(item.x,item.y,size,n),size);
      const hits = new Float64Array(names.length);
      let total = 0;
      for (let j=0; j<points.length; j++) {
        const [dx,dy,w] = points[j], i=3*((v+dy)*W+u+dx);
        if (px[i] < 0) continue;
        total += w;
        for (let t=0; t<names.length; t++) {
          const rgb = colors[t], p=3*j;
          const d = (Math.abs(px[i]-8*rgb[p]) + Math.abs(px[i+1]-8*rgb[p+1]) +
            Math.abs(px[i+2]-8*rgb[p+2])) / 3;
          hits[t] += w * Math.min(1,Math.max(0,(58-d)/46));
        }
      }
      if (!total) continue;
      names.forEach((name,k) => {
        const angle = (directions.indexOf(name) + 2*n) % 8;
        scores[k].push(hits[flag ? k : names.indexOf(directions[angle])] / total);
      });
    }
    if (!scores[0].length) return null;
    const ranked = names.map((value,k) => {
      const row = scores[k].sort((a,b) => b-a);
      if (row.length >= 3) row.pop();
      return {value, score: row.reduce((a,b) => a+b,0)/row.length};
    }).sort((a,b) => b.score-a.score);
    const best = ranked[0];
    const cutoff = views.length === 1 ? 0.86 : flag ? 0.78 : 0.74;
    return best.score >= cutoff && best.score-ranked[1].score >= 0.09 ? best : null;
  }

  // A second gallery picture can be a wall-only view, a different angle or
  // an unrelated screenshot. Use it only on a matching, light, cleared field.
  function wallLayer(main, other, geo) {
    const {width, height, rgba} = other;
    if (width !== main.width || height !== main.height || geo.dx < 8) return null;
    const mask = new Float32Array(N*N);
    let occupied = 0, shared = 0, bare = 0, changed = 0;
    for (let x = 0; x < N; x++) for (let y = 0; y < N; y++) {
      const u = Math.round(geo.x + geo.dx*(x-y)), v = Math.round(geo.y + geo.dy*(x+y+1));
      let dark = 0, gold = 0, same = 0;
      for (let j = -13; j <= 2; j++) for (let i = -4; i <= 4; i++) {
        const a = u + Math.round(i*geo.dx/14), b = v + Math.round(j*geo.dy/10.5);
        if (a < 0 || a >= width || b < 0 || b >= height) return null;
        const k = 4*(a+b*width);
        if (j >= -2 && rgba[k] < 145 && rgba[k+1] < 145) dark++;
        if (rgba[k]-rgba[k+2] > 100 || rgba[k+1]-rgba[k+2] > 78) gold++;
        if (colourDistance(rgba, k, main.rgba, k) < 22) same++;
      }
      const evidence = Math.max(dark, 2*gold);
      if (evidence >= 9) mask[x+N*y] = evidence;
      if (evidence >= 16) {
        occupied++;
        if (same > 65) shared++;
      } else if (evidence <= 3) {
        bare++;
        if (same < 55) changed++;
      }
    }
    return occupied >= 260 && occupied <= 400 && shared > occupied*0.55 &&
      bare > 1200 && changed > 350 ? mask : null;
  }

  function recognise(views, library, palette, limits, fixed = [], progress = () => {}, defense = null, mask = null) {
    const SURE = 0.7, // darunter nur ein gelber Vorschlag
      LIKELY = 0.6, // ab hier bekommt ein Gebäude seinen Platz noch vor den Mauern
      MAYBE = mask ? 0.45 : 0.5, // additional suggestions only on cleared wall views
      TRAP = 0.8;
    const used = new Uint8Array(N * N),
      count = {},
      found = [];
    const block = (o, size) => {
      for (let a = 0; a < size; a++)
        for (let b = 0; b < size; b++) used[o.x + a + N * (o.y + b)] = 1;
      count[o.key] = (count[o.key] || 0) + 1;
    };
    for (const item of fixed) block(item, palette[item.key].w);
    if (mask) {
      // Protect strong wall evidence from being covered by a building match.
      for (let i = 0; i < mask.length; i++) {
        if (used[i] || mask[i] < 20 || (count.Wall || 0) >= limits.Wall) continue;
        const wall = {key:"Wall", x:i%N, y:Math.floor(i/N), level:palette.Wall.level, sure:true};
        block(wall, 1);
        found.push(wall);
      }
    }
    const isFree = (x, y, size) => {
      for (let a = 0; a < size; a++)
        for (let b = 0; b < size; b++) if (used[x + a + N * (y + b)]) return false;
      return true;
    };
    // Bewertung über alle Drehungen. In einer kann ein hohes Gebäude davor stehen, darum zählt der
    // Mittelwert der besseren Hälfte: von vier Bildern die zwei besten.
    const tables = { 1: startTable(1, views) },
      halfOfViews = Math.ceil(views.length / 2);
    for (const t of library.objects) tables[t.size] ??= startTable(t.size, views);
    const rate = (t, x, y, step) => {
      const table = tables[t.size],
        first = (x + N * y) * views.length;
      let a = -1,
        b = -1;
      for (let k = 0; k < views.length; k++) {
        const s = scoreAt(t, views[k].px, table[first + k], step);
        if (s > a) {
          b = a;
          a = s;
        } else if (s > b) b = s;
      }
      return halfOfViews < 2 || b < 0 ? a : (a + b) / 2;
    };

    // Alle Vorlagen auf alle freien Positionen legen
    const candidates = [];
    library.objects.forEach((t, k) => {
      progress((0.7 * k) / library.objects.length);
      // Nur für Gigabomben und rote Luftbomben sind schwächere Treffer zuverlässig genug
      // für die spätere Vorschlagsrunde.
      // Sehr schwache Fallenmasken passen auch auf den Rand der Karte.
      // Ohne bessere Alternative des gleichen Typs bleibt die Vorlage nutzbar.
      if (t.trap && t.total < 60 * 255 && library.objects.some(
        (other) => other.key === t.key && other.level === t.level && other.total >= 60 * 255
      )) return;
      const minimum = !t.trap ? MAYBE :
        (t.key === "Air Bomb" || t.key === "Giga Bomb") ? 0.69 : TRAP;
      for (let x = 0; x <= N - t.size; x++)
        for (let y = 0; y <= N - t.size; y++) {
          // Erst sehr grob, dann grob, dann genau: Fast alle Positionen scheiden sofort aus
          if (
            !isFree(x, y, t.size) ||
            rate(t, x, y, 37) < minimum - 0.25 ||
            rate(t, x, y, 11) < minimum - 0.15
          )
            continue;
          const s = rate(t, x, y, 1);
          if (s >= minimum) candidates.push({ t, x, y, s });
        }
    });
    candidates.sort((a, b) => b.s - a.s);
    // Der beste Treffer bekommt seinen Platz zuerst, Überschneidungen fallen weg
    const place = (accept) => {
      for (const { t, x, y, s } of candidates) {
        if (!accept(t, s) || (count[t.key] || 0) >= (limits[t.key] ?? 0) || !isFree(x, y, t.size))
          continue;
        const item = { key: t.key, level: t.level, x, y, score: s, sure: s >= (t.trap ? TRAP : SURE) };
        if (t.variant) item.variant = t.variant;
        block(item, t.size);
        found.push(item);
      }
    };
    // Für Flaggen ist das Symbol zuverlässiger als das Fundament.
    if (defense?.model?.EmptyHeroFlag && views.length >= 2 &&
        (count.EmptyHeroFlag || 0) < limits.EmptyHeroFlag) {
      const flags = [];
      for (let x=0; x<=N-2; x++)
        for (let y=0; y<=N-2; y++) {
          if (!isFree(x,y,2)) continue;
          const flag = {key:"EmptyHeroFlag",x,y,level:1};
          const match = readDefense(views,flag,defense.model,defense.directions);
          if (match) flags.push({...flag,score:match.score,sure:true});
        }
      for (const flag of flags.sort((a,b) => b.score-a.score)) {
        if (count.EmptyHeroFlag >= limits.EmptyHeroFlag) break;
        if (!isFree(flag.x,flag.y,2)) continue;
        block(flag,2);
        found.push(flag);
      }
    }
    place((t, s) => !t.trap && s >= LIKELY);
    // Fallen vor den Mauern, sonst schnappen ihnen die Mauern das Feld weg. Sie sind klein und
    // leicht zu verwechseln, deshalb gilt für sie die strengere Grenze TRAP.
    // Fehlende Fallen ergänzen und falsche Vorlagentreffer herausfiltern.
    // Ein niedriger Stimmenanteil rechtfertigt höchstens einen Vorschlag.
    const single = views.length === 1 && !mask && library.forest?.length >= 3;
    const trained = (views.length === 4 || single) && library.forest?.length >= 3;
    const wallVotes = new Float32Array(N*N);
    if (trained) {
      const trees = [null, library.forest.flatMap((f) => f.small),
        library.forest.flatMap((f) => f.large)];
      const match = new Map(), traps = [];
      for (const c of candidates) {
        if (!c.t.trap) continue;
        const id = c.t.key + ":" + (c.x + N*c.y);
        if (!match.has(id)) match.set(id,c);
      }
      for (const size of [1,2])
        for (let x=0; x<=N-size; x++)
          for (let y=0; y<=N-size; y++) {
            if (!isFree(x,y,size)) continue;
            const votes = predictTiles(views,trees[size],size,x,y);
            const cell = x + N*y;
            if (size === 1) wallVotes[cell] = votes[1];
            if (single) continue;
            for (let k=2; k<classes.length; k++) {
              const key = classes[k];
              if (palette[key]?.w !== size) continue;
              const hit = match.get(key + ":" + cell);
              const v = votes[k], s = hit?.s || 0;
              if (v < (key === "Air Bomb" ? 0.21 : 0.16) && !(s >= TRAP && v >= 0.055)) continue;
              const sure = (s >= TRAP && v >= 0.12) || v >= 0.35;
              traps.push({key, x, y, level: hit?.t.level || palette[key].level,
                score: v + 0.25*s, sure});
            }
          }
      if (single) place((t,s) => t.trap && s >= TRAP);
      traps.sort((a,b) => b.score-a.score);
      for (const item of traps) {
        const size = palette[item.key].w;
        if ((count[item.key] || 0) >= (limits[item.key] ?? 0) || !isFree(item.x,item.y,size)) continue;
        block(item,size);
        found.push(item);
      }
    } else place((t, s) => t.trap && s >= TRAP);


    // Mauern: Passt das Feld besser zu "Mauer" oder zu "keine Mauer"?
    const margin = new Float32Array(N * N).fill(-9),
      level = new Uint8Array(N * N);
    for (let x = 0; x < N; x++) {
      progress(0.7 + (0.3 * x) / N);
      for (let y = 0; y < N; y++) {
        if (used[x + N * y]) continue;
        let wall = 0,
          empty = 0;
        for (const t of library.cells) {
          const best = t.wall ? wall : empty;
          if (rate(t, x, y, 11) < best - 0.12) continue;
          const s = rate(t, x, y, 1);
          if (s <= best) continue;
          if (t.wall) {
            wall = s;
            level[x + N * y] = t.level;
          } else empty = s;
        }
        margin[x + N * y] = wall - empty;
      }
    }
    if (views.length >= 3 && library.caps?.length) {
      for (let i = 0; i < margin.length; i++) {
        if (used[i] || margin[i] > 0.15 || !level[i]) continue;
        const errors = views.map((view) => {
          const sample = cap(view, i % N, Math.floor(i / N));
          if (!sample) return Infinity;
          let best = Infinity;
          for (const ref of library.caps)
            best = Math.min(best, distance(sample, ref, best));
          return Math.sqrt(best / sample.length);
        }).sort((a, b) => a - b);
        // Zwei unabhängige Ansichten müssen zur Mauer passen.
        if (errors[1] < 15) margin[i] = Math.max(margin[i], 0.25 - errors[1] / 120);
      }
    }
    // Mauern stehen selten allein: Nachbarn mit Mauer geben einen kleinen Bonus
    const walls = [];
    for (let x = 0; x < N; x++)
      for (let y = 0; y < N; y++) {
        if (used[x + N * y]) continue;
        const neighbours = [[1, 0], [-1, 0], [0, 1], [0, -1]].filter(
          ([a, b]) =>
            x + a >= 0 && y + b >= 0 && x + a < N && y + b < N && margin[x + a + N * (y + b)] > -0.02,
        ).length;
        const s = margin[x + N * y] + 0.06 * (Math.min(neighbours, 2) - 1);
        // Darunter ist es fast immer nur Wiese (gemessen an drei Basen)
        const v = wallVotes[x + N*y];
        if (mask) {
          const evidence = mask[x+N*y];
          if (evidence) walls.push({key:"Wall", x, y, level:palette.Wall.level,
            score:evidence, sure:false});
        } else if (single) {
          if (level[x+N*y] && (v >= 0.46 || (v >= 0.18 && s > 0.04) || s >= 0.17))
            walls.push({key:"Wall", x, y, level:level[x+N*y], score:v+0.9*s,
              sure: v >= 0.62 && s >= 0.05});
        } else if (trained) {
          if (v >= 0.32 || (s > 0.05 && v >= 0.09) || s >= 0.18)
            walls.push({ key: "Wall", level: level[x+N*y] || palette.Wall.level,
              x, y, score: v + 0.7*Math.max(-0.15, Math.min(0.35,s)),
              sure: v >= 0.70 || (v >= 0.32 && s >= 0.10) });
        } else if (s > 0.05)
          walls.push({ key: "Wall", level: level[x+N*y], x, y, score: s,
            sure: s >= 0.10 || views.length < 3 || !library.caps?.length });
      }
    walls.sort((a, b) => b.score - a.score);
    for (const w of walls.slice(0, Math.max(0, (limits.Wall ?? 0) - (count.Wall || 0)))) {
      block(w, 1);
      found.push(w);
    }
    // Was jetzt noch passt, ist unsicher und wird nur vorgeschlagen
    place((t) => !t.trap);
    if (!trained || single) place((t) => t.trap);
    return found;
  }

  // ---------------------------------------------------------------- Speichern

  // Zahlenlisten als Text (base64), damit die Datei klein bleibt
  const toText = (array) => {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    let s = "";
    for (let i = 0; i < bytes.length; i += 4096)
      s += String.fromCharCode(...bytes.subarray(i, i + 4096));
    return btoa(s);
  };
  const toBytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  const save = (library) => {
    const plain = ({ jump, total, index, colour, weight, ...rest }) => ({
      ...rest,
      index: toText(index),
      colour: toText(colour),
      weight: toText(weight),
    });
    return {
      format: "coc-ai-templates",
      version: 1,
      forest: library.forest || [],
      caps: library.caps || [],
      objects: library.objects.map(plain),
      cells: library.cells.map(plain),
    };
  };
  const open = (saved) => {
    if (saved?.format !== "coc-ai-templates" || saved.version !== 1)
      throw Error("Keine gültigen Vorlagen.");
    const full = (t) =>
      prepare({
        ...t,
        index: new Uint16Array(toBytes(t.index).buffer),
        colour: toBytes(t.colour),
        weight: toBytes(t.weight),
      });
    return { forest: saved.forest || [], caps: saved.caps || [], objects: saved.objects.map(full), cells: saved.cells.map(full) };
  };

  return { periodicGrid, coverage, readDefense, trainTiles, normalise, learn, merge, findGrid, refine, recognise, wallLayer, save, open };
}
if (typeof module !== "undefined") module.exports = createVision;
