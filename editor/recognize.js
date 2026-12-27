"use strict";
/*
 * Building detection for the layout editor (template matching).
 *
 * Clash of Clans always draws a building from the same direction, so its sprite is almost identical on
 * every base. A template comparison is sufficient, a neural network is not needed.
 *
 *   1. normalise  Scales every screenshot so that a tile is 32 x 24 pixels and the ground has a fixed color.
 *   2. learn      Cuts each building out of a labeled base and merges several sections of one type into a
 *                 template. Pixels that agree in all sections belong to the building and get a high
 *                 weight. Changing pixels (neighbors, background, rotating parts) get a low weight.
 *   3. recognise  Compares each template with each grid position. The score is the matching share of the
 *                 template: 1 = everything, about 0.3 = chance.
 *
 * Only learned appearances are detected. Another level or skin needs its own template, so the level comes
 * from the template as well.
 *
 * Everything is inside one function, so that the editor can start the same code in a web worker.
 */
function createVision() {
  const N = 44; // tiles per side
  // Normalized image: half the width and height of a tile, plus a margin for tall buildings
  const TX = 16,
    TY = 12,
    PAD_X = 48,
    PAD_Y = 100,
    W = 2 * N * TX + 2 * PAD_X,
    H = 2 * N * TY + PAD_Y + 40;
  const GROUND = [151, 143, 77]; // ground color in the normalized image
  const SAME = 18, // pixels up to this color distance count as equal
    SECOND_LOOK = 0.72, // below this score, a section counts as another appearance
    DIFFERENT = 54; // from here on completely different, partially different in between
  const agreement = (d) =>
    d < SAME ? 1 : d > DIFFERENT ? 0 : (DIFFERENT - d) / (DIFFERENT - SAME);
  const colourDistance = (a, i, b, j) =>
    (Math.abs(a[i] - b[j]) +
      Math.abs(a[i + 1] - b[j + 1]) +
      Math.abs(a[i + 2] - b[j + 2])) /
    3;

  // ---------------------------------------------------------------- 1. Normalized image

  // geo describes the grid in the screenshot: x,y = upper corner, dx,dy = half a tile in pixels.
  // Returns three color values per pixel, -1 means outside the screenshot.
  function normalise({ rgba, width, height }, geo, gallery = false) {
    const out = new Float32Array(W * H * 3).fill(-1),
      kx = geo.dx / TX,
      ky = geo.dy / TY,
      // When reducing, average several points, otherwise fine lines flicker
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
            // Bilinear: mixture of the four neighboring pixels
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
    // The most frequent color in the grid is the ground. It is used to adjust the brightness.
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
    if (!top) throw Error("The grid is outside the image.");
    const ground = top.slice(1).map((v) => Math.max(1, v / top[0])),
      gain = GROUND.map((v, c) => v / ground[c]);
    // On bright sand the global gain darkens every building as if it were grass.
    if (gallery && ground[0] > 170 && ground[0] > ground[1] && ground[1] > ground[2]) {
      for (let i = 0; i < out.length; i++) if (out[i] >= 0) out[i] *= 0.9;
      return out;
    }
    if (Math.max(...gain) < 1.3 * Math.min(...gain)) {
      // Known scenery, only brighter or darker
      for (let o = 0; o < out.length; o += 3)
        if (out[o] >= 0) for (let c = 0; c < 3; c++) out[o + c] *= gain[c];
      return out;
    }
    // Other scenery, for example a bright green meadow. The buildings keep their normal colors there, so
    // only the ground is recolored. It is identified by its hue (red and blue relative to green), while
    // shadow and brightness may differ.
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

  // ---------------------------------------------------------------- Grid geometry

  // Position after n quarter turns of the camera (same rotation as in the editor)
  function rotate(x, y, size, n) {
    for (let i = 0; i < n; i++) [x, y] = [N - y - size, x];
    return [x, y];
  }
  // Center of the footprint in the normalized image
  const centre = (x, y, size) => [
    PAD_X + N * TX + TX * (x - y),
    PAD_Y + TY * (x + y + size),
  ];
  // All pixels that an object of this size can cover, relative to its center, with space above for tall
  // buildings. Large objects are sampled only at every second pixel.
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

  // ---------------------------------------------------------------- 2. Learning

  // Merge several sections. For each pixel, the section closest to the majority wins. This removes
  // neighboring buildings that cover the object in only one rotation.
  // keepGround: for wall tiles, the ground counts as well, because "empty" is a possible answer there.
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
        : // Pixels that almost look like ground (shadows) do not count. Otherwise the template would
          // also match an empty tile.
          1 - agreement(colourDistance(best, 3 * i, GROUND, 0));
      weight[i] = Math.exp(-((spread / 16) ** 2)) * notGround;
    }
    return { colour, weight };
  }
  // Share of a section that matches a merged template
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
  // Keep only the important pixels. extra: key, level, trap ...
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
  // Converts the stored pixel indices to offsets in the normalized image and sums the weights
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

  // A single section has no majority that would remove its neighbors, so only the area directly above
  // the object's own footprint is kept.
  function onlyAbove(pixels, size) {
    const out = pixels.slice();
    offsets(size).forEach(([dx, dy], i) => {
      const side = Math.abs(dx) / TX;
      if (side > size - 0.5 || (dy > 0 && side + dy / TY > size) || dy < -size * TY - 22)
        out.fill(-1, 3 * i, 3 * i + 3);
    });
    return out;
  }

  // views: [{n: quarter turns, px: normalized image}], items: the labeled objects
  function learnObjects(views, items, palette) {
    const groups = [];
    for (const item of items) {
      if (item.key === "Wall") continue;
      const { w: size, group } = palette[item.key],
        crops = views.map((v) => crop(v.px, ...rotate(item.x, item.y, size, v.n), size)),
        fused = fuse(crops);
      // Equal appearances share a group, another skin gets its own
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
      // Second appearance: the Revenge Tower changes its form and cannons rotate. A section that matches
      // the common template poorly gets its own template.
      if (size > 2)
        for (const c of crops)
          if (looks.every((f) => similarity(f, c) < SECOND_LOOK)) looks.push(fuse([onlyAbove(c, size)]));
      return looks.map((f) => pack(f, size, extra));
    });
  }

  // The look of a wall depends on its neighbors. Each neighborhood therefore gets its own templates, for
  // wall tiles AND for empty tiles, which are compared later.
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
        // 30 evenly distributed sections are sufficient and save computation time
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
  // Small patterns of the wall top. Connections and shadows of neighboring tiles
  // interfere less here than with complete tiles.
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
      // Learn only sections that are similar in several rotations.
      for (const a of looks)
        if (looks.some((b) => a !== b && distance(a,b) < 18 ** 2 * a.length)) samples.push(a);
    }
    return mergeCaps([], samples);
  }
  // One group of decision trees per corrected base. The features contain only
  // local image values, no coordinates or base names.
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
    // Learning the same image series again replaces its trees.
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
      // Random features, threshold with the largest Gini gain.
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
      // Walls are not learned from a single image, because too many are half covered
      cells: views.length > 1 ? learnCells(views, items, palette) : [],
    };
  }
  // Add new templates. Near duplicates are skipped to keep the detection fast.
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
              // Both directions: one outline must not be only a part of the other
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

  // ---------------------------------------------------------------- 3. Detection

  // Share of the template that matches at this position. step > 1 = coarse and fast preliminary check.
  // This function runs many million times: "start" and t.jump are direct array positions, and the margin
  // of the normalized image catches all overflows.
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
    // Less than half inside the image: no statement possible (-1)
    return seen * step < 0.5 * t.total ? -1 : hit / seen;
  }
  function startOf(x, y, size, du = 0, dv = 0) {
    const [u, v] = centre(x, y, size);
    return 3 * ((v + dv) * W + u + du);
  }
  const score = (t, px, x, y, step = 1, du = 0, dv = 0) =>
    scoreAt(t, px, startOf(x, y, t.size, du, dv), step);
  // Compute the start positions for each grid position and rotation only once per size
  function startTable(size, views) {
    const table = new Int32Array(N * N * views.length);
    for (let x = 0; x <= N - size; x++)
      for (let y = 0; y <= N - size; y++)
        views.forEach((v, k) => {
          table[(x + N * y) * views.length + k] = startOf(...rotate(x, y, size, v.n), size);
        });
    return table;
  }

  // Find the grid without prior knowledge. The green ground ends exactly at the grid boundary, so the
  // search looks for the start and end of the ground color, independent of zoom and image section.
  // Returns geo as in normalise, or null for unclear boundaries. If the surroundings have the same color
  // as the ground, only smooth ground counts, because the meadow outside the grid is drawn with blades
  // of grass and is therefore rough.
  const findGrid = (image) => groundEdges(image, false) || groundEdges(image, true);
  function groundEdges({ rgba, width, height }, smoothOnly) {
    const at = (x, y) => 4 * (y * width + x),
      counts = new Map();
    // Most frequent color in the middle of the image = ground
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
    // Diagonal axes: p grows only with x in the grid, q only with y. The grid is a plain square on
    // them. 0.75 is the fixed ratio of tile height to tile width.
    const shift = Math.ceil(0.75 * width),
      p = new Float64Array(shift + height),
      q = new Float64Array(shift + height);
    const isGround = (x, y) => colourDistance(rgba, at(x, y), ground, 0) < 16,
      isSmooth = (x, y) => {
        // Alternate between opposite sides, so that no side is preferred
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
    const block = smoothOnly ? 16 : 2; // edge length of the image blocks that are decided together
    for (let top = 0; top < height; top += block)
      for (let left = 0; left < width; left += block) {
        const hits = [];
        for (let y = top; y < Math.min(height, top + block); y += 2)
          for (let x = left; x < Math.min(width, left + block); x += 2)
            if (isGround(x, y) && (!smoothOnly || isSmooth(x, y))) hits.push([x, y]);
        if (hits.length >= (block * block) / 8) hits.forEach(([x, y]) => count(x, y));
      }
    // Move outwards from the middle until there is hardly any ground for one tile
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
      // Grid center, converted back to normal image coordinates
      cp = (p0 + p1) / 2,
      cq = (q0 + q1) / 2;
    const x = (cp - cq) / 1.5,
      y = (cp + cq) / 2 - N * dy;
    // The whole base should be visible. A grid far outside the image was not the ground.
    const outside = Math.max(N * dx - x, x + N * dx - width, -y, y + 2 * N * dy - height);
    if (outside > 0.1 * height) return null;
    return { x, y, dx, dy };
  }

  // With cut-off image edges, the distance between tiles can still be measured. Project the contrast onto
  // both diagonals and find the common period. The absolute position is only an estimate, an offset of a
  // whole tile is possible.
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
    if (y < 0) edges.push("top");
    if (x + N*dx > width) edges.push("right");
    if (y + 2*N*dy > height) edges.push("bottom");
    if (x - N*dx < 0) edges.push("left");
    let missing=0;
    for (let i=0;i<N;i++) for (let j=0;j<N;j++) {
      const u=x+(i-j)*dx, v=y+(i+j+1)*dy;
      if (u<0 || u>=width || v<0 || v>=height) missing++;
    }
    return {edges, missing, small:dx<10};
  }

  // Adjust the grid. Zoom or image section often differ by a few pixels. Reliable matches are also
  // searched at slight offsets, which give the scale and the shift.
  function refine(image, geo, library, gallery = false) {
    const objects = library.objects.filter((t) => !t.trap && t.size > 1 && t.weight.length > 600);
    let px = normalise(image, geo, gallery);
    let wide = false; // Search nearby first. If the grid already fits, this takes only seconds.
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
        // Too few matches nearby: search once within a wide radius
        if (wide || round > 3) return { geo, px, hits: hits.length, ok: false };
        wide = true;
        continue;
      }
      wide = false;
      // Offset = scale error * distance + shift. Two matches determine it. The pair supported by most
      // other matches is used (RANSAC), so single wrong matches do not interfere.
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

  // limits: maximum number per type. fixed: objects already placed, they stay unchanged.
  // Returns [{key, level, x, y, score, sure}]. sure = false marks suggestions for review.
  // The camera rotates the facing direction by two eighths of a turn per image.
  // Flags show their symbol from the front in all views.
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
    const SURE = 0.7, // below this only a yellow suggestion
      LIKELY = 0.6, // from here on a building gets its place before the walls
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
    // Score over all rotations. A tall building may cover the object in one of them, so the mean of the
    // better half counts: the best two of four images.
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

    // Compare all templates with all free positions
    const candidates = [];
    library.objects.forEach((t, k) => {
      progress((0.7 * k) / library.objects.length);
      // Weaker matches are reliable enough for the later suggestion round only for
      // Giga Bombs and red Air Bombs. Very weak trap masks also match the edge of the map.
      // Without a better alternative of the same type, the template remains usable.
      if (t.trap && t.total < 60 * 255 && library.objects.some(
        (other) => other.key === t.key && other.level === t.level && other.total >= 60 * 255
      )) return;
      const minimum = !t.trap ? MAYBE :
        (t.key === "Air Bomb" || t.key === "Giga Bomb") ? 0.69 : TRAP;
      for (let x = 0; x <= N - t.size; x++)
        for (let y = 0; y <= N - t.size; y++) {
          // Very coarse, then coarse, then exact: almost all positions are ruled out immediately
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
    // The best match gets its place first, overlapping ones are dropped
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
    // For flags, the symbol is more reliable than the foundation.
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
    // Traps come before walls, which would otherwise take their tile. They are small and easily
    // confused, so the stricter limit TRAP applies. Missing traps are added and wrong template
    // matches filtered out. A low share of votes justifies at most a suggestion.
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


    // Walls: does the tile match "wall" or "no wall" better?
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
        // Two independent views must match a wall.
        if (errors[1] < 15) margin[i] = Math.max(margin[i], 0.25 - errors[1] / 120);
      }
    }
    // Walls rarely stand alone, so neighboring walls give a small bonus
    const walls = [];
    for (let x = 0; x < N; x++)
      for (let y = 0; y < N; y++) {
        if (used[x + N * y]) continue;
        const neighbours = [[1, 0], [-1, 0], [0, 1], [0, -1]].filter(
          ([a, b]) =>
            x + a >= 0 && y + b >= 0 && x + a < N && y + b < N && margin[x + a + N * (y + b)] > -0.02,
        ).length;
        const s = margin[x + N * y] + 0.06 * (Math.min(neighbours, 2) - 1);
        // Below this it is almost always meadow (measured on three bases)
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
    // Remaining matches are uncertain and only suggested
    place((t) => !t.trap);
    if (!trained || single) place((t) => t.trap);
    return found;
  }

  // ---------------------------------------------------------------- Storage

  // Number lists as base64 text keep the file small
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
      throw Error("No valid templates.");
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
