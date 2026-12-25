// Aus dem Projektordner mit node editor/test_tiles.cjs ausführen.
// Optionaler Integrationstest mit den lokalen Base11-Aufnahmen und ffmpeg.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const vision = require("./recognize.js")();
global.window = {};
require("./tile-model.js");
const forest = window.COC_TILE_MODEL;
assert.equal(new Set(forest.map((g) => g.id)).size, 8);
const empty = { objects: [], cells: [], caps: [] };
const legacy = vision.save(empty);
delete legacy.forest;
assert.deepEqual(vision.open(legacy).forest, []);
const combined = vision.merge({ ...empty, forest }, { ...empty, forest: [forest[0]] });
assert.equal(combined.forest.length, 8);
assert.deepEqual(vision.open(JSON.parse(JSON.stringify(vision.save(combined)))), combined);
assert.equal(vision.trainTiles([], [], {}), null);
console.log("Startmodell, alte Vorlagen, Zusammenführen und Speichern geprüft.");
if (!process.argv.includes("--base11")) process.exit(0);
const root = path.dirname(__dirname);
const html = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
const palette = JSON.parse(html.split('id="catalogue" type="application/json">')[1].split('</script>')[0]);
const truth = require(path.join(root,"data/bases/Base11.json")).layout.boards[0].items;
const limits = {};
for (const {key} of truth) limits[key] = (limits[key] || 0) + 1;
require(path.join(root,"drafts/vorlagen.js"));
const library = vision.open(window.COC_TEMPLATES);
const views = [0,1,2,3].map((n) => {
  const file = path.join(root,"screenshots/Base11", "Base11_" + n*90 + ".PNG");
  const rgba = execFileSync("ffmpeg", ["-loglevel","error","-i",file,
    "-pix_fmt","rgba","-f","rawvideo","-"], {maxBuffer: 32*1024*1024});
  const image = {width:2360, height:1640, rgba};
  assert.equal(rgba.length, image.width * image.height * 4);
  const fit = vision.refine(image,vision.findGrid(image),library);
  assert(fit.ok);
  return {n,px:fit.px};
});
function tiles(items) {
  return new Set(items.filter((i) => i.key === "Wall" || palette[i.key].group === "trap")
    .map((i) => [i.key,i.x,i.y].join(",")));
}
const expected = tiles(truth);
for (const model of [[], forest]) {
  const found = vision.recognise(views, {...library, forest:model}, palette, limits);
  const actual = tiles(found);
  const missed = [...expected].filter((k) => !actual.has(k)).length;
  const wrong = [...actual].filter((k) => !expected.has(k)).length;
  console.log({trainingBases:model.length, missed, wrong});
  if (model.length) assert(missed + wrong <= 10, "Base11 prüfen");
}
