// node editor/test_defense_model.cjs
"use strict";
const assert = require("node:assert/strict");
const vision = require("./recognize.js")();
global.window = {};
require("./defense-model.js");
const model = window.COC_DEFENSE_MODEL;
const directions = ["east","southeast","south","southwest","west","northwest","north","northeast"];
const views = [0,1,2,3].map(n => ({n,px:new Uint8Array(1504*1196*3)}));
for (const [key, spec] of Object.entries(model)) {
  const item = {key,x:6,y:29};
  const size = key === "Firespitter" ? 3 : 2;
  for (const {px} of views) px.fill(0);
  assert.equal(vision.readDefense(views,item,model,directions),null);
  for (const name of spec.names) {
    let {x,y} = item;
    for (const {px,n} of views) {
      const shown = key === "EmptyHeroFlag" ? name : directions[(directions.indexOf(name)+2*n)%8];
      const rgb = spec.colors[spec.names.indexOf(shown)];
      const u = 752 + 16*(x-y), v = 100+12*(x+y+size);
      spec.points.forEach(([dx,dy],j) => {
        const offset = 3*((v+dy)*1504+u+dx);
        for (let c=0;c<3;c++) px[offset+c] = Math.min(255,8*rgb[j*3+c]);
      });
      [x,y] = [44-y-size,x];
    }
    for (const shots of [views, ...views.map(v => [v])])
      assert.equal(vision.readDefense(shots,item,model,directions)?.value,name);
  }
}
console.log("Flaggen, Richtungen und leere Ausschnitte geprüft.");
