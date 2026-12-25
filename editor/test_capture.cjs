"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
const parseCapture = require("./link-import.js");
const data = { format:"coc-ai-capture", version:1, layoutId:"TH19:HV:" + "A".repeat(32), frames:[] };
const png = "data:image/png;base64,iVBORw0KGgo=";
const frame = n => ({n,src:png});
assert.equal(parseCapture(data).frames.length,0);
assert.deepEqual(parseCapture({...data,frames:[frame(2),frame(0)]}).frames.map(x=>x.n),[0,2]);
for (const frames of [[frame(1)],[frame(0),frame(0)],[frame(0),frame(5)],[{n:0,src:"https://example.com"}]])
  assert.throws(() => parseCapture({...data,frames}));
assert.throws(() => parseCapture({...data,version:2}));
for (const path of process.argv.slice(2)) {
  const capture = parseCapture(JSON.parse(fs.readFileSync(path,"utf8")));
  console.log("Swift-Export gelesen", capture.frames.length, "Ansichten");
}
// Exercise the actual angle handler with a minimal canvas stand-in.
const page=fs.readFileSync(require("node:path").join(__dirname,"index.html"),"utf8");
const handler=page.slice(page.indexOf("    function showView("),page.indexOf("    function frameCheck("));
const angle = {value:"1"};
const ctx = {guessing:true,proposals:Array(5).fill({key:"Wall"}),active:0,
  views:[{n:0},{n:1}],$:()=>angle,clearMatches(){throw Error("Vorschläge gelöscht");},
  framePoints(){},warp(){},status(){},draw(){}};
require("node:vm").runInNewContext(handler,ctx);
angle.onchange();
assert.equal(ctx.active,1);
assert.equal(ctx.proposals.length,5);
