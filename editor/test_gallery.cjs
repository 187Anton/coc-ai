"use strict";
const assert = require("node:assert/strict");
const vision = require("./recognize.js")();
const width = 1311, height = 603;
const image = {width,height,rgba:new Uint8ClampedArray(width*height*4)};
assert.equal(vision.periodicGrid(image), null);
const dx=11, dy=dx*.75;
for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
  const pos=4*(x+y*width);
  const a=Math.cos((.75*x+y)*Math.PI/dy), b=Math.cos((.75*x-y)*Math.PI/dy);
  image.rgba[pos] = (a>.90 || b>.90) ? 250 : 48;
}
const estimated = vision.periodicGrid(image);
assert(estimated && Math.abs(estimated.dx-dx) < .15);
const cropped=vision.coverage(image,estimated);
assert(cropped.missing > 0);
assert.deepEqual(cropped.edges,["oben","unten"]);
const ok=vision.coverage({width:1400,height:1050},{x:708,y:82,dx:13.88,dy:10.41});
assert.deepEqual(ok,{edges:[],missing:0,small:false});
assert(vision.coverage(image,{x:500,y:100,dx:6,dy:4.5}).small);
assert.equal(vision.wallLayer(image,{width:2,height:2},estimated),null);
assert.equal(vision.wallLayer(image,image,estimated),null);
console.log("Raster, Beschnitt, Auflösung und fehlendes Mauerbild geprüft.");
