// Export the editable SVG sources using @resvg/resvg-js.
const { readFileSync, writeFileSync } = require("node:fs");
const { join } = require("node:path");
const { Resvg } = require("@resvg/resvg-js");

const directory = join(__dirname, "..");
for (const [name, width] of [["logo", 512], ["social-preview", 1280]]) {
  const source = readFileSync(join(directory, name + ".svg"));
  const raster = new Resvg(source, { fitTo: { mode: "width", value: width } });
  writeFileSync(join(directory, name + ".png"), raster.render().asPng());
}
