// Drives the built page (web/dist) the way a person would: open the example, build, dimension,
// export, save, reload, open. Usage: node web/test/ui.mjs [chromium|webkit] [screenshot folder]
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { serve } from "./serve.mjs";
const pw = createRequire(import.meta.url)("playwright");

const [engine = "chromium", shots = ""] = process.argv.slice(2);
const { url, dist, server } = await serve();

let failed = 0;
const check = (ok, what) => { console.log(ok ? "ok  " : "FAIL", what); if (!ok) failed++; };
const browser = await pw[engine].launch();

async function run(device, tag) {
  const ctx = await browser.newContext({ ...pw.devices[device], acceptDownloads: true });
  const page = await ctx.newPage(), problems = [];
  page.on("pageerror", (e) => problems.push(String(e)));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  const shot = (n) => shots && page.screenshot({ path: path.join(shots, `${tag}-${n}.png`) });
  const status = () => page.textContent("#status");
  const idle = () => page.waitForFunction(() => document.querySelector("#build").textContent === "Build", null, { timeout: 180000 });
  const t0 = Date.now();
  await page.goto(url);
  await page.waitForSelector("body[data-ready]", { timeout: 180000 });
  console.log(`-- ${device}: engine ready in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  await shot("empty");
  await page.click("text=Try the ring example");
  await page.waitForFunction(() => document.querySelectorAll("#left .view").length === 4);
  await page.waitForFunction(() => /closed shape/.test(document.querySelector("#status").textContent), null, { timeout: 60000 });
  await shot("drawing");

  // Add a dimension by dragging, then take it back
  const box = await page.locator("#sketch").boundingBox();
  await page.click("#tools >> text=Dimension");
  await page.mouse.move(box.x + box.width * 0.3, box.y + box.height * 0.55);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.552, { steps: 6 });
  await page.waitForTimeout(150);
  await shot("dimensioning");
  await page.mouse.up();
  await page.waitForSelector("#dlg[open]");
  await page.click("#dlg summary");
  await page.fill("#dlg details input", "7");
  await page.waitForFunction(() => document.querySelector("#dlg input.size").value === "17.32");
  await page.click("#dlg button[value=ok]");
  const dims = () => page.evaluate(() => document.querySelectorAll("#right .dim").length);
  await page.waitForFunction(() => document.querySelectorAll("#right .dim").length === 4);
  check(true, "dimension added from a ring size");
  await page.click("#undo");
  await page.waitForFunction(() => document.querySelectorAll("#right .dim").length === 3);
  check((await dims()) === 3, "undo takes it back");

  // One tap on the outer circle measures it; the base drawing shows over the side view
  await page.click("#tools >> text=Dimension");
  const top = await page.evaluate(() => { const d = window.__drawing, f = d.read.features.find((x) => x.kind !== "line"); const [x, y] = f.outline ? f.outline[0] : [f.centre[0] + f.radius, f.centre[1]]; return { x: x * d.t.s + d.t.x, y: y * d.t.s + d.t.y }; });
  await page.mouse.click(box.x + top.x, box.y + top.y);
  await page.waitForSelector("#dlg[open]");
  await page.fill("#dlg input.size", "2,1 cm");
  await page.click("#dlg button[value=ok]");
  await page.waitForFunction(() => document.querySelectorAll("#right .dim").length === 4 && /21/.test(document.querySelectorAll("#right .dim")[3].textContent));
  check(true, "a tap on a drawn curve measures it, and 2,1 cm is read as 21 mm");
  await page.click("#undo");
  const small = (await page.viewportSize()).width < 900;
  if (small) await page.click("footer >> text=Settings");
  await page.click("#right >> text=Make this the base drawing");
  await page.waitForFunction(() => /base/.test(document.querySelector("#left .view small").textContent));
  if (small) await page.click("footer >> text=Drawings");
  await page.click("#left >> text=Side");
  await page.waitForFunction(() => window.__drawing.aid?.ghosts.length === 1 && window.__drawing.aid.frame, null, { timeout: 60000 });
  await page.waitForTimeout(300);
  await shot("lineup");
  check(await page.evaluate(() => window.__drawing.aid.matches.every((m) => m.ok)), "the side view lines up with the base drawing");
  const t1 = Date.now();
  await page.click("#build");
  await page.waitForSelector("#modelinfo .size", { timeout: 180000 });
  await idle();
  const size = await page.textContent("#modelinfo .size");
  console.log(`   built in ${((Date.now() - t1) / 1000).toFixed(1)} s: ${size}`);
  const [x, y, z] = size.match(/[\d.]+/g).map(Number);
  check(Math.abs(x - 21) < 0.2 && Math.abs(y - 4) < 0.1 && Math.abs(z - 21) < 0.2, "the ring has the sizes on its drawings");
  await page.waitForTimeout(300);
  await shot("model");

  const phone = (await page.viewportSize()).width < 900;
  if (phone) await page.click("footer >> text=Settings");
  const grab = async (click) => {
    await click();
    await page.waitForSelector("#dlg[open] >> text=Download", { timeout: 120000 });
    const [d] = await Promise.all([page.waitForEvent("download"), page.click("#dlg >> text=Download")]);
    const p = await d.path();
    return { name: d.suggestedFilename(), path: p, data: fs.readFileSync(p) };
  };
  for (const [f, head] of [["3MF", "PK"], ["STL", "SketchCAD"], ["STEP", "ISO-10303-21"]]) {
    const g = await grab(() => page.click(`#right >> text="${f}"`));
    await idle();
    check(g.data.length > 5000 && g.data.subarray(0, 40).toString("latin1").startsWith(head), `${f} export: ${g.name}, ${g.data.length} bytes`);
  }
  await page.click("#right >> text=Check wall thickness");
  await idle();
  check(/Wall thickness/.test(await status()), "wall check: " + (await status()).slice(0, 80));

  // Compared with the drawings, on paper, and as 3D views to share
  await page.click("#right >> text=Compare with the drawings");
  await page.waitForSelector("#dlg .match", { timeout: 120000 });
  await shot("compare");
  check((await page.locator("#dlg .match.ok").count()) >= 2 && !(await page.locator("#dlg .match.off").count()), "the model matches its drawings: " + (await page.textContent("#dlg .match")));
  await page.click("#dlg >> text=Close");
  const sheet = await grab(async () => { await page.click("#right >> text=Drawing sheet"); await page.click("#dlg button[value=ok]"); });
  await idle();
  check(sheet.data.subarray(0, 5).toString() === "%PDF-", `drawing sheet: ${sheet.name}, ${sheet.data.length} bytes`);
  if (shots) fs.copyFileSync(sheet.path, path.join(shots, `${tag}-sheet.pdf`));
  for (const [t, head] of [["any browser", "<!DOCTYPE"], ["in your room", "PK"], ["Android", "glTF"]]) {
    const g = await grab(async () => { await page.click("#right >> text=Share the 3D view"); await page.click(`#dlg >> text=${t}`); });
    await idle();
    check(g.data.subarray(0, 20).toString("latin1").startsWith(head), `3D view: ${g.name}, ${g.data.length} bytes`);
  }

  // A stone on top, and lettering on the front
  if (phone) await page.click("footer >> text=Drawings");
  await page.click("#left >> text=+ Stone");
  await page.waitForSelector('#right [data-group="Stone and setting"]');
  await page.locator('#right [data-group="Stone and setting"] label', { hasText: "Setting" }).locator("select").selectOption("bezel");
  await page.waitForFunction(() => /bezel stone/.test(document.querySelector("#left").textContent));
  await page.locator('#right [data-group="Stone and setting"] label', { hasText: "Size across" }).locator("input").fill("3");
  await page.keyboard.press("Tab");
  if (phone) await page.click("footer >> text=Drawings");
  await page.click("#left >> text=Side");
  if (phone) await page.click("footer >> text=Settings");
  await page.evaluate(() => { document.querySelector('#right [data-group="Depth map"]').open = true; });
  await page.click("#right >> text=Add lettering");
  await page.fill('#dlg input[type=text]', "KELL");
  await page.locator("#dlg label", { hasText: "Height of" }).locator("input").fill("1.5");
  await page.locator("#dlg label", { hasText: "Style" }).locator("select").selectOption("engraved");
  await shot("lettering");
  await page.click("#dlg button[value=ok]");
  await page.waitForFunction(() => /Lettering placed/.test(document.querySelector("#status").textContent), null, { timeout: 60000 });
  await page.waitForTimeout(500);
  await shot("lettered");
  await page.click("#build");
  await page.waitForFunction(() => /ct/.test(document.querySelector("#modelinfo").textContent), null, { timeout: 180000 });
  await idle();
  await shot("stone");
  check(/3 ?mm/.test(await page.textContent("#modelinfo")), "stone and lettering built: " + (await page.locator("#modelinfo .size").allTextContents()).join("; "));
  const notes = (await page.locator("#modelinfo .issue").allTextContents()).join("; ");
  check(!/skipped/.test(notes), "nothing was left out of it: " + notes);
  if (phone && !(await page.isVisible("#right"))) await page.click("footer >> text=Settings");
  const facets = await grab(async () => { await page.click('#right >> text="STEP"'); await page.click("#dlg >> text=With the depth maps"); });
  await idle();
  check(facets.data.length > 1e5 && facets.data.subarray(0, 12).toString() === "ISO-10303-21", `STEP with the lettering: ${facets.data.length} bytes`);

  // Touch-ups and straightening, then undone again
  if (phone) await page.click("footer >> text=Drawings");
  await page.click("#left >> text=Front");
  await page.waitForFunction(() => window.__drawing.read?.shapes.length && !document.body.dataset.sheet, null, { timeout: 60000 });
  await page.click("#tools >> text=Erase");
  await page.mouse.move(box.x + box.width * 0.45, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.52, { steps: 5 });
  await page.mouse.up();
  await page.waitForSelector("#bar >> text=Clear touch-ups (1)");
  await shot("erase");
  await page.click("#bar >> text=Clear touch-ups");
  await page.waitForFunction(() => window.__drawing.view.touch.length === 0);
  await page.click("#tools >> text=Straighten");
  await page.waitForFunction(() => window.__drawing.corners?.length === 4, null, { timeout: 60000 });
  await shot("straighten");
  const was = await page.evaluate(() => window.__drawing.view.image_path);
  await page.click('#bar >> text="Straighten"');
  await page.waitForFunction((w) => window.__drawing.view.image_path !== w, was, { timeout: 60000 });
  await page.click("#undo");
  await page.waitForFunction((w) => window.__drawing.view.image_path === w, was);
  check(true, "erasing and straightening a drawing work and can be undone");

  if (phone && (await page.isVisible("#right"))) await page.click("footer >> text=Settings");
  await page.click("#menu");
  const saved = await grab(() => page.click("#dlg >> text=Save project"));
  check(saved.name === "ring.sketchcad" && saved.data.length > 1e5, `project saved as one file, ${saved.data.length} bytes`);
  await page.waitForTimeout(1800);
  await page.reload();
  await page.waitForSelector("body[data-ready]", { timeout: 180000 });
  check((await page.locator("#left .view").count()) === 4, "the project comes back after a reload");

  // One sheet with all the drawings on it, to a castable solid in one go
  await page.click("#menu");
  await page.click("#dlg >> text=New project");
  await page.click("#dlg >> text=Go ahead");
  const [sheets] = await Promise.all([page.waitForEvent("filechooser"), page.click("#empty >> text=Drawings to model")]);
  await sheets.setFiles(path.join(path.dirname(fileURLToPath(import.meta.url)), "sheet.png"));
  const t2 = Date.now();
  await page.waitForFunction(() => /cast/.test(document.querySelector("#modelinfo summary")?.textContent), null, { timeout: 180000 });
  await idle();
  console.log(`   drawings to model in ${((Date.now() - t2) / 1000).toFixed(1)} s: ${await page.textContent("#modelinfo")}`);
  if (phone && !(await page.isVisible("#right"))) await page.click("footer >> text=Settings");
  check((await page.locator("#right figure").count()) === 3 && (await page.locator("#right .dot").count()) === 2, "a photographed sheet is read as three drawings of two parts");
  await page.locator('#right [data-group^="Overall size"] label', { hasText: "Height" }).locator("input").fill("24");
  await page.keyboard.press("Tab");
  await page.waitForFunction(() => /24\.0\d mm/.test(document.querySelector("#modelinfo .size")?.textContent), null, { timeout: 120000 });
  await idle();
  await page.waitForTimeout(300);
  await shot("cast");
  check(true, "typed height is met: " + (await page.textContent("#modelinfo .size")));
  await page.locator("#right figure img").first().click();
  await page.waitForSelector("#dlg[open] h3");
  check(/This is|isn't used/.test(await page.textContent("#dlg h3")), "a tapped area says what it is: " + (await page.textContent("#dlg h3")));
  await page.click("#dlg >> text=Cancel");
  const castable = await grab(() => page.click('#right >> text="STL"'));
  await idle();
  check(castable.data.length > 1e5, `castable STL, ${castable.data.length} bytes`);
  if (phone && (await page.isVisible("#right"))) await page.click("footer >> text=Settings");

  // An ordinary photo as a new project's first drawing
  await page.click("#menu");
  await page.click("#dlg >> text=New project");
  await page.click("#dlg >> text=Go ahead");
  await page.waitForSelector("#empty button");
  const png = path.join(dist, "icon-512.png");
  const [fc] = await Promise.all([page.waitForEvent("filechooser"), page.click("#empty button >> text=Add drawings")]);
  await fc.setFiles(png);
  await page.waitForSelector("#bar p", { timeout: 60000 });
  check(/Set origin/.test(await page.textContent("#bar")), "a new drawing asks for its origin");
  await page.waitForTimeout(500);
  await shot("origin");
  check(!problems.length, "no errors in the console" + (problems.length ? ": " + problems.slice(0, 3).join(" | ").slice(0, 500) : ""));
  await ctx.close();
}

try {
  await Promise.all([run("iPad Pro 11 landscape", "ipad"), run("iPhone 15", "iphone")]);
} catch (e) {
  console.log("FAIL", e.message.slice(0, 1500));
  failed++;
}
await browser.close();
server.close();
process.exit(failed ? 1 : 0);
