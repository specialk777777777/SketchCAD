// Opens the built page in Safari on a simulated iPad and iPhone (macOS with Xcode) and waits for
// its self-test. Usage: node web/test/ios.mjs [screenshot folder]
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import path from "node:path";
import { serve } from "./serve.mjs";

const shots = process.argv[2];
// Not the blocking kind: this process also serves the page that Safari is asking for.
const run = promisify(execFile);
const sim = async (...a) => (await run("xcrun", ["simctl", ...a], { maxBuffer: 1e8 })).stdout;
let report;
const { url } = await serve((t) => report(t));
const devices = Object.entries(JSON.parse(await sim("list", "devices", "available", "-j")).devices)
  .filter(([os]) => os.includes("iOS")).sort(([a], [b]) => b.localeCompare(a, undefined, { numeric: true })).flatMap(([os, d]) => d.map((x) => ({ ...x, os })));
let failed = false;
for (const kind of ["iPad", "iPhone"]) {
  const d = devices.find((x) => x.name.startsWith(kind));
  if (!d) { console.log(`no simulated ${kind} here`); failed = true; continue; }
  await sim("boot", d.udid);
  await sim("bootstatus", d.udid);
  const result = new Promise((r) => { report = r; setTimeout(() => r("FAIL\nno answer in 6 minutes"), 360000); });
  // A freshly started simulator can be too busy to open Safari the first time.
  for (let k = 1; ; k++) {
    try { await sim("openurl", d.udid, url + "?selftest"); break; }
    catch (e) { console.log(`opening Safari, try ${k}: ${e.message.split("\n")[1]}`); if (k === 4) throw e; await new Promise((r) => setTimeout(r, 10000)); }
  }
  const text = await result;
  console.log(`-- ${d.name}, ${d.os.split(".").pop()}\n${text}\n`);
  failed ||= !text.startsWith("PASS");
  if (shots) await sim("io", d.udid, "screenshot", path.join(shots, `safari-${kind}.png`));
  await sim("shutdown", d.udid);
}
process.exit(failed ? 1 : 0);
