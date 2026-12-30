// Opens the built page in Safari on a simulated iPad and iPhone (macOS with Xcode) and waits for
// its self-test. Usage: node web/test/ios.mjs [screenshot folder]
import { execFileSync } from "node:child_process";
import path from "node:path";
import { serve } from "./serve.mjs";

const shots = process.argv[2];
const sim = (...a) => execFileSync("xcrun", ["simctl", ...a], { encoding: "utf8" });
let report;
const { url } = await serve((t) => report(t));
const devices = Object.entries(JSON.parse(sim("list", "devices", "available", "-j")).devices)
  .filter(([os]) => os.includes("iOS")).sort(([a], [b]) => b.localeCompare(a, undefined, { numeric: true })).flatMap(([os, d]) => d.map((x) => ({ ...x, os })));
let failed = false;
for (const kind of ["iPad", "iPhone"]) {
  const d = devices.find((x) => x.name.startsWith(kind));
  if (!d) { console.log(`no simulated ${kind} here`); failed = true; continue; }
  sim("boot", d.udid);
  sim("bootstatus", d.udid);
  const result = new Promise((r) => { report = r; setTimeout(() => r("FAIL\nno answer in 6 minutes"), 360000); });
  sim("openurl", d.udid, url + "?selftest");
  const text = await result;
  console.log(`-- ${d.name}, ${d.os.split(".").pop()}\n${text}\n`);
  failed ||= !text.startsWith("PASS");
  if (shots) sim("io", d.udid, "screenshot", path.join(shots, `safari-${kind}.png`));
  sim("shutdown", d.udid);
}
process.exit(failed ? 1 : 0);
