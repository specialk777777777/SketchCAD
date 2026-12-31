// Opened as  /?selftest : builds the example ring in this browser and reports how it went, on the
// page and to the test server (web/test/ios.mjs, which runs this in Safari on a simulated iPad).
import { send, ready } from "./engine.js";

const t0 = performance.now(), log = [];
const took = (what) => log.push(`${what}: ${((performance.now() - t0) / 1000).toFixed(1)} s`);
let ok = false;
try {
  await ready;
  took("engine ready");
  while (!document.body.dataset.ready) await new Promise((r) => setTimeout(r, 100));
  const file = await fetch("./example.sketchcad");
  const st = await send("open", { name: "ring" }, new Uint8Array(await file.arrayBuffer()));
  for (const v of st.views) { await send("outline", [v.id]); await send("assist", [v.id]); }
  took("drawings read");
  const m = await send("build", {});
  if (!m.ok) throw new Error(m.issues.map((i) => i.message).join(" "));
  took(`built ${m.size.map((x) => x.toFixed(2)).join(" x ")} mm`);
  for (const format of ["3mf", "stl", "step"]) {
    const e = await send("export", { format, name: "ring" });
    if (e.bytes.length < 5000) throw new Error(`${format} came out empty`);
  }
  took("exported");
  await send("printCheck");
  took("walls checked");
  const stone = await send("add_stone");
  await send("patch", ["stone", stone.id, { setting: "bezel", length: 3 }]);
  const set = await send("build", {});
  if (!set.ok || !set.stones || !set.gems) throw new Error("the stone didn't build");
  for (const format of ["pdf", "html", "usdz", "3mf"]) await send("export", { format, name: "ring" });
  took("stone set, drawing sheet and shared views written");
  ok = Math.abs(m.size[0] - 21) < 0.2 && Math.abs(m.size[1] - 4) < 0.1;
} catch (e) {
  log.push("error: " + (e.message || e));
}
const text = `${ok ? "PASS" : "FAIL"}\n${log.join("\n")}\n${navigator.userAgent}`;
document.getElementById("empty").replaceChildren(Object.assign(document.createElement("pre"), { textContent: text, style: "text-align:left;white-space:pre-wrap" }));
if (location.hostname === "localhost") await fetch("/selftest-result", { method: "POST", body: text }).catch(() => {});
