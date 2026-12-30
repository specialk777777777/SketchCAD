// A small web server for web/dist, for the tests.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const TYPES = { html: "text/html", js: "text/javascript", mjs: "text/javascript", css: "text/css", wasm: "application/wasm", json: "application/json", png: "image/png" };

export async function serve(onResult = () => {}) {
  const dist = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "dist");
  const server = http.createServer((q, r) => {
    if (q.method === "POST") {
      let body = "";
      q.on("data", (d) => (body += d)).on("end", () => { r.writeHead(204).end(); onResult(body); });
      return;
    }
    const f = path.join(dist, decodeURIComponent(q.url.split("?")[0]).replace(/^\/$/, "/index.html"));
    if (!f.startsWith(dist) || !fs.existsSync(f)) return r.writeHead(404).end();
    r.writeHead(200, { "Content-Type": TYPES[f.split(".").pop()] || "application/octet-stream", "Content-Length": fs.statSync(f).size });
    fs.createReadStream(f).pipe(r);
  }).listen(0);
  await new Promise((r) => server.once("listening", r));
  return { url: `http://localhost:${server.address().port}/`, dist, server };
}
