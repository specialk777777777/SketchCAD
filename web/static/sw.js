// Keeps the app on the device, so it opens offline. The engine files are large and only change
// with a release: they are kept per version. The page itself is refreshed whenever there's a connection.
const ENGINE = "sketchcad-engine-__ENGINE__", PAGE = "sketchcad-page";
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== ENGINE && k !== PAGE) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin) return;
  const engine = u.pathname.includes("/engine/") && !u.pathname.endsWith("manifest.json");
  e.respondWith((async () => {
    const cache = await caches.open(engine ? ENGINE : PAGE);
    const hit = await cache.match(e.request);
    if (engine && hit) return hit;
    try {
      const r = await fetch(e.request, engine ? {} : { cache: "no-cache" });
      if (r.ok) e.waitUntil(cache.put(e.request, r.clone()).catch(() => {}));
      return r;
    } catch (err) {
      if (hit) return hit;
      throw err;
    }
  })());
});
