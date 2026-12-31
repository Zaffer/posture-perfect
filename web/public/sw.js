const CACHE_NAME = "posture-perfect-v10";
const MODEL_CACHE = "posture-perfect-models-v1";

const SHELL_ASSETS = ["./", "./index.html", "./manifest.webmanifest", "./mark.svg", "./icons/apple-touch-icon.png", "./icons/icon-192.png", "./icons/icon-512.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k !== CACHE_NAME && k !== MODEL_CACHE)
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);

  // Let OPFS modelStore manage large .onnx binary streaming & persistent caching directly
  if (url.pathname.endsWith(".onnx")) return;

  // Cache-first for MediaPipe & ONNX Runtime Web WASM / model binaries so subsequent launches are instant
  if (
    url.hostname.includes("storage.googleapis.com") ||
    url.hostname.includes("cdn.jsdelivr.net")
  ) {
    event.respondWith(
      caches.open(MODEL_CACHE).then(async (cache) => {
        const hit = await cache.match(req);
        if (hit) return hit;
        const resp = await fetch(req);
        if (resp.ok) cache.put(req, resp.clone());
        return resp;
      })
    );
    return;
  }

  // Stale-while-revalidate for same-origin static app shell
  if (url.origin === self.location.origin) {
    event.respondWith(
      caches.open(CACHE_NAME).then(async (cache) => {
        const cached = await cache.match(req);
        const networkPromise = fetch(req)
          .then((resp) => {
            if (resp.ok) cache.put(req, resp.clone());
            return resp;
          })
          .catch(() => cached);
        return cached || networkPromise;
      })
    );
  }
});
