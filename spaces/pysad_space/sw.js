/* Service Worker for PySAD Space offline support.
 *
 * Precaches core PySAD Space assets on install, serves immutable
 * versioned wheels and datasets cache-first, and serves mutable app
 * assets network-first so deployments never get stuck on stale manifests.
 * Pyodide and third-party CDN responses are cached on first use
 * (stale-while-revalidate) so a prior online visit enables offline use.
 */

const CACHE_NAME = "pysad-space-__CACHE_VERSION__";

const PRECACHE_URLs = [
  "./",
  "./benchmark_data.json",
  "./worker.js",
  "./engine.py",
  "./shared/engine.py",
  "./manifest.json",
  "./initial_snapshot.json",
  "./data/nab/realKnownCause/nyc_taxi.csv",
  "./data/nab/combined_windows.json",
  "./data/arrhythmia.mat",
];

const CACHEABLE_ORIGINS = [
  "https://cdn.jsdelivr.net",
  "https://cdn.plot.ly",
  "https://fonts.googleapis.com",
  "https://fonts.gstatic.com",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE_URLs))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key !== CACHE_NAME)
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);

  if (
    url.origin === self.location.origin &&
    (url.pathname.includes("/lab/") || url.pathname.includes("/notebooks/"))
  ) {
    return;
  }

  if (url.origin === self.location.origin && event.request.mode === "navigate") {
    event.respondWith(
      fetch(event.request)
        .then((response) => {
          if (response.ok && response.type === "basic") {
            caches.open(CACHE_NAME).then((cache) => {
              cache.put(event.request, response.clone());
            });
          }
          return response;
        })
        .catch(() => caches.match(event.request))
    );
    return;
  }

  if (url.origin === self.location.origin) {
    const isImmutable =
      url.pathname.endsWith(".whl") || url.pathname.includes("/data/");
    if (isImmutable) {
      event.respondWith(
        caches.match(event.request).then((cached) => {
          if (cached) {
            return cached;
          }
          return fetch(event.request).then((response) => {
            if (
              event.request.method === "GET" &&
              response.ok &&
              response.type === "basic"
            ) {
              return caches.open(CACHE_NAME).then((cache) => {
                cache.put(event.request, response.clone());
                return response;
              });
            }
            return response;
          });
        })
      );
      return;
    }

    event.respondWith(
      fetch(event.request)
        .then((response) => {
          if (
            event.request.method === "GET" &&
            response.ok &&
            response.type === "basic"
          ) {
            caches.open(CACHE_NAME).then((cache) => {
              cache.put(event.request, response.clone());
            });
          }
          return response;
        })
        .catch(() => caches.match(event.request))
    );
    return;
  }

  if (CACHEABLE_ORIGINS.some((origin) => url.origin === origin)) {
    event.respondWith(
      caches.match(event.request).then((cached) => {
        const networkFetch = fetch(event.request).then((response) => {
          if (event.request.method === "GET" && response.ok) {
            return caches.open(CACHE_NAME).then((cache) => {
              cache.put(event.request, response.clone());
              return response;
            });
          }
          return response;
        });
        return cached || networkFetch;
      })
    );
    return;
  }
});
