/**
 * @fileoverview Minimal Service Worker enabling Android WebAPK / PWA install.
 *
 * Keeps all `/api/*` requests and byte-range audio streams strictly network
 * pass-through so analysis jobs, favorites, and streaming audio always hit
 * the live local server with zero stale caching.
 */

self.addEventListener('install', () => {
  // Activate immediately so newly deployed assets take effect right away.
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  // Never intercept non-GET mutations or `/api/` streaming/JSON endpoints.
  if (event.request.method !== 'GET') {
    return;
  }
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin ||
      url.pathname.startsWith('/api/')) {
    return;
  }
  event.respondWith(fetch(event.request));
});
