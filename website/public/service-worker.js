/**
 * Service Worker for AaharAlly PWA
 * Handles offline caching and push notifications
 */

const CACHE_NAME = 'aaharally-pwa-v1';
const OFFLINE_URL = '/offline';

self.addEventListener('install', (event) => {
  self.skipWaiting();
  
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => {
        return cache.addAll([
          '/',
          '/_app',
          '/_error',
          '/favicon.ico',
          '/logo.png',
          '/Logo.svg',
          '/Transparen tLogo.svg',
          '/next.svg',
          '/window.svg',
          '/globe.svg',
          '/file.svg',
        ]);
      })
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((cacheNames) => {
      return Promise.all(
        cacheNames.map((cache) => {
          if (cache !== CACHE_NAME) {
            return caches.delete(cache);
          }
        })
      );
    })
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  // Skip non-GET requests
  if (event.request.method !== 'GET') {
    return;
  }
  
  // Skip third-party requests for security
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin && url.origin !== self.credentials) {
    // For external requests, use network first
    event.respondWith(fetch(event.request));
    return;
  }
  
  event.respondWith(
    caches.match(event.request).then((cachedResponse) => {
      // Return cached response if available, otherwise fetch from network
      return cachedResponse || fetch(event.request).then((networkResponse) => {
        // Cache successful responses (except for dynamic API routes)
        const responseUrl = new URL(event.request.url).pathname;
        if (responseUrl.startsWith('/api/') || responseUrl.startsWith('/trpc/')) {
          return networkResponse;
        }
        
        // Clone the response for caching
        const responseToCache = networkResponse.clone();
        caches.open(CACHE_NAME).then((cache) => {
          cache.put(event.request, responseToCache);
        });
        
        return networkResponse;
      });
    })
  );
});

// Handle fetch events for offline fallback
self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') {
    return;
  }
  
  const url = new URL(event.request.url);
  
  // For navigation requests, return offline fallback if offline
  if (event.request.mode === 'navigate') {
    event.respondWith(
      fetch(event.request).catch(() => {
        return caches.match(OFFLINE_URL);
      })
    );
  }
});