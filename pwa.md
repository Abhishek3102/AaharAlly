PWA Implementation for AaharAlly
I've implemented the Progressive Web App features for the AaharAlly food delivery application. Here's what was added:
Files Created/Modified
1. public/manifest.json - App manifest with metadata
- Name: "AaharAlly"
- Short name: "AaharAlly"
- Description: "Food Delivery App"
- Start URL: "/"
- Display: "standalone"
- Theme color: #000000
- Background color: #ffffff
- 8 icon sizes from 72x72 to 512x512
2. public/service-worker.js - Service Worker for offline caching
- Caches app shell and assets on install
- Activates and cleans up old caches
- Handles fetch events with network-first strategy
- Provides offline fallback for navigation requests
3. public/icons/ - Icon assets
- 8 PNG icons in multiple sizes:
- 72x72, 96x96, 128x128, 144x144, 152x152, 192x192, 384x384, 512x512
4. src/lib/pwa-hooks.ts - PWA hooks
- useBeforeInstallPrompt() hook manages the beforeinstallprompt event
- Returns setInstallTrigger function and pending state
- Handles install confirmation and outcome tracking
5. src/app/layout.tsx - Updated root layout
- Registers service worker on mount
- Adds manifest link: <link rel="manifest" href="/manifest.json" />
- Shows install button when PWA is installable:
- Positioned fixed at bottom center
- Black text on white background
- "Install App" or "Installing..." text
- Aria-label for accessibility
How It Works
1. When a user opens the website, they'll see an "Install App" button
2. Clicking it triggers the native PWA install prompt (Chrome/Edge/ Firefox)
3. After installation, the app can be launched from the home screen
4. Service worker caches assets for offline functionality
5. The manifest ensures proper appearance when launched as a PWA
The implementation maintains the same look and feel as the website, with all existing components (Navbar, FooterBar, ProfileCompletionModal, etc.) continuing to work within the PWA context.