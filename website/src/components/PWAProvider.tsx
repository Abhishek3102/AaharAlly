"use client";

import { useEffect } from "react";
import { useBeforeInstallPrompt } from "@/lib/pwa-hooks";

export default function PWAProvider() {
  const { setInstallTrigger, pending } = useBeforeInstallPrompt();

  useEffect(() => {
    if ("serviceWorker" in navigator) {
      window.addEventListener("load", () => {
        navigator.serviceWorker
          .register("/service-worker.js")
          .then((registration) => {
            console.log("Service Worker registered with scope:", registration.scope);
          })
          .catch((error) => {
            console.error("Service Worker registration failed:", error);
          });
      });
    }
  }, []);

  if (!setInstallTrigger || pending) {
    return null;
  }

  return (
    <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-50">
      <button
        onClick={setInstallTrigger}
        className="bg-black text-white px-6 py-3 rounded-full text-sm font-medium shadow-lg hover:bg-gray-800 transition-colors"
        aria-label="Install AaharAlly as PWA"
      >
        {pending ? "Installing..." : "Install App"}
      </button>
    </div>
  );
}
