"use client";

import { useEffect, useState } from "react";
import { useBeforeInstallPrompt } from "@/lib/pwa-hooks";

export default function PWAProvider() {
  const { setInstallTrigger, pending } = useBeforeInstallPrompt();
  const [isStandalone, setIsStandalone] = useState(true);
  const [dismissed, setDismissed] = useState(false);
  const [showInstructions, setShowInstructions] = useState(false);
  const [isIOS, setIsIOS] = useState(false);

  useEffect(() => {
    const standalone =
      window.matchMedia("(display-mode: standalone)").matches ||
      (window.navigator as unknown as { standalone?: boolean }).standalone === true;
    setIsStandalone(standalone);

    const ios = /iPad|iPhone|iPod/.test(navigator.userAgent) && !(window as unknown as { MSStream?: unknown }).MSStream;
    setIsIOS(ios);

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

  if (isStandalone || dismissed) {
    return null;
  }

  const handleInstallClick = () => {
    if (setInstallTrigger) {
      setInstallTrigger();
    } else {
      setShowInstructions((prev) => !prev);
    }
  };

  return (
    <>
      <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-50 flex items-center gap-2">
        <button
          onClick={handleInstallClick}
          disabled={pending}
          className="bg-black text-white px-6 py-3 rounded-full text-sm font-medium shadow-lg hover:bg-gray-800 transition-colors disabled:opacity-60"
          aria-label="Install AaharAlly as PWA"
        >
          {pending ? "Installing..." : "Install App"}
        </button>
        <button
          onClick={() => setDismissed(true)}
          className="bg-black/80 text-white w-8 h-8 rounded-full text-xs flex items-center justify-center shadow-lg hover:bg-black transition-colors"
          aria-label="Dismiss install prompt"
        >
          ✕
        </button>
      </div>

      {showInstructions && (
        <div className="fixed bottom-20 left-1/2 -translate-x-1/2 z-50 w-80 max-w-[90vw] bg-white text-gray-900 p-4 rounded-xl shadow-2xl border border-gray-200 text-sm">
          <div className="flex justify-between items-start mb-2">
            <h3 className="font-semibold">Install AaharAlly</h3>
            <button
              onClick={() => setShowInstructions(false)}
              className="text-gray-400 hover:text-gray-600"
              aria-label="Close instructions"
            >
              ✕
            </button>
          </div>
          {isIOS ? (
            <p className="text-gray-600">
              Tap the <strong>Share</strong> button in Safari, then select{" "}
              <strong>Add to Home Screen</strong>.
            </p>
          ) : (
            <p className="text-gray-600">
              Open your browser menu (<strong>⋮</strong>) and tap{" "}
              <strong>Install app</strong> or <strong>Add to Home screen</strong>.
            </p>
          )}
        </div>
      )}
    </>
  );
}
