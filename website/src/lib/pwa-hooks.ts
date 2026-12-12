"use client";

import { useEffect, useState, useRef } from "react";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<{ outcome: "accepted" | "dismissed" | "installed" }>;
}

export function useBeforeInstallPrompt() {
  const [setInstallTrigger, setSetInstallTrigger] = useState<(() => void) | null>(null);
  const [pending, setPending] = useState<boolean>(false);
  const promptEventRef = useRef<BeforeInstallPromptEvent | null>(null);

  useEffect(() => {
    const beforeInstallPromptHandler = (e: Event) => {
      e.preventDefault();
      promptEventRef.current = e as BeforeInstallPromptEvent;
      setSetInstallTrigger(() => () => {
        if (promptEventRef.current) {
          setPending(true);
          return promptEventRef.current
            .prompt()
            .then((choiceResult) => {
              if (choiceResult?.outcome === 'installed' || choiceResult?.outcome === 'accepted') {
                console.log('PWA installed');
                setPending(false);
              } else {
                // The user dismissed the install prompt
                setPending(false);
              }
            })
            .catch((error) => {
              console.error('Install prompt error:', error);
              setPending(false);
            });
        }
      });
      setPending(false);
    };

    // Listen for the beforeinstallprompt event
    if (typeof window !== 'undefined') {
      window.addEventListener('beforeinstallprompt', beforeInstallPromptHandler);

      // Cleanup on unmount
      return () => {
        window.removeEventListener('beforeinstallprompt', beforeInstallPromptHandler);
      };
    }
  }, []);

  return { setInstallTrigger, pending };
}