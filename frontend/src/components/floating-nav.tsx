"use client";

import { RotateCcw } from "lucide-react";
import type { HealthResponse } from "@/lib/types";
import { Button } from "@/components/ui/button";

interface FloatingNavProps {
  health: HealthResponse | null;
  healthError: string | null;
  hasActiveSearch: boolean;
  onReset: () => void;
}

export function FloatingNav({
  health,
  healthError,
  hasActiveSearch,
  onReset,
}: FloatingNavProps) {
  const isReady = health?.index_ready ?? false;

  return (
    <header className="sticky top-4 z-40 mx-auto w-full max-w-[1380px] px-4 sm:px-6">
      <nav
        aria-label="Primary studio navigation"
        className="flex flex-wrap items-center justify-between gap-3 rounded-full border border-[var(--border-hairline)] bg-[var(--surface-elevated)]/90 px-4 py-2.5 backdrop-blur-md shadow-[0_6px_24px_-12px_rgba(22,21,19,0.12)] sm:px-6"
      >
        <div className="flex items-center gap-3">
          <div
            className="flex h-9 w-9 items-center justify-center rounded-full bg-[var(--ink)] text-[var(--surface-paper)]"
            aria-hidden="true"
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="9.5" cy="12" r="5.5" />
              <circle cx="14.5" cy="12" r="5.5" />
            </svg>
          </div>
          <div>
            <span className="text-[15px] font-semibold tracking-tight text-[var(--ink)]">
              Atelier Match
            </span>
            <span className="ml-2.5 hidden text-xs text-[var(--ink-muted)] sm:inline font-mono">
              OpenCLIP ViT-B-32 · FAISS IndexFlatIP
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="flex items-center gap-2 rounded-full border border-[var(--border-hairline)] bg-[var(--surface-panel)] px-3 py-1.5 text-xs text-[var(--ink)] font-mono tabular-nums">
            <span
              className={`h-2 w-2 rounded-full ${
                healthError
                  ? "bg-[var(--danger-ink)]"
                  : isReady
                    ? "bg-[var(--emerald-ink)]"
                    : "bg-amber-600"
              }`}
              aria-hidden="true"
            />
            {healthError ? (
              <span>API Offline</span>
            ) : health ? (
              <span>
                {isReady
                  ? `${health.total_items} indexed · ${health.device}`
                  : "Index unbuilt"}
              </span>
            ) : (
              <span>Connecting...</span>
            )}
          </div>

          {hasActiveSearch && (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={onReset}
              className="h-9 gap-1.5 px-3.5"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Reset</span>
            </Button>
          )}
        </div>
      </nav>
    </header>
  );
}
