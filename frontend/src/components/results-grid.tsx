"use client";

import { ArrowUpRight, Compass, RefreshCw } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { resolveImageUrl } from "@/lib/api";
import type {
  ProductItem,
  SearchQueryMeta,
  SearchResultItem,
} from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

interface ResultsGridProps {
  catalogItems: ProductItem[];
  catalogTotal: number;
  searchResults: SearchResultItem[] | null;
  searchMeta: SearchQueryMeta | null;
  isLoading: boolean;
  error: string | null;
  onRetry: () => void;
  onSelectReference: (item: ProductItem) => void;
  onResetFilters: () => void;
}

function ResultsSkeleton() {
  return (
    <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-3">
      {Array.from({ length: 6 }).map((_, idx) => (
        <div
          key={idx}
          className="rounded-[1.75rem] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-1.5"
        >
          <div className="rounded-[calc(1.75rem-0.375rem)] bg-[var(--surface-elevated)] p-3.5 space-y-3">
            <Skeleton className="aspect-[3/4] w-full rounded-2xl" />
            <Skeleton className="h-4 w-3/4" />
            <div className="flex gap-2">
              <Skeleton className="h-6 w-16 rounded-full" />
              <Skeleton className="h-6 w-16 rounded-full" />
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

export function ResultsGrid({
  catalogItems,
  catalogTotal,
  searchResults,
  searchMeta,
  isLoading,
  error,
  onRetry,
  onSelectReference,
  onResetFilters,
}: ResultsGridProps) {
  const isSearchView = searchResults !== null && searchMeta !== null;
  const itemsToRender = isSearchView ? searchResults : catalogItems;

  return (
    <section aria-label="Product results" className="space-y-5">
      {/* Stage header / telemetry bar */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
        <div className="space-y-1">
          <h2 className="text-2xl font-semibold tracking-tight text-[var(--ink)]">
            {isSearchView ? "Ranked Matches" : "Indexed Catalog"}
          </h2>
          <p className="text-sm text-[var(--ink-muted)] max-w-[65ch]">
            {isSearchView
              ? `Top ${searchResults.length} nearest neighbors in ${searchMeta.mode} embedding space.`
              : `Showing ${catalogItems.length} of ${catalogTotal} indexed items. Pick any piece as a visual anchor or upload a photo.`}
          </p>
        </div>

        {isSearchView && (
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="score">{searchMeta.mode.toUpperCase()}</Badge>
            <Badge variant="neutral" className="font-mono">
              {searchMeta.latency_ms.toFixed(1)} ms
            </Badge>
            {searchMeta.parsed_intent.inferred_anchor_category && (
              <Badge variant="accent">
                anchor:{searchMeta.parsed_intent.inferred_anchor_category}
              </Badge>
            )}
            {searchMeta.parsed_intent.target_styles.map((sty) => (
              <Badge key={sty} variant="accent">
                style:{sty}
              </Badge>
            ))}
            {searchMeta.parsed_intent.target_colors.map((col) => (
              <Badge key={col} variant="accent">
                color:{col}
              </Badge>
            ))}
            {searchMeta.parsed_intent.tone_shift && (
              <Badge variant="accent">
                tone:{searchMeta.parsed_intent.tone_shift}
              </Badge>
            )}
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[var(--danger-border)] bg-[var(--danger-soft)] px-5 py-4 text-sm text-[var(--danger-ink)]"
        >
          <p className="font-medium">{error}</p>
          <Button type="button" variant="secondary" size="sm" onClick={onRetry}>
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Retry</span>
          </Button>
        </div>
      )}

      {isLoading ? (
        <ResultsSkeleton />
      ) : itemsToRender.length === 0 ? (
        <div className="rounded-[2rem] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-1.5">
          <div className="flex flex-col items-center justify-center gap-3 rounded-[calc(2rem-0.375rem)] bg-[var(--surface-elevated)] px-6 py-16 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-full bg-[var(--surface-panel)] text-[var(--ink-muted)]">
              <Compass className="h-5 w-5" />
            </div>
            <div className="space-y-1 max-w-md">
              <p className="text-base font-semibold text-[var(--ink)]">
                No products matched the active constraints
              </p>
              <p className="text-sm text-[var(--ink-muted)]">
                Clear the category filter or lower the text fusion weight to broaden visual recall.
              </p>
            </div>
            <Button type="button" variant="secondary" onClick={onResetFilters}>
              Clear filters
            </Button>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-3">
          <AnimatePresence mode="popLayout">
            {itemsToRender.map((item, idx) => {
              const isResult = "final_score" in item;
              return (
                <motion.article
                  key={item.id}
                  layout
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.97 }}
                  transition={{
                    duration: 0.22,
                    delay: Math.min(idx * 0.025, 0.18),
                    ease: [0.32, 0.72, 0, 1],
                  }}
                  className="group rounded-[1.75rem] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-1.5 transition-colors duration-300 hover:border-[var(--border-strong)]"
                >
                  <div className="flex h-full flex-col rounded-[calc(1.75rem-0.375rem)] bg-[var(--surface-elevated)] overflow-hidden shadow-[inset_0_1px_1px_rgba(255,255,255,0.9)]">
                    {/* Product photograph matte */}
                    <div className="relative aspect-[3/4] w-full overflow-hidden bg-white border-b border-[var(--border-hairline)]">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={resolveImageUrl(item.image_url)}
                        alt={item.title}
                        loading="lazy"
                        className="h-full w-full object-contain p-3 transition-transform duration-500 ease-[cubic-bezier(0.32,0.72,0,1)] group-hover:scale-[1.04]"
                      />

                      {isResult && (
                        <div className="absolute inset-x-3 top-3 flex items-start justify-between gap-2">
                          <div className="flex flex-col gap-1">
                            <Badge variant="score">
                              Score {item.final_score.toFixed(3)}
                            </Badge>
                            <Badge
                              variant="neutral"
                              className="bg-white/90 backdrop-blur-sm font-mono text-[10px]"
                            >
                              CLIP {item.clip_score.toFixed(3)}
                            </Badge>
                          </div>

                          {item.rank_delta > 0 && (
                            <Badge variant="boost">
                              +{item.rank_delta} rank
                            </Badge>
                          )}
                        </div>
                      )}
                    </div>

                    {/* Metadata body */}
                    <div className="flex flex-1 flex-col justify-between gap-3 p-4">
                      <div className="space-y-2">
                        <div className="flex items-start justify-between gap-2">
                          <h3 className="line-clamp-2 text-sm font-semibold leading-snug text-[var(--ink)]">
                            {item.title}
                          </h3>
                          <span className="shrink-0 font-mono text-sm font-semibold text-[var(--ink)] tabular-nums">
                            ${item.price.toFixed(0)}
                          </span>
                        </div>

                        <div className="flex flex-wrap gap-1.5">
                          <Badge variant="neutral">{item.category}</Badge>
                          <Badge variant="neutral">{item.color}</Badge>
                          <Badge variant="neutral">{item.style}</Badge>
                          {isResult &&
                            item.matched_attributes.slice(0, 2).map((attr) => (
                              <Badge key={attr} variant="accent" className="font-mono">
                                {attr}
                              </Badge>
                            ))}
                        </div>
                      </div>

                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() => onSelectReference(item)}
                        className="w-full justify-between h-10 pl-4 pr-1.5"
                      >
                        <span>Use as reference</span>
                        <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[var(--surface-panel)] text-[var(--ink)]">
                          <ArrowUpRight className="h-3.5 w-3.5" />
                        </span>
                      </Button>
                    </div>
                  </div>
                </motion.article>
              );
            })}
          </AnimatePresence>
        </div>
      )}
    </section>
  );
}
