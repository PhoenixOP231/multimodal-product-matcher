"use client";

import * as React from "react";
import {
  ArrowRight,
  ImagePlus,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import { resolveImageUrl } from "@/lib/api";
import type { CatalogFacets, ProductItem } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";

const MODIFIER_PRESETS = [
  "same jacket but formal",
  "darker color",
  "lighter shade",
  "casual weekend look",
];

interface QueryComposerProps {
  uploadedFile: File | null;
  uploadedPreviewUrl: string | null;
  selectedReference: ProductItem | null;
  textModifier: string;
  fusionWeight: number;
  rerank: boolean;
  categoryFilter: string;
  facets: CatalogFacets;
  sampleLooks: ProductItem[];
  isSearching: boolean;
  onUploadFile: (file: File | null) => void;
  onSelectReference: (item: ProductItem | null) => void;
  onChangeText: (text: string) => void;
  onChangeFusionWeight: (weight: number) => void;
  onChangeRerank: (rerank: boolean) => void;
  onChangeCategoryFilter: (cat: string) => void;
  onSubmitSearch: (overrideText?: string) => void;
}

export function QueryComposer({
  uploadedFile,
  uploadedPreviewUrl,
  selectedReference,
  textModifier,
  fusionWeight,
  rerank,
  categoryFilter,
  facets,
  sampleLooks,
  isSearching,
  onUploadFile,
  onSelectReference,
  onChangeText,
  onChangeFusionWeight,
  onChangeRerank,
  onChangeCategoryFilter,
  onSubmitSearch,
}: QueryComposerProps) {
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = React.useState(false);

  const hasVisualQuery = Boolean(uploadedPreviewUrl || selectedReference);
  const canSearch = hasVisualQuery || textModifier.trim().length > 0;
  const visualPct = Math.round((1 - fusionWeight) * 100);
  const textPct = Math.round(fusionWeight * 100);

  const handleFiles = (files: FileList | null) => {
    const file = files?.[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) return;
    onUploadFile(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  const clearVisual = () => {
    onUploadFile(null);
    onSelectReference(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <aside className="lg:sticky lg:top-24">
      <div className="rounded-[2rem] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-1.5">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (canSearch) onSubmitSearch();
          }}
          className="rounded-[calc(2rem-0.375rem)] bg-[var(--surface-elevated)] p-5 shadow-[inset_0_1px_1px_rgba(255,255,255,0.9)] space-y-5"
        >
          <div className="flex items-center justify-between">
            <h1 className="text-lg font-semibold tracking-tight text-[var(--ink)]">
              Multimodal Query
            </h1>
            {hasVisualQuery && (
              <button
                type="button"
                onClick={clearVisual}
                className="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium text-[var(--ink-muted)] hover:bg-[var(--surface-panel)] hover:text-[var(--ink)] transition-colors cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
                Clear image
              </button>
            )}
          </div>

          {/* Drag-and-drop image zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={cn(
              "relative overflow-hidden rounded-2xl border transition-all duration-200",
              isDragging
                ? "border-[var(--accent-deep)] bg-[var(--accent-soft)]/50"
                : "border-dashed border-[var(--border-strong)] bg-[var(--surface-paper)] hover:border-[var(--ink-muted)]"
            )}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              aria-label="Upload reference product photo"
              className="sr-only"
              onChange={(e) => handleFiles(e.target.files)}
            />

            {uploadedPreviewUrl ? (
              <div className="flex items-center gap-4 p-3.5">
                <div className="relative h-24 w-20 shrink-0 overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-white">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={uploadedPreviewUrl}
                    alt="Uploaded query reference"
                    className="h-full w-full object-contain p-1"
                  />
                </div>
                <div className="min-w-0 flex-1 space-y-1.5">
                  <Badge variant="accent">Uploaded Photo</Badge>
                  <p className="truncate text-sm font-medium text-[var(--ink)]">
                    {uploadedFile?.name || "Reference photo"}
                  </p>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="text-xs font-medium text-[var(--accent-deep)] underline underline-offset-4 hover:opacity-80 cursor-pointer"
                  >
                    Replace file
                  </button>
                </div>
              </div>
            ) : selectedReference ? (
              <div className="flex items-center gap-4 p-3.5">
                <div className="relative h-24 w-20 shrink-0 overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-white">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={resolveImageUrl(selectedReference.image_url)}
                    alt={selectedReference.title}
                    className="h-full w-full object-contain p-1"
                  />
                </div>
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap gap-1.5">
                    <Badge variant="accent">{selectedReference.category}</Badge>
                    <Badge variant="neutral">{selectedReference.style}</Badge>
                  </div>
                  <p className="line-clamp-2 text-sm font-medium text-[var(--ink)]">
                    {selectedReference.title}
                  </p>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="text-xs font-medium text-[var(--accent-deep)] underline underline-offset-4 hover:opacity-80 cursor-pointer"
                  >
                    Or upload local photo
                  </button>
                </div>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex w-full flex-col items-center justify-center gap-2 px-5 py-7 text-center cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                <div className="flex h-11 w-11 items-center justify-center rounded-full border border-[var(--border-hairline)] bg-[var(--surface-elevated)] text-[var(--ink)]">
                  <ImagePlus className="h-5 w-5" />
                </div>
                <div className="space-y-0.5">
                  <p className="text-sm font-medium text-[var(--ink)]">
                    Drop a reference photo or browse
                  </p>
                  <p className="text-xs text-[var(--ink-muted)]">
                    JPEG, PNG, or WebP up to 10 MB
                  </p>
                </div>
              </button>
            )}
          </div>

          {/* Quick-pick sample looks */}
          {sampleLooks.length > 0 && (
            <div className="space-y-2">
              <span className="block text-xs font-medium text-[var(--ink-muted)]">
                Quick-pick catalog anchors
              </span>
              <div className="grid grid-cols-6 gap-2">
                {sampleLooks.slice(0, 6).map((item) => {
                  const active = selectedReference?.id === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      title={`${item.title} (${item.category}, ${item.style})`}
                      onClick={() => {
                        onUploadFile(null);
                        onSelectReference(item);
                      }}
                      className={cn(
                        "group relative aspect-square overflow-hidden rounded-xl border bg-white p-1 transition-all duration-200 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]",
                        active
                          ? "border-[var(--accent-deep)] ring-2 ring-[var(--accent-deep)]/25"
                          : "border-[var(--border-hairline)] hover:border-[var(--border-strong)]"
                      )}
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={resolveImageUrl(item.image_url)}
                        alt={item.title}
                        className="h-full w-full object-contain transition-transform duration-300 group-hover:scale-105"
                      />
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Text modifier input & presets */}
          <div className="space-y-2.5">
            <label
              htmlFor="text-modifier"
              className="block text-xs font-medium text-[var(--ink-muted)]"
            >
              Text refinement modifier (optional)
            </label>
            <Input
              id="text-modifier"
              value={textModifier}
              onChange={(e) => onChangeText(e.target.value)}
              placeholder='e.g. "same jacket but formal" or "darker color"'
            />
            <div className="flex flex-wrap gap-1.5">
              {MODIFIER_PRESETS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => {
                    onChangeText(preset);
                    if (hasVisualQuery) {
                      onSubmitSearch(preset);
                    }
                  }}
                  className={cn(
                    "rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer",
                    textModifier.toLowerCase() === preset
                      ? "border-[var(--accent-deep)] bg-[var(--accent-soft)] text-[var(--accent-deep)]"
                      : "border-[var(--border-hairline)] bg-[var(--surface-paper)] text-[var(--ink-muted)] hover:border-[var(--border-strong)] hover:text-[var(--ink)]"
                  )}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>

          {/* Fusion Weight Slider */}
          <div className="space-y-1.5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-paper)] p-3.5">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="fusion-slider"
                className="flex items-center gap-1.5 text-xs font-medium text-[var(--ink)]"
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                Fusion weight
              </label>
              <span className="font-mono text-xs font-medium text-[var(--accent-deep)] tabular-nums">
                {visualPct}% Visual · {textPct}% Text
              </span>
            </div>
            <Slider
              id="fusion-slider"
              aria-label="Multimodal fusion weight"
              min={0}
              max={1}
              step={0.05}
              value={[fusionWeight]}
              onValueChange={([val]) => onChangeFusionWeight(val)}
            />
            <div className="flex justify-between text-[11px] text-[var(--ink-subtle)]">
              <span>Pure Visual</span>
              <span>Balanced</span>
              <span>Pure Text</span>
            </div>
          </div>

          {/* Metadata Re-Ranker + Category Filter */}
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-3 rounded-2xl border border-[var(--border-hairline)] bg-[var(--surface-paper)] px-3.5 py-2.5">
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--ink)]">
                  <Sparkles className="h-3.5 w-3.5 text-[var(--accent-deep)]" />
                  <span>Pairwise metadata re-ranking</span>
                </div>
                <p className="text-[11px] text-[var(--ink-muted)]">
                  Aligns category, color &amp; style attributes
                </p>
              </div>
              <Switch
                aria-label="Enable pairwise metadata re-ranking"
                checked={rerank}
                onCheckedChange={onChangeRerank}
              />
            </div>

            <div className="flex items-center justify-between gap-3">
              <label
                htmlFor="category-filter"
                className="text-xs font-medium text-[var(--ink-muted)]"
              >
                Category filter
              </label>
              <select
                id="category-filter"
                value={categoryFilter}
                onChange={(e) => onChangeCategoryFilter(e.target.value)}
                className="h-10 rounded-xl border border-[var(--border-hairline)] bg-[var(--surface-elevated)] px-3 text-xs font-medium text-[var(--ink)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
              >
                <option value="">All categories</option>
                {facets.categories.map((cat) => (
                  <option key={cat} value={cat}>
                    {cat.charAt(0).toUpperCase() + cat.slice(1)}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Primary Search CTA (Button-in-Button trailing icon) */}
          <Button
            type="submit"
            size="lg"
            disabled={!canSearch || isSearching}
            className="w-full justify-between"
          >
            <span className="pl-2">
              {isSearching ? "Matching embeddings..." : "Find Matching Products"}
            </span>
            <span className="flex h-8 w-8 items-center justify-center rounded-full bg-white/15">
              <ArrowRight className="h-4 w-4" />
            </span>
          </Button>
        </form>
      </div>
    </aside>
  );
}
