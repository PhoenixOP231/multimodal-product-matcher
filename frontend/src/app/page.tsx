"use client";

import * as React from "react";
import { getCatalog, getHealth, searchProducts } from "@/lib/api";
import type {
  CatalogFacets,
  HealthResponse,
  ProductItem,
  SearchQueryMeta,
  SearchResultItem,
} from "@/lib/types";
import { FloatingNav } from "@/components/floating-nav";
import { QueryComposer } from "@/components/query-composer";
import { ResultsGrid } from "@/components/results-grid";

function pickDiverseSamples(items: ProductItem[]): ProductItem[] {
  const seenCats = new Set<string>();
  const diverse: ProductItem[] = [];
  for (const item of items) {
    if (!seenCats.has(item.category)) {
      seenCats.add(item.category);
      diverse.push(item);
      if (diverse.length >= 6) break;
    }
  }
  if (diverse.length < 6) {
    for (const item of items) {
      if (!diverse.some((d) => d.id === item.id)) {
        diverse.push(item);
        if (diverse.length >= 6) break;
      }
    }
  }
  return diverse;
}

export default function HomePage() {
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = React.useState<string | null>(null);

  const [catalogItems, setCatalogItems] = React.useState<ProductItem[]>([]);
  const [sampleLooks, setSampleLooks] = React.useState<ProductItem[]>([]);
  const [catalogTotal, setCatalogTotal] = React.useState(0);
  const [facets, setFacets] = React.useState<CatalogFacets>({
    categories: [],
    colors: [],
    styles: [],
  });

  const [uploadedFile, setUploadedFile] = React.useState<File | null>(null);
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = React.useState<string | null>(null);
  const [selectedReference, setSelectedReference] = React.useState<ProductItem | null>(null);
  const [textModifier, setTextModifier] = React.useState("");
  const [fusionWeight, setFusionWeight] = React.useState(0.35);
  const [rerank, setRerank] = React.useState(true);
  const [categoryFilter, setCategoryFilter] = React.useState("");

  const [searchResults, setSearchResults] = React.useState<SearchResultItem[] | null>(null);
  const [searchMeta, setSearchMeta] = React.useState<SearchQueryMeta | null>(null);
  const [isLoading, setIsLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);

  const searchAbortRef = React.useRef<AbortController | null>(null);

  const loadInitialState = React.useCallback(async () => {
    setIsLoading(true);
    setError(null);
    setHealthError(null);
    try {
      const [h, cat] = await Promise.all([
        getHealth(),
        getCatalog({ limit: 48, offset: 0 }),
      ]);
      setHealth(h);
      setCatalogItems(cat.items.slice(0, 24));
      setSampleLooks(pickDiverseSamples(cat.items));
      setCatalogTotal(cat.total);
      setFacets(cat.facets);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to connect to backend API";
      setHealthError(msg);
      setError(msg);
    } finally {
      setIsLoading(false);
    }
  }, []);

  React.useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      getHealth(controller.signal),
      getCatalog({ limit: 48, offset: 0, signal: controller.signal }),
    ])
      .then(([h, cat]) => {
        if (controller.signal.aborted) return;
        setHealth(h);
        setCatalogItems(cat.items.slice(0, 24));
        setSampleLooks(pickDiverseSamples(cat.items));
        setCatalogTotal(cat.total);
        setFacets(cat.facets);
      })
      .catch((err) => {
        if ((err as Error).name === "AbortError") return;
        const msg = err instanceof Error ? err.message : "Failed to connect to backend API";
        setHealthError(msg);
        setError(msg);
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsLoading(false);
        }
      });
    return () => {
      controller.abort();
      searchAbortRef.current?.abort();
    };
  }, []);

  React.useEffect(() => {
    return () => {
      if (uploadedPreviewUrl) {
        URL.revokeObjectURL(uploadedPreviewUrl);
      }
    };
  }, [uploadedPreviewUrl]);

  const handleUploadFile = (file: File | null) => {
    if (uploadedPreviewUrl) {
      URL.revokeObjectURL(uploadedPreviewUrl);
    }
    if (!file) {
      setUploadedFile(null);
      setUploadedPreviewUrl(null);
      return;
    }
    setSelectedReference(null);
    setUploadedFile(file);
    setUploadedPreviewUrl(URL.createObjectURL(file));
  };

  const executeSearch = React.useCallback(
    async (opts?: {
      overrideText?: string;
      overrideRef?: ProductItem | null;
      overrideWeight?: number;
      overrideRerank?: boolean;
      overrideCat?: string;
    }) => {
      const refItem = opts?.overrideRef !== undefined ? opts.overrideRef : selectedReference;
      const textVal = opts?.overrideText !== undefined ? opts.overrideText : textModifier;
      const weightVal = opts?.overrideWeight !== undefined ? opts.overrideWeight : fusionWeight;
      const rerankVal = opts?.overrideRerank !== undefined ? opts.overrideRerank : rerank;
      const catVal = opts?.overrideCat !== undefined ? opts.overrideCat : categoryFilter;

      const hasFile = uploadedFile !== null && opts?.overrideRef === undefined;
      if (!hasFile && !refItem && !textVal.trim()) {
        return;
      }

      searchAbortRef.current?.abort();
      const controller = new AbortController();
      searchAbortRef.current = controller;

      setIsLoading(true);
      setError(null);
      try {
        const res = await searchProducts({
          imageFile: hasFile ? uploadedFile : null,
          referenceItemId: hasFile ? null : refItem?.id ?? null,
          text: textVal,
          fusionWeight: weightVal,
          rerank: rerankVal,
          topK: 12,
          categoryFilter: catVal || null,
          signal: controller.signal,
        });
        setSearchResults(res.results);
        setSearchMeta(res.query);
      } catch (err) {
        if ((err as Error).name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Search request failed");
      } finally {
        if (searchAbortRef.current === controller) {
          setIsLoading(false);
        }
      }
    },
    [uploadedFile, selectedReference, textModifier, fusionWeight, rerank, categoryFilter]
  );

  const handleSelectReference = (item: ProductItem | null) => {
    if (uploadedPreviewUrl) {
      URL.revokeObjectURL(uploadedPreviewUrl);
      setUploadedPreviewUrl(null);
      setUploadedFile(null);
    }
    setSelectedReference(item);
    if (item) {
      void executeSearch({ overrideRef: item });
    }
  };

  const handleReset = () => {
    searchAbortRef.current?.abort();
    handleUploadFile(null);
    setSelectedReference(null);
    setTextModifier("");
    setFusionWeight(0.35);
    setRerank(true);
    setCategoryFilter("");
    setSearchResults(null);
    setSearchMeta(null);
    setError(null);
  };

  return (
    <div className="min-h-screen pb-16">
      <FloatingNav
        health={health}
        healthError={healthError}
        hasActiveSearch={searchResults !== null || Boolean(uploadedFile || selectedReference || textModifier)}
        onReset={handleReset}
      />

      <main className="mx-auto mt-8 w-full max-w-[1380px] px-4 sm:px-6">
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-[400px_1fr] lg:items-start">
          <QueryComposer
            uploadedFile={uploadedFile}
            uploadedPreviewUrl={uploadedPreviewUrl}
            selectedReference={selectedReference}
            textModifier={textModifier}
            fusionWeight={fusionWeight}
            rerank={rerank}
            categoryFilter={categoryFilter}
            facets={facets}
            sampleLooks={sampleLooks}
            isSearching={isLoading}
            onUploadFile={(f) => {
              handleUploadFile(f);
            }}
            onSelectReference={handleSelectReference}
            onChangeText={setTextModifier}
            onChangeFusionWeight={(w) => {
              setFusionWeight(w);
              if (searchResults !== null) {
                void executeSearch({ overrideWeight: w });
              }
            }}
            onChangeRerank={(checked) => {
              setRerank(checked);
              if (searchResults !== null) {
                void executeSearch({ overrideRerank: checked });
              }
            }}
            onChangeCategoryFilter={(cat) => {
              setCategoryFilter(cat);
              if (searchResults !== null) {
                void executeSearch({ overrideCat: cat });
              }
            }}
            onSubmitSearch={(overrideText) => {
              void executeSearch({ overrideText });
            }}
          />

          <ResultsGrid
            catalogItems={catalogItems}
            catalogTotal={catalogTotal}
            searchResults={searchResults}
            searchMeta={searchMeta}
            isLoading={isLoading}
            error={error}
            onRetry={() => {
              if (searchResults !== null || uploadedFile || selectedReference || textModifier.trim()) {
                void executeSearch();
              } else {
                void loadInitialState();
              }
            }}
            onSelectReference={(item) => handleSelectReference(item)}
            onResetFilters={() => {
              setCategoryFilter("");
              setFusionWeight(0.35);
              if (searchResults !== null) {
                void executeSearch({ overrideCat: "", overrideWeight: 0.35 });
              }
            }}
          />
        </div>
      </main>
    </div>
  );
}
