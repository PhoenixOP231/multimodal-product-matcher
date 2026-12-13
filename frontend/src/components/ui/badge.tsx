import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium tracking-wide transition-colors tabular-nums",
  {
    variants: {
      variant: {
        neutral:
          "bg-[var(--surface-panel)] text-[var(--ink-muted)] border border-[var(--border-hairline)]",
        score:
          "bg-[var(--ink)] text-[var(--surface-paper)] font-mono",
        accent:
          "bg-[var(--accent-soft)] text-[var(--accent-deep)] border border-[var(--accent-border)]",
        boost:
          "bg-[var(--emerald-soft)] text-[var(--emerald-ink)] border border-[var(--emerald-border)] font-mono",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
