import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2.5 whitespace-nowrap rounded-full text-sm font-medium transition-all duration-300 ease-[cubic-bezier(0.32,0.72,0,1)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--background)] disabled:pointer-events-none disabled:opacity-45 cursor-pointer select-none",
  {
    variants: {
      variant: {
        primary:
          "bg-[var(--ink)] text-[var(--surface-paper)] hover:bg-[var(--accent-deep)] active:scale-[0.985]",
        secondary:
          "bg-[var(--surface-panel)] text-[var(--ink)] border border-[var(--border-hairline)] hover:border-[var(--border-strong)] hover:bg-[var(--surface-elevated)] active:scale-[0.985]",
        ghost:
          "text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--surface-panel)]",
        outline:
          "border border-[var(--border-strong)] bg-transparent text-[var(--ink)] hover:bg-[var(--surface-panel)]",
      },
      size: {
        default: "h-11 px-5",
        sm: "h-9 px-3.5 text-xs",
        lg: "h-12 pl-6 pr-2.5 text-sm",
        icon: "h-11 w-11",
      },
    },
    defaultVariants: {
      variant: "primary",
      size: "default",
    },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, ...props }, ref) => (
    <button
      ref={ref}
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  )
);
Button.displayName = "Button";
