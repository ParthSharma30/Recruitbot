import type { ReactNode } from "react";

/** Renders a backend number exactly as received (String(value)); never rounded, adjusted or substituted. */
export function Num({ value, testId }: { value: number | null | undefined; testId?: string }) {
  return (
    <span className="font-mono tabular-nums" data-testid={testId}>
      {value === null || value === undefined ? "unavailable" : String(value)}
    </span>
  );
}

export function Loading({ label }: { label: string }) {
  return (
    <div role="status" className="flex items-center gap-2 text-slate-600 py-3">
      <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-400 border-t-transparent" />
      {label}
    </div>
  );
}

export function ErrorBox({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="rounded border border-red-300 bg-red-50 p-3 text-red-800 my-3">
      <p>{error}</p>
      {onRetry && (
        <button className="mt-2 text-sm underline" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Card({ title, children, right }: { title: string; children: ReactNode; right?: ReactNode }) {
  return (
    <section className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm my-4">
      <div className="flex items-baseline justify-between">
        <h2 className="text-lg font-semibold mb-2">{title}</h2>
        {right}
      </div>
      {children}
    </section>
  );
}

export function Button(props: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "danger" | "plain" }) {
  const { variant = "primary", className = "", ...rest } = props;
  const styles = {
    primary: "bg-indigo-600 text-white hover:bg-indigo-700 disabled:bg-indigo-300",
    danger: "bg-red-600 text-white hover:bg-red-700 disabled:bg-red-300",
    plain: "border border-slate-300 bg-white hover:bg-slate-100 disabled:opacity-50",
  }[variant];
  return <button className={`rounded px-4 py-2 text-sm font-medium ${styles} ${className}`} {...rest} />;
}
