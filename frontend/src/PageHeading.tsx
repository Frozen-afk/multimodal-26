import type { ReactNode } from "react";

/** Screen hero: small label, serif title, one line of purpose, and an optional action on the right. */
export function PageHeading({ eyebrow, title, action, children }: {
  eyebrow: string; title: ReactNode; action?: ReactNode; children?: ReactNode;
}) {
  return (
    <div className="page-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        {children && <p className="muted">{children}</p>}
      </div>
      {action}
    </div>
  );
}
