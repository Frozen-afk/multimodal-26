import type { ReactNode } from "react";
import { Link } from "react-router";

/** Screen heading: the title, one line of purpose, and optional actions on the right. */
export function PageHeading({ title, action, children }: { title: ReactNode; action?: ReactNode; children?: ReactNode }) {
  return (
    <div className="page-heading">
      <div>
        <h1>{title}</h1>
        {children && <p className="lede">{children}</p>}
      </div>
      {action && <div className="page-actions">{action}</div>}
    </div>
  );
}

/** Shown in place of a course screen when no course is open yet. */
export function NoCourse({ what }: { what: string }) {
  return (
    <div className="empty-state">
      <h2>Open a course first</h2>
      <p>{what} works on one course at a time. Choose one from your library, or create a course and add its PDFs.</p>
      <Link className="button primary" to="/">Go to my courses</Link>
    </div>
  );
}
