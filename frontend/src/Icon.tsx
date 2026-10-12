// Line icons drawn on a 24px grid with the current text colour. Decorative: the text next to each one names it.
const PATHS = {
  library: "M4 4h4v16H4zM10 4h4v16h-4zM16.5 4.5l3.5 1-4 14.5-3.5-1z",
  doubt: "M4 5h16v11H9l-5 4zM10 9a2 2 0 1 1 2.5 1.9c-.3.1-.5.4-.5.7V12M12 14.2v.1",
  practice: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM8 12.5l2.7 2.7L16 9.5",
  cards: "M3 7h14v12H3zM7 4h14v12",
  progress: "M4 20V4M4 20h16M8 16v-4M12 16V8M16 16v-6",
  topics: "M5 5h14M5 5v14M9 9h10M9 13h10M9 17h6M5 9h1M5 13h1M5 17h1",
  map: "M6 6m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0M18 6m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0M12 18m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7.5 7.5l3.5 8.5M16.5 7.5L13 16",
  review: "M4 20h4L19 9l-4-4L4 16zM13 7l4 4",
  evaluate: "M9 4h6v3H9zM6 6H5v15h14V6h-1M9 13l2 2 4-4",
  plus: "M12 5v14M5 12h14",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v4h16v-4",
  back: "M15 5l-7 7 7 7",
  next: "M9 5l7 7-7 7",
  read: "M3 5h7a2 2 0 0 1 2 2v13a2 2 0 0 0-2-2H3zM21 5h-7a2 2 0 0 0-2 2v13a2 2 0 0 1 2-2h7z",
  more: "M5 12h.01M12 12h.01M19 12h.01",
  close: "M6 6l12 12M18 6L6 18",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4",
  zoomIn: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4M8 11h6M11 8v6",
  zoomOut: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4M8 11h6",
  send: "M4 12l16-8-6 16-2-7z",
  signout: "M15 4h4v16h-4M10 8l-4 4 4 4M6 12h10",
  trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6",
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return (
    <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
         strokeWidth={name === "more" ? 3 : 1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d={PATHS[name]} />
    </svg>
  );
}
