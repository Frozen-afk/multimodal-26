// Types mirror backend/app/models.py (CourseOut, Answer, Citation). The dev proxy maps /api to the backend.

export type CourseState =
  | "created" | "ingesting" | "building_taxonomy" | "filling_bank" | "ready" | "updating" | "failed" | "archived";

export interface Job {
  id: number; kind: string; status: "queued" | "running" | "succeeded" | "dead" | "cancelled";
  progress: number; attempts: number; max_attempts: number; last_error: string | null;
}
export interface Source {
  id: number; kind: "pdf" | "pptx" | "video"; filename: string;
  state: "queued" | "processing" | "ready" | "failed" | "retired"; job: Job | null;
}
export interface Course {
  id: number; name: string; state: CourseState; taxonomy_warnings: string[]; sources: Source[]; jobs: Job[];
}
export interface Citation {
  unit_id: number; origin: "source" | "derived"; source_id: number; source_kind: "pdf" | "pptx" | "video";
  filename: string; page: number | null; bbox: number[] | null; t_start: number | null; t_end: number | null;
  excerpt: string; linked: number[];
}
export interface Claim { text: string; kind: "source" | "outside"; citation_ids: number[] }
export interface Answer {
  answer_id: number | null; refused: boolean; refusal_reason: "insufficient_evidence" | "no_supported_claims" | null;
  outside_knowledge_enabled: boolean; verification_level: number; claims: Claim[]; citations: Citation[];
  nearest: Citation[];
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  createCourse: (name: string) => call<Course>("/courses", json({ name })),
  getCourse: (id: number) => call<Course>(`/courses/${id}`),
  upload: (courseId: number, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return call<{ source: Source; job: Job | null; duplicate: boolean }>(`/courses/${courseId}/sources`, { method: "POST", body: form });
  },
  retryJob: (id: number) => call<Job>(`/jobs/${id}/retry`, { method: "POST" }),
  chat: (courseId: number, message: string) => call<Answer>("/chat", json({ course_id: courseId, message })),
  fileUrl: (sourceId: number) => `/api/sources/${sourceId}/file`,
};
