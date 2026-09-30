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
  unit_id: number; origin: "source" | "derived"; modality: "text" | "table" | "figure" | "transcript";
  image_kind: "figure" | "slide" | "keyframe" | null;
  source_id: number; source_kind: "pdf" | "pptx" | "video";
  filename: string; page: number | null; bbox: number[] | null; t_start: number | null; t_end: number | null;
  excerpt: string; linked: number[];
}
export interface Claim { text: string; kind: "source" | "outside"; citation_ids: number[] }
export interface Answer {
  answer_id: number | null; refused: boolean; refusal_reason: "insufficient_evidence" | "no_supported_claims" | null;
  outside_knowledge_enabled: boolean; verification_level: number; claims: Claim[]; citations: Citation[];
  nearest: Citation[]; micro_check: Question | null;
}

// Assessment (mirrors models.py: QuestionOut, Graded, Report, AssessmentOut, StudentOut)
export type QType = "mcq" | "short" | "numeric";
export interface Question {
  attempt_id: number; question_id: number; type: QType; stem: string; options: string[] | null;
  concept_names: string[]; difficulty: "easy" | "medium" | "hard"; verification_level: number;
  prerequisite_check: boolean; for_concept: string | null;
}
export interface ConceptState { concept_id: number; mastery: number; confidence: number }
export interface Graded {
  attempt_id: number; score: number; correct_answer: string; feedback: string; citations: Citation[];
  misconception: string | null; mastery_after: ConceptState[]; assessment_done: boolean; next_question: Question | null;
}
export interface AssessmentOut {
  id: number; kind: "quiz" | "exam" | "diagnostic" | "microcheck"; taxonomy_version: number; questions: Question[];
}
export interface AttemptBody { choice?: number; value?: number; text?: string }
export interface Scope { concept_ids?: number[]; topic_ids?: number[]; source_ids?: number[] }
export interface Student { id: number; name: string; goals: string; exam_date: string | null; language: "en" | "hi" }
export interface Report {
  assessment_id: number; kind: string; taxonomy_version: number; score: number; answered: number; total: number;
  weak_topics: { concept_id: number; name: string; mastery: number; confidence: number }[];
  misconceptions: { misconception_id: number; concept: string; description: string; evidence_attempt_ids: number[]; repeated: boolean }[];
  next_concepts: { concept_id: number; name: string; reason: string }[];
  items: { attempt_id: number; concepts: string[]; score: number | null; verification_level: number; prerequisite_check: boolean }[];
}

export interface TaxonomyStats {
  units: number; tagged: number; needs_review: number; untagged: number; concepts: number; topics: number;
  accepted_edges: number; rejected_edges: number; rejected_cycle_edges: number;
}
export interface Concept {
  id: number; kind: "topic" | "concept"; name: string; definition: string; aliases: string[];
  parent_id: number | null; syllabus_order: number; tagged_units: number; review_units: number;
}
export interface TagReview { unit_id: number; concept_id: number; concept: string; match_cosine: number; role: string; excerpt: string }
export interface Migration {
  id: number; from_concept_id: number | null; from_name: string | null; to_concept_id: number | null;
  to_name: string | null; kind: "same" | "renamed" | "merged" | "split" | "dropped" | "new"; weight: number;
}
export interface Taxonomy {
  version: number; status: "building" | "candidate" | "activated" | "rejected" | "failed"; active: boolean;
  parent_version: number | null; warnings: string[]; stats: TaxonomyStats; concepts: Concept[];
  review_tags: TagReview[]; migrations: Migration[];
}
export interface GraphNode {
  id: number; kind: "topic" | "concept"; name: string; parent_id: number | null; mastery: number | null;
  confidence: number | null; tagged_units: number; review_units: number;
}
export interface GraphEdge { src: number; dst: number; confidence: number; evidence_unit_ids: number[] }
export interface Graph { version: number; warnings: string[]; nodes: GraphNode[]; edges: GraphEdge[] }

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
  taxonomy: (courseId: number, version?: number) =>
    call<Taxonomy>(`/courses/${courseId}/taxonomy${version ? `?version=${version}` : ""}`),
  graph: (courseId: number, studentId?: number) =>
    call<Graph>(`/courses/${courseId}/graph${studentId ? `?student_id=${studentId}` : ""}`),
  rebuildTaxonomy: (courseId: number) => call<Job>(`/courses/${courseId}/rebuild-taxonomy`, { method: "POST" }),
  retryJob: (id: number) => call<Job>(`/jobs/${id}/retry`, { method: "POST" }),
  chat: (courseId: number, message: string, studentId?: number) =>
    call<Answer>("/chat", json({ course_id: courseId, message, student_id: studentId })),
  students: () => call<Student[]>("/students"),
  createStudent: (body: { name: string; goals: string; exam_date?: string; language: "en" | "hi" }) =>
    call<Student>("/students", json(body)),
  intake: (studentId: number, courseId: number, selfRatings: Record<number, number>) =>
    call<{ ok: boolean; concepts_rated: number }>(`/students/${studentId}/intake`, json({ course_id: courseId, self_ratings: selfRatings })),
  createAssessment: (body: { student_id: number; course_id: number; kind: "quiz" | "exam" | "diagnostic"; scope: Scope; n: number; types?: QType[] }) =>
    call<AssessmentOut>("/assessments", json(body)),
  answer: (attemptId: number, body: AttemptBody) => call<Graded>(`/attempts/${attemptId}`, json(body)),
  report: (assessmentId: number) => call<Report>(`/assessments/${assessmentId}/report`),
  fileUrl: (sourceId: number) => `/api/sources/${sourceId}/file`,
  imageUrl: (unitId: number) => `/api/units/${unitId}/image`,
  unit: (unitId: number, courseId?: number) => call<Citation>(`/units/${unitId}${courseId ? `?course_id=${courseId}` : ""}`),
};
