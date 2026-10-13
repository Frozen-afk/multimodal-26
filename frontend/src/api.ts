// Types mirror backend/app/models.py (CourseOut, Answer, Citation). The dev proxy maps /api to the backend.
// Every call carries the session's bearer token; a 401 renews it once from the tab's refresh token and retries.

import { refresh, session, type User } from "./session";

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
/** Question bank of the active topic map (mirrors models.py BankStatusOut). It never holds the course back. */
export interface BankStatus { starter_ready: boolean; generating: boolean; concepts: number; covered: number }
export interface Course {
  id: number; name: string; state: CourseState; progress: number; taxonomy_warnings: string[]; sources: Source[]; jobs: Job[];
  chat_ready: boolean; practice_ready: boolean; map_ready: boolean; active_taxonomy_version: number | null;
  bank?: BankStatus | null;         // null/absent before the first topic map
}
export interface CourseSummary { id: number; name: string; state: CourseState }
export interface Citation {
  unit_id: number; origin: "source" | "derived"; modality: "text" | "table" | "figure" | "transcript";
  image_kind: "figure" | "slide" | "keyframe" | null;
  source_id: number; source_kind: "pdf" | "pptx" | "video";
  filename: string; page: number | null; bbox: number[] | null; t_start: number | null; t_end: number | null;
  excerpt: string; linked: number[];
}
// `text` is Markdown, never HTML. `section` is the lesson part the claim belongs to ("" = a strict answer).
// `verification_level`: level of the check that let the claim through (course-claim check for "source", the general-knowledge
// check for "outside" in an enriched answer); 0 = unchecked. The text reaches the renderer unchanged, backslashes included.
export interface Claim {
  text: string; kind: "source" | "outside"; citation_ids: number[]; section: string; verification_level: number;
  original_text: string | null;
}
// null = a strict course-only answer (TUTOR_ENRICHMENT=false): no classification was made.
export type Category = "course_supported" | "course_mentioned" | "course_related" | "off_topic";
// A tutor lesson (models.py: Lesson). It holds no prose: `claims` are indexes into Answer.claims, which carry the text,
// kind, citations and verification level. Parts come in reading order; a part with nothing to show is absent.
export type SectionType =
  | "direct_answer" | "prerequisite_bridge" | "intuition" | "core_explanation" | "working_steps" | "examples" | "equations"
  | "diagram_walkthroughs" | "comparisons" | "limitations" | "common_confusions" | "exam_summary" | "next_topics";
// `latex` is raw LaTeX without delimiters, backslashes as the model wrote them; null = show the explanation only.
export interface MathBlock {
  claim: number; latex: string | null; mode: "inline" | "display"; explanation: string;
  symbols: { symbol: string; meaning: string }[]; status: "valid" | "repaired" | "fallback" | "unchecked"; repair_run_id: number | null;
}
export interface DiagramWalkthrough {
  claim: number; figure: Citation; components: { label: string; role: string }[]; flow: string[]; takeaway: string;
}
export interface LessonBlock { kind: "source" | "outside"; claims: number[] }
export interface LessonSection {
  type: SectionType; blocks: LessonBlock[]; equations: MathBlock[]; diagrams: DiagramWalkthrough[]; repaired: boolean;
}
export interface Lesson { sections: LessonSection[]; repair_run_id: number | null }
export interface Answer {
  answer_id: number | null; refused: boolean; refusal_reason: "insufficient_evidence" | "no_supported_claims" | null;
  outside_knowledge_enabled: boolean; category: Category | null; verification_level: number; claims: Claim[];
  citations: Citation[]; nearest: Citation[]; diagrams: Citation[]; lesson: Lesson | null;
  translated_to: "hi" | null; translation_failed: boolean; micro_check: Question | null;
  visual_available?: boolean;
  interactive_visuals?: boolean;   // the server will build an interactive visual for this answer on request
}
// A saved tutor conversation turn (models.py: ChatTurn). `sources` empty = asked about all of the course.
// `status` pending = the server is still preparing the answer (e.g. asked just before a reload); failed carries `error`.
export interface ChatTurn {
  id: number; question: string; response_mode: "brief" | "deep"; sources: { id: number; filename: string }[];
  status: "pending" | "answered" | "failed"; answer: Answer | null; error: string | null;
}
export interface GeneratedVisual {
  answer_id: number; image_url: string; model: string; source_unit_ids: number[]; caption: string;
}

// models.py VisualOut. `spec` is typed unknown on purpose: the renderer validates it itself before use (visualSpec.ts).
export interface VisualOut {
  answer_id: number; status: "ready" | "none" | "static_fallback" | "failed"; reason: string; spec: unknown;
  generator_run_id: number | null; verification_id: number | null; verification_level: number;
}

// Voice input (mirrors voice.py: VoiceConfig, VoiceOut). `failed` = the transcription job is dead.
export type VoiceLanguage = "auto" | "en" | "hi";
export interface VoiceConfig { max_seconds: number; max_bytes: number; languages: VoiceLanguage[]; mime_types: string[] }
export interface VoiceJob {
  id: number; course_id: number; student_id: number; status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  progress: number; language: VoiceLanguage; detected_language: string | null; transcript: string | null;
  duration_seconds: number; error: string | null; can_retry: boolean;
}

// Assessment (mirrors models.py: QuestionOut, Graded, Report, AssessmentOut, StudentOut)
// mcq = single correct (SCQ), msq = multiple correct (MCQ). Short answers are only graded (older banks hold them).
export type QType = "mcq" | "msq" | "short" | "numeric";
/** The types a quiz can ask for, and how many of each (POST /assessments `counts`). */
export type AskType = "mcq" | "msq" | "numeric";
export type QuestionCounts = Record<AskType, number>;
/** Questions still being written for an assessment (mirrors models.py GenerationOut). */
export interface Generation {
  status: "writing" | "done" | "stopped"; requested: QuestionCounts; ready: QuestionCounts; missing: QuestionCounts;
  progress: number; error: string | null;
  /** Why a type has questions missing: no_formulas, no_material, not_configured, not_verified, stopped. */
  reasons?: Partial<Record<AskType, string>>;
}
/** One past assessment of a course (GET /courses/{id}/assessments). */
export interface AssessmentSummary {
  id: number; kind: "quiz" | "exam" | "diagnostic"; created_at: string; finished_at: string | null;
  requested: QuestionCounts | null; types: Partial<Record<QType, number>>; total: number; answered: number;
  score: number | null; writing: boolean;
}
export interface Question {
  attempt_id: number; question_id: number; type: QType; stem: string; options: string[] | null;
  concept_names: string[]; difficulty: "easy" | "medium" | "hard"; verification_level: number;
  prerequisite_check: boolean; for_concept: string | null;
  answered?: boolean;            // already submitted (resuming a quiz)
  sources?: Citation[];          // where the question comes from; excerpts are empty until it is answered
}
export interface ConceptState {
  concept_id: number; mastery: number; confidence: number;
  name?: string | null; mastery_before?: number | null; answers?: number | null;
}
export interface Graded {
  attempt_id: number; score: number; correct_answer: string; feedback: string; citations: Citation[];
  misconception: string | null; mastery_after: ConceptState[]; assessment_done: boolean; next_question: Question | null;
}
export interface AssessmentOut {
  id: number; kind: "quiz" | "exam" | "diagnostic" | "microcheck"; taxonomy_version: number; questions: Question[];
  generation?: Generation | null;   // null/absent: every question was there from the start
  bank?: BankStatus | null;         // fewer questions than asked + generating: more are on their way
}
export interface AttemptBody { choice?: number; choices?: number[]; value?: number; text?: string }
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
  evidence: { reviewer?: string; op?: string; via?: string };
}
export type VersionStatus = "building" | "candidate" | "activated" | "rejected" | "failed";
export interface VersionInfo { version: number; status: VersionStatus; active: boolean; reviewer: string | null }
export interface Taxonomy {
  version: number; status: VersionStatus; active: boolean;
  parent_version: number | null; warnings: string[]; config: { review?: { reviewer: string; base_version: number } };
  stats: TaxonomyStats; concepts: Concept[]; review_tags: TagReview[]; migrations: Migration[];
  versions: VersionInfo[]; pending_version: number | null;
}
export interface ConceptUnit { unit_id: number; role: string; status: "accepted" | "needs_review" | "rejected"; match_cosine: number; excerpt: string }

// Taxonomy review edits (mirrors models.py: RenameEdit ... TagEdit)
export type ReviewEdit =
  | { op: "rename"; concept_id: number; name: string }
  | { op: "merge"; concept_ids: number[]; name?: string }
  | { op: "split"; concept_id: number; parts: { name: string; definition?: string; unit_ids: number[] }[] }
  | { op: "delete"; concept_id: number }
  | { op: "tag"; unit_id: number; concept_id: number; decision: "accept" | "reject" };

// Dashboard, schedule, flashcards
export interface DashConcept {
  concept_id: number; name: string; topic_id: number | null; mastery: number; confidence: number;
  practiced: boolean; due: string | null;
}
export interface DashTopic { topic_id: number; name: string; mastery: number; confidence: number; concepts: DashConcept[] }
export interface ScheduleItem { concept_id: number; name: string; day: string; status: "new" | "review" | "overdue"; mastery: number }
export interface ExamPlan {
  exam_date: string; days_left: number; daily_minutes: number; per_day_cap: number; scheduled: number; over_capacity: boolean;
}
export interface RecentReport {
  assessment_id: number; kind: "quiz" | "exam" | "diagnostic"; taxonomy_version: number; finished_at: string | null;
  answered: number; total: number; score: number;
}
export interface Dashboard {
  student: Student; course_id: number; course_name: string; taxonomy_version: number; topics: DashTopic[];
  schedule: ScheduleItem[]; exam_plan: ExamPlan | null; recent_reports: RecentReport[];
}
export interface Flashcard {
  question_id: number; concept_id: number; concept: string; type: QType; difficulty: "easy" | "medium" | "hard";
  front: string; back: string; explanation: string; verification_level: number; citations: Citation[];
}
// Topics page (mirrors models.py TopicsOut). A summary is an Answer: verified course sentences with citations and
// fact-checked general knowledge.
export type SummaryStatus = "ready" | "failed" | "pending";
export interface TopicPlace { source_id: number; filename: string; kind: "pdf" | "pptx" | "video"; pages: number[]; t_start: number | null; passages: number }
export interface TopicConcept {
  id: number; name: string; definition: string; summary: Answer | null; summary_status: SummaryStatus;
  learn_first: string[]; leads_to: string[]; places: TopicPlace[]; mastery: number | null;
}
export interface TopicNode { id: number; name: string; definition: string; summary: Answer | null; summary_status: SummaryStatus; concepts: TopicConcept[] }
export interface TopicsOut { version: number | null; status: "missing" | "writing" | "done" | "stopped"; progress: number; topics: TopicNode[] }

export interface GraphNode {
  id: number; kind: "topic" | "concept"; name: string; parent_id: number | null; mastery: number | null;
  confidence: number | null; tagged_units: number; review_units: number;
}
export interface GraphEdge { src: number; dst: number; confidence: number; evidence_unit_ids: number[] }
export interface Graph { version: number; warnings: string[]; nodes: GraphNode[]; edges: GraphEdge[] }

// Live evaluation (backend/app/evaluation.py). Annotations are a reviewer's input; the server fills none of them.
export type EvalCategory = "direct" | "multi_source" | "diagram" | "prerequisite" | "numerical" | "ambiguous" | "off_material";
export interface EvalGold { source_id: number; source?: string; kind?: "pdf" | "slide" | "video"; page?: number; bbox?: number[]; t?: number }
export interface EvalCitation {
  unit_id: number; source_id: number; source_kind: "pdf" | "pptx" | "video"; filename: string; page: number | null;
  bbox: number[] | null; t_start: number | null; t_end: number | null;
}
export interface EvalAnnotation {
  expected: "answerable" | "off_material" | null; category: EvalCategory | null; reference_answer: string | null;
  gold: EvalGold[]; human_reviewed: boolean; reviewed_by: string | null;
}
export interface EvalItem extends EvalAnnotation {
  id: number; answer_id: number; question: string; refused: boolean; refusal_reason: string | null; latency_ms: number | null;
  created_at: string; answer_text: string; citations: EvalCitation[]; reviewed_at: string | null; missing: string[];
}
export interface EvalCheck { name: string; ok: boolean; detail: string }
export interface EvalReport {
  id: number; session_id: number; mode: "diagnostic" | "formal"; include_personalization: boolean;
  status: "running" | "done" | "failed"; progress: number; error: string | null; final: boolean | null; created_at: string;
  finished_at: string | null; run: string | null; final_label: string | null; checks: EvalCheck[] | null;
  failures: { answer_id: number; error: string }[] | null;
  personalization: { included: boolean; reason?: string; source?: string } | null; n_questions: number | null; files: string[];
}
export interface EvalSession {
  id: number; course_id: number; name: string; created_at: string; frozen_at: string | null; dataset_sha256: string | null;
  items: EvalItem[]; sources: { id: number; kind: "pdf" | "pptx" | "video"; filename: string; state: string }[];
  reports: EvalReport[]; formal_ready: boolean; unreviewed: number;
}
export interface EvalSessionSummary { id: number; name: string; created_at: string; frozen_at: string | null; items: number; reports: number }
export interface EvalCandidate { answer_id: number; question: string; refused: boolean; latency_ms: number | null; created_at: string }

export interface AgentVisual {
  citation?: Citation;
  type: "diagram" | "video_clip" | "math" | "interactive" | "figure" | "takeaway";
  unit_id?: number;
  filename?: string;
  excerpt?: string;
  origin?: "pdf" | "video";
  source_id?: number;
  start?: number;
  end?: number;
  latex?: string;
  explanation?: string;
  spec?: any;
  bullets?: string[];
  badge?: string;
}

export interface AgentScene {
  id: number;
  title: string;
  narration: string;
  visual: AgentVisual;
  duration_est_sec: number;
  quick_questions: string[];
}

export interface AgentStoryboard {
  topic_name: string;
  summary: string;
  scenes: AgentScene[];
}

export interface AgentStoryboardRequest {
  topic_id?: number;
  concept_name?: string;
  source_id?: number;
  page?: number;
}

export interface AgentFastQARequest {
  unit_id?: number;
  course_id: number;
  question: string;
  topic?: string;
  current_scene_title?: string;
  current_scene_narration?: string;
  student_id?: number | null;
}

export interface AgentFastQAResponse {
  citations?: Citation[];
  refused?: boolean;
  answer: string;
  quick_followup?: string[];
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

function send(path: string, init?: RequestInit): Promise<Response> {
  const headers = new Headers(init?.headers);
  const token = session.token();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  return fetch(`/api${path}`, { ...init, headers, credentials: "omit" });
}

/** <img>, <video>, pdf.js and download links cannot send the bearer header: they carry the tab's media token. */
export function mediaUrl(url: string): string {
  const token = session.mediaToken();
  return token ? `${url}${url.includes("?") ? "&" : "?"}media_token=${encodeURIComponent(token)}` : url;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res = await send(path, init);
  if (res.status === 401 && await refresh()) res = await send(path, init);   // expired token: renew once
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  courses: () => call<CourseSummary[]>("/courses"),
  createCourse: (name: string) => call<Course>("/courses", json({ name })),
  getCourse: (id: number) => call<Course>(`/courses/${id}`),
  renameCourse: (id: number, name: string) => call<Course>(`/courses/${id}`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
  }),
  deleteCourse: (id: number) => call<void>(`/courses/${id}`, { method: "DELETE" }),
  removeSource: (courseId: number, sourceId: number) =>
    call<Course>(`/courses/${courseId}/sources/${sourceId}`, { method: "DELETE" }),
  restoreSource: (courseId: number, sourceId: number) =>
    call<Course>(`/courses/${courseId}/sources/${sourceId}/restore`, { method: "POST" }),
  // Workspace preferences live with the account: a field left out is unchanged, `course_id: null` forgets the course.
  updateMe: (body: { course_id?: number | null; voice_language?: VoiceLanguage }) =>
    call<User>("/auth/me", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  myStudent: () => call<Student>("/students/me"),
  upload: (courseId: number, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return call<{ source: Source; job: Job | null; duplicate: boolean }>(`/courses/${courseId}/sources`, { method: "POST", body: form });
  },
  taxonomy: (courseId: number, version?: number) =>
    call<Taxonomy>(`/courses/${courseId}/taxonomy${version ? `?version=${version}` : ""}`),
  graph: (courseId: number, studentId?: number) =>
    call<Graph>(`/courses/${courseId}/graph${studentId ? `?student_id=${studentId}` : ""}`),
  conceptUnits: (courseId: number, conceptId: number, version?: number) =>
    call<ConceptUnit[]>(`/courses/${courseId}/concepts/${conceptId}/units${version ? `?version=${version}` : ""}`),
  reviewTaxonomy: (courseId: number, reviewer: string, edits: ReviewEdit[]) =>
    call<Taxonomy>(`/courses/${courseId}/taxonomy/review`, json({ reviewer, edits })),
  activateReview: (courseId: number, version: number) =>
    call<Job>(`/courses/${courseId}/taxonomy/${version}/activate`, { method: "POST" }),
  rejectReview: (courseId: number, version: number) =>
    call<Taxonomy>(`/courses/${courseId}/taxonomy/${version}/reject`, { method: "POST" }),
  rebuildTaxonomy: (courseId: number) => call<Job>(`/courses/${courseId}/rebuild-taxonomy`, { method: "POST" }),
  retryJob: (id: number) => call<Job>(`/jobs/${id}/retry`, { method: "POST" }),
  chat: (courseId: number, message: string, studentId?: number, voiceTranscriptionId?: number,
         responseMode: "brief" | "deep" = "brief", sourceIds: number[] = []) =>
    call<Answer>("/chat", json({ course_id: courseId, message, student_id: studentId,
      voice_transcription_id: voiceTranscriptionId, response_mode: responseMode,
      scope: sourceIds.length > 0 ? { source_ids: sourceIds } : {} })),   // no source_ids = all of the course
  chatHistory: (courseId: number) => call<ChatTurn[]>(`/courses/${courseId}/chat`),
  clearChat: (courseId: number) => call<void>(`/courses/${courseId}/chat`, { method: "DELETE" }),
  voiceConfig: () => call<VoiceConfig>("/voice/config"),
  voiceUpload: (courseId: number, audio: Blob, language: VoiceLanguage, studentId?: number, signal?: AbortSignal) => {
    const form = new FormData();
    form.append("file", audio, "recording");
    form.append("course_id", String(courseId));
    form.append("language", language);
    if (studentId != null) form.append("student_id", String(studentId));
    return call<VoiceJob>("/voice/transcriptions", { method: "POST", body: form, signal });
  },
  voicePending: (courseId: number, studentId?: number) =>
    call<VoiceJob | null>(`/voice/transcriptions/pending?course_id=${courseId}${studentId ? `&student_id=${studentId}` : ""}`),
  voiceGet: (id: number) => call<VoiceJob>(`/voice/transcriptions/${id}`),
  voiceRetry: (id: number) => call<VoiceJob>(`/voice/transcriptions/${id}/retry`, { method: "POST" }),
  voiceClose: (id: number) => call<VoiceJob>(`/voice/transcriptions/${id}`, { method: "DELETE" }),
  interactiveVisual: (answerId: number, signal?: AbortSignal) =>
    call<VisualOut>(`/answers/${answerId}/interactive-visual`, { method: "POST", signal }),
  generateVisual: (answerId: number) =>
    call<GeneratedVisual>(`/answers/${answerId}/visual`, { method: "POST" }),
  updateStudent: (studentId: number, body: { goals?: string; exam_date?: string | null; language?: "en" | "hi" }) =>
    call<Student>(`/students/${studentId}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  dashboard: (studentId: number, courseId: number, dailyMinutes = 60) =>
    call<Dashboard>(`/students/${studentId}/dashboard?course_id=${courseId}&daily_minutes=${dailyMinutes}`),
  flashcards: (studentId: number, courseId: number, topicId?: number, limit = 20) =>
    call<Flashcard[]>(`/students/${studentId}/flashcards?course_id=${courseId}&limit=${limit}${topicId ? `&topic_ids=${topicId}` : ""}`),
  intake: (studentId: number, courseId: number, selfRatings: Record<number, number>) =>
    call<{ ok: boolean; concepts_rated: number }>(`/students/${studentId}/intake`, json({ course_id: courseId, self_ratings: selfRatings })),
  createAssessment: (body: { student_id: number; course_id: number; kind: "quiz" | "exam" | "diagnostic"; scope: Scope; n?: number; types?: AskType[]; counts?: QuestionCounts }) =>
    call<AssessmentOut>("/assessments", json(body)),
  answer: (attemptId: number, body: AttemptBody) => call<Graded>(`/attempts/${attemptId}`, json(body)),
  attemptFeedback: (attemptId: number) => call<{ graded: Graded | null; response: AttemptBody | null }>(`/attempts/${attemptId}/feedback`),
  topics: (courseId: number) => call<TopicsOut>(`/courses/${courseId}/topics`),
  writeTopicSummaries: (courseId: number) => call<TopicsOut>(`/courses/${courseId}/topics/summaries`, { method: "POST" }),
  courseAssessments: (courseId: number) => call<AssessmentSummary[]>(`/courses/${courseId}/assessments`),
  getAssessment: (assessmentId: number) => call<AssessmentOut>(`/assessments/${assessmentId}`),
  report: (assessmentId: number) => call<Report>(`/assessments/${assessmentId}/report`),
  evalSessions: (courseId: number) => call<EvalSessionSummary[]>(`/courses/${courseId}/evaluation/sessions`),
  evalCreate: (courseId: number, name: string) => call<EvalSession>(`/courses/${courseId}/evaluation/sessions`, json({ name })),
  evalAnswers: (courseId: number) => call<EvalCandidate[]>(`/courses/${courseId}/evaluation/answers`),
  evalSession: (id: number) => call<EvalSession>(`/evaluation/sessions/${id}`),
  evalAdd: (id: number, answerIds: number[]) => call<EvalSession>(`/evaluation/sessions/${id}/items`, json({ answer_ids: answerIds })),
  evalRemove: (id: number, itemId: number) => call<EvalSession>(`/evaluation/sessions/${id}/items/${itemId}`, { method: "DELETE" }),
  evalAsk: (id: number, message: string) => call<EvalSession>(`/evaluation/sessions/${id}/ask`, json({ message })),
  evalRerun: (id: number, itemId: number) => call<EvalSession>(`/evaluation/sessions/${id}/items/${itemId}/rerun`, { method: "POST" }),
  evalAnnotate: (id: number, itemId: number, body: EvalAnnotation) =>
    call<EvalSession>(`/evaluation/sessions/${id}/items/${itemId}/annotation`, { ...json(body), method: "PUT" }),
  evalGenerate: (id: number, mode: "diagnostic" | "formal", includePersonalization: boolean) =>
    call<EvalReport>(`/evaluation/sessions/${id}/reports`, json({ mode, include_personalization: includePersonalization })),
  evalFileUrl: (reportId: number, name: string) => mediaUrl(`/api/evaluation/reports/${reportId}/files/${name}`),
  fileUrl: (sourceId: number) => mediaUrl(`/api/sources/${sourceId}/file`),
  imageUrl: (unitId: number) => mediaUrl(`/api/units/${unitId}/image`),
  unit: (unitId: number, courseId?: number) => call<Citation>(`/units/${unitId}${courseId ? `?course_id=${courseId}` : ""}`),
  agentStoryboard: (courseId: number, body: AgentStoryboardRequest) =>
    call<AgentStoryboard>(`/courses/${courseId}/agent/storyboard`, json(body)),
  agentFastQA: (courseId: number, body: AgentFastQARequest) =>
    call<AgentFastQAResponse>(`/courses/${courseId}/agent/fast-qa`, json(body)),
};
