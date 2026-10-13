"""Deterministic stand-ins for the model backends, so the whole pipeline runs without GPUs or weights.

They are lexical on purpose: a hashed bag-of-words embedder, an overlap reranker and a rule-based
chat model that reads the same prompt sections the real models see. What they prove is the plumbing
(ids, citations, persistence, fail-closed rules), not answer quality.
"""

import base64
import hashlib
import io
import json
import math
import re
import struct
import zipfile
import zlib
from pathlib import Path
from typing import get_args

import pymupdf

from app.ingest.media import ConversionError, Media, MediaError, MediaInfo, Transcript, Word
from app.llm import EMBED_DIM, ChatReply
from app.mathcheck import MathUnavailable
from app.models import SectionType
from app.structured import HINT_MARK

STOP = {"a", "an", "the", "is", "are", "was", "of", "to", "in", "on", "and", "or", "for", "what", "how", "does", "do", "why", "which", "who", "this", "that", "it", "its", "with", "by", "as", "at", "be", "from", "can", "you", "me", "my", "i", "about", "between", "explain", "define", "mean", "means"}


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class FakeEmbedder:
    def __init__(self, delay=None):
        self.calls = 0
        self.texts_seen = 0
        self.delay = delay            # optional callable run before each batch (slow or fail ingestion)

    def embed(self, texts):
        self.calls += 1
        self.texts_seen += len(texts)
        if self.delay:
            self.delay()
        out = []
        for t in texts:
            v = [0.0] * EMBED_DIM
            for w in words(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % EMBED_DIM] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FakeMath:
    """Stands in for KaTeX: a formula is invalid when its braces do not balance, it uses `\\notacommand` or it still
    carries a `$` delimiter. `unavailable` plays a server without node."""

    def __init__(self):
        self.calls: list[list[tuple[str, bool]]] = []
        self.unavailable = False

    def errors(self, items):
        self.calls.append(list(items))
        if self.unavailable:
            raise MathUnavailable("node is not installed")
        return [None if latex.count("{") == latex.count("}") and "\\notacommand" not in latex and "$" not in latex
                else f"KaTeX parse error in: {latex}" for latex, _ in items]


class FakeReranker:
    def score(self, query, texts):
        q = words(query)
        if not q:
            return [0.0] * len(texts)
        out = []
        for t in texts:
            tw = words(t)
            out.append(sum(min(tw.count(w), 3) / 3 for w in set(q)) / len(set(q)))
        return out


_WORDS = ("amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp", "lagoon",
          "marble", "nectar", "onyx", "prairie", "quartz", "raven", "saffron", "tundra", "umber", "velvet", "willow", "yarrow")


class FakeChat:
    """Answers DraftAnswer, ClaimVerdicts and SufficiencyCheck prompts, and the taxonomy prompts.
    Hooks let a test misbehave.

    Taxonomy behaviour is driven by two tables the test sets:
      terms          [{"name", "definition", "forms": [surface forms that occur in unit text]}]
      prereq_truth   [(prerequisite name, dependent name)]: what the "model" believes
    """

    def __init__(self):
        self.terms: list[dict] = []
        self.prereq_truth: list[tuple[str, str]] = []
        self.topic_size = 3
        self.extract_hook = None      # (text, modality, default) -> concepts list
        self.canon_hook = None        # (members, default) -> dict
        self.topics_hook = None       # (concepts, default) -> topics list
        self.propose_hook = None      # (topic names, earlier names, default) -> items list
        self.edge_hook = None         # (candidates, default verdicts) -> verdicts list
        self.calls: list[dict] = []
        self.answer_hook = None       # (question, passages: dict[id, text], default_claims) -> claims list
        self.verdict_hook = None      # (claims: list[dict], default_verdicts) -> verdicts list
        self.sufficient_hook = None
        self.class_hook = None        # (question, default dict) -> QueryClass dict
        self.fact_hook = None         # (claims: list[(idx, text)], default verdicts) -> FactVerdicts verdicts list
        self.relevance_hook = None    # (default verdicts) -> verdicts list
        self.raw_hook = None          # (schema_name) -> raw text or None
        self.question_hook = None     # (qtype, difficulty, variant, default dict) -> GeneratedQuestion dict
        self.vlm_hook = None          # (image bytes, context, default description) -> description
        self.images: list[bytes] = []  # every image the VLM was sent, in order
        self.blind_hook = None        # (question text, default dict) -> BlindAnswer dict
        self.marks_hook = None        # (points, answer, default hits) -> hits
        self.pick_hook = None         # (misconceptions: list[(id, text)], answer, default) -> dict
        self.translate_hook = None    # (claims: list[(idx, text)], default claims) -> claims list
        self.lesson_hook = None       # (question, passages, figures: dict[id, block text], lesson dict) -> DraftLesson dict
        self.repair_hook = None       # (claims: list[(idx, text)], default parts) -> RepairedLesson parts list
        self.math_hook = None         # (latex, error) -> repaired latex
        self._messages: list[dict] = []

    @staticmethod
    def schema_name(response_format, user: str) -> str:
        """Strict mode names the schema in response_format; JSON mode puts `Schema (Name): {...}` in the prompt."""
        if response_format["type"] == "json_schema":
            return response_format["json_schema"]["name"]
        return re.search(r"Schema \((\w+)\): ", user).group(1)

    def chat(self, *, model, messages, response_format, temperature, seed):
        user = messages[-1]["content"]
        if isinstance(user, list):          # multimodal message: text part + image parts
            self._image = next(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]) for p in user if p["type"] == "image_url")
            self.images.append(self._image)
            user = "".join(p["text"] for p in user if p["type"] == "text")
        name = self.schema_name(response_format, user)
        user = user.split(HINT_MARK)[0]      # the fake reads the prompt sections, not the schema appendix
        self.calls.append({"model": model, "schema": name, "user": user})
        self._messages = messages
        if self.raw_hook and (raw := self.raw_hook(name)) is not None:
            return ChatReply(raw, 10, 10)
        return ChatReply(json.dumps(getattr(self, f"_{name}")(user)), 10, 10)

    @staticmethod
    def _passages(text):
        return {int(i): t.strip() for i, t in re.findall(r"\[U(\d+)\] (.*?)(?=\n\n\[U|\n\nQuestion:|\Z)", text, re.S)}

    def _SufficiencyCheck(self, user):
        q = re.search(r"Question: (.*?)\n\nPassages:", user, re.S).group(1)
        text = " ".join(self._passages(user).values())
        ok = bool(words(q)) and all(w in words(text) for w in words(q))
        if self.sufficient_hook:
            ok = self.sufficient_hook(q, ok)
        return {"sufficient": ok}

    def _QueryClass(self, user):
        q = re.search(r"Question: (.*?)\n\nPassages:", user, re.S).group(1)
        qw, text = words(q), words(" ".join(self._passages(user).values()))
        hits = sum(w in text for w in qw)
        out = {"coverage": "full" if qw and hits == len(qw) else "brief" if hits * 2 >= len(qw) > 0 else "none",
               "related": any(w in words(user.split("\n\nQuestion:")[0]) for w in qw)}
        return self.class_hook(q, out) if self.class_hook else out

    def _DraftAnswer(self, user):
        q = re.search(r"Question: (.*)\Z", user, re.S).group(1).strip()
        passages = self._passages(user.split("Passages:", 1)[1])
        qw = set(words(q))
        claims = []
        for uid, text in passages.items():       # best passage first (the prompt lists them by rank)
            best = max(re.split(r"(?<=[.!?])\s+", text), key=lambda s: len(qw & set(words(s))))
            if qw & set(words(best)):
                claims.append({"text": best, "citation_ids": [uid], "kind": "source"})
            break
        if not passages:                         # tutor prompt for a course_related question: general knowledge only
            claims = [{"text": f"General knowledge about: {q}", "citation_ids": [], "kind": "outside", "section": ""}]
        if self.answer_hook:
            claims = self.answer_hook(q, passages, claims)
        return {"claims": claims}

    def _DraftLesson(self, user):
        """The tutor lesson: the claims `_DraftAnswer` would write (so `answer_hook` applies), each in the part its
        `section` names (any other value: direct_answer). `lesson_hook` adds equations and walkthroughs."""
        lesson: dict = {}
        for c in self._DraftAnswer(user)["claims"]:
            part = c.get("section") if c.get("section") in get_args(SectionType) else "direct_answer"
            lesson.setdefault(part, []).append({k: c[k] for k in ("text", "citation_ids", "kind")})
        if self.lesson_hook:
            figures = dict(re.findall(r"^\[F(\d+)\] (.*?)(?=\n\n\[F|\Z)", user.split("Figures:\n", 1)[1].split("\n\nPassages:")[0], re.S | re.M))
            lesson = self.lesson_hook(re.search(r"Question: (.*)\Z", user, re.S).group(1).strip(),
                                      self._passages(user.split("Passages:", 1)[1]), {int(i): t for i, t in figures.items()}, lesson)
        return lesson

    def _RepairedLesson(self, user):
        """Post-verification repair: the fake leaves every accepted claim as written unless a test says otherwise."""
        claims = [(int(i), t) for i, t in re.findall(r"^\[(\d+)\] (.*)$", user, re.M)]
        out = [{"idx": i, "text": t} for i, t in claims]
        return {"parts": self.repair_hook(claims, out) if self.repair_hook else out}

    def _RepairedMath(self, user):
        """Equation repair: the fake returns the formula unchanged (so it stays invalid) unless a test says otherwise."""
        latex, error = re.search(r"^LaTeX: (.*)$", user, re.M).group(1), re.search(r"^Parser error: (.*)$", user, re.M).group(1)
        return {"latex": self.math_hook(latex, error) if self.math_hook else latex}

    def _ClaimVerdicts(self, user):
        verdicts, claims = [], []
        for block in re.split(r"\n\n(?=Claim idx )", user.strip()):
            m = re.match(r"Claim idx (\d+): (.*?)\nPassages cited by claim \d+:\n(.*)\Z", block, re.S)
            idx, text, rest = int(m.group(1)), m.group(2), m.group(3)
            ps = {int(i): t for i, t in re.findall(r"\[U(\d+)\] (.*?)(?=\n\[U|\Z)", rest, re.S)}
            ok = all(w in words(" ".join(ps.values())) for w in words(text))
            claims.append({"idx": idx, "text": text, "cited": list(ps)})
            verdicts.append({"idx": idx, "verdict": "supported" if ok else "unsupported",
                             "supporting_unit_ids": list(ps) if ok else []})
        return {"verdicts": self.verdict_hook(claims, verdicts) if self.verdict_hook else verdicts}

    def _FactVerdicts(self, user):
        """General-knowledge check: the fake confirms everything unless a test says otherwise."""
        claims = [(int(i), t) for i, t in re.findall(r"^Claim idx (\d+): (.*?)(?=\n\nClaim idx \d+: |\Z)",
                                                     user.split("Statements:\n", 1)[1], re.S | re.M)]
        out = [{"idx": i, "verdict": "supported"} for i, _ in claims]
        return {"verdicts": self.fact_hook(claims, out) if self.fact_hook else out}

    def _TranslatedClaims(self, user):
        items = [(int(i), t) for i, t in re.findall(r"^\[(\d+)\] (.*)$", user, re.M)]
        out = [{"idx": i, "text": "हिंदी: " + t} for i, t in items]
        if self.translate_hook:
            out = self.translate_hook(items, out)
        return {"claims": out}

    def _RelevanceVerdicts(self, user):
        out = []
        for block in re.split(r"\n\n(?=Item idx )", user.strip()):
            m = re.match(r"Item idx (\d+):\nQuestion: (.*?)\nText: (.*)\Z", block, re.S)
            q, t = set(words(m.group(2))), set(words(m.group(3)))
            out.append({"idx": int(m.group(1)), "relevant": bool(q) and len(q & t) / len(q) >= 0.5})
        return {"verdicts": self.relevance_hook(out) if self.relevance_hook else out}

    # --- taxonomy prompts ---------------------------------------------------------------------
    def _UnitConcepts(self, user):
        modality = re.search(r"Unit modality: (\S+)", user).group(1)
        text = user.split("Passage:\n", 1)[1]
        found = []
        if "Contents." not in text:
            for t in self.terms:
                hits = [(m.start(), f) for f in t.get("forms", [t["name"]])
                        if (m := re.search(rf"(?<!\w){re.escape(f)}(?!\w)", text, re.I))]
                if not hits:
                    continue
                pos, form = min(hits)
                body = re.sub(r"^\d+\. ", "", text)
                if modality == "figure":
                    role = "figure"
                elif body.lower().startswith(form.lower()):
                    role = "definition"
                elif "?" in text:
                    role = "example"
                elif pos >= 0 and any(k in text for k in ("=", "update")):
                    role = "derivation"
                else:
                    role = "mention"
                found.append((pos, {"name": form, "definition": t["definition"], "role": role}))
        concepts = [c for _, c in sorted(found, key=lambda x: x[0])][:5]
        if self.extract_hook:
            concepts = self.extract_hook(text, modality, concepts)
        return {"concepts": concepts}

    def _CanonicalConcept(self, user):
        members = re.findall(r"^- (.*?): (.*)$", user.split("Names:\n", 1)[1], re.M)
        name, definition = max(members, key=lambda m: len(m[0]))
        out = {"name": name, "definition": definition}
        return self.canon_hook(members, out) if self.canon_hook else out

    def _TopicGroups(self, user):
        rows = re.findall(r"^(\d+)\. (.*?): (.*)$", user.split("first appearance in the course):\n", 1)[1], re.M)
        topics = []
        for i in range(0, len(rows), self.topic_size):
            chunk = rows[i:i + self.topic_size]
            topics.append({"name": f"Topic {i // self.topic_size + 1}", "definition": f"Covers {chunk[0][1]}.",
                           "concepts": [c[1] for c in chunk]})
        return {"topics": self.topics_hook(rows, topics) if self.topics_hook else topics}

    def _PrereqProposals(self, user):
        topic, earlier = user.split("Concepts from earlier topics:\n")
        topic_names = re.findall(r"^\d+\. (.*?): ", topic.split("Topic concepts:\n", 1)[1], re.M)
        earlier_names = [n for n in earlier.strip().splitlines() if n != "(none)"]
        known = set(topic_names) | set(earlier_names)
        items = [{"prerequisite": p, "dependent": d, "reason": "course order"} for p, d in self.prereq_truth
                 if p in known and d in known and (p in topic_names or d in topic_names)]
        return {"items": self.propose_hook(topic_names, earlier_names, items) if self.propose_hook else items}

    def _EdgeVerdicts(self, user):
        cands, verdicts = [], []
        for block in re.split(r"\n\n(?=Candidate idx )", user.strip()):
            m = re.match(r"Candidate idx (\d+):\nA: (.*?): (.*)\nB: (.*?): (.*)\nEvidence passages:\n(.*)\Z", block, re.S)
            idx, a, b, ev = int(m.group(1)), m.group(2), m.group(4), [int(i) for i in re.findall(r"\[U(\d+)\]", m.group(6))]
            cands.append({"idx": idx, "a": a, "b": b, "evidence": ev})
            if (a, b) in self.prereq_truth:
                rel, conf = "a_prereq_of_b", 0.9
            elif (b, a) in self.prereq_truth:
                rel, conf = "b_prereq_of_a", 0.9
            else:
                rel, conf = "none", 0.2
            verdicts.append({"idx": idx, "relation": rel, "confidence": conf,
                             "evidence_unit_ids": ev[:1] if rel != "none" else [], "reason": "fake"})
        return {"verdicts": self.edge_hook(cands, verdicts) if self.edge_hook else verdicts}


    # --- figures (slice 4) ------------------------------------------------------------------------
    def _FigureDescription(self, user):
        context = re.search(r"Image context: (.*)", user).group(1)
        out = f"Illustration of {context}."
        return {"description": self.vlm_hook(self._image, context, out) if self.vlm_hook else out}

    # --- assessment prompts (slice 3) ------------------------------------------------------------
    def _GeneratedQuestion(self, user):
        system = self._messages[0]["content"]
        qtype = re.search(r"Question type: (\w+)\.", system).group(1)
        difficulty = re.search(r"Difficulty: (\w+)", system).group(1)
        variant = int(re.search(r"Variant number: (\d+)", system).group(1))
        concept = re.search(r"^Concept: (.*)$", user, re.M).group(1)
        body = user.split("Passages:\n", 1)[1].split("\n\nExisting stems:", 1)[0]
        passages = {int(i): re.sub(r"^Source: [^\n]*\n", "", t.strip())
                    for i, t in re.findall(r"\[U(\d+)\] (.*?)(?=\n\n\[U|\Z)", body, re.S)}
        sentences = [(uid, s) for uid, t in passages.items() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
        uid, sent = sentences[variant % len(sentences)]
        tag = f"(v{variant}, {difficulty})"
        focus = " ".join(_WORDS[(variant * 3 + k) % len(_WORDS)] for k in range(3))   # distinct wording per variant: not near-duplicates
        if qtype == "mcq":
            q = {"type": "mcq", "stem": f"Which statement about {concept} is correct? {focus} {tag}",
                 "options": [{"text": f"{sent} Note {variant}", "correct": True, "misconception": None}] + [
                     {"text": f"Nothing of this is covered anywhere {variant}{chr(97 + i)}", "correct": False,
                      "misconception": f"Confuses {concept} with something else ({chr(97 + i)})"} for i in range(3)],
                 "rubric": None, "numeric": None}
            q["source_unit_ids"] = [uid]
        elif qtype == "msq":
            picks = [sentences[(variant + k) % len(sentences)] for k in range(2)]
            q = {"type": "msq", "stem": f"Which statements about {concept} are correct? Select all that apply. {focus} {tag}",
                 "options": [{"text": f"{p} Note {variant}{k}", "correct": True, "misconception": None}
                             for k, (_, p) in enumerate(picks)] + [
                     {"text": f"Nothing of this is covered anywhere {variant}{chr(97 + i)}", "correct": False,
                      "misconception": f"Confuses {concept} with something else ({chr(97 + i)})"} for i in range(2)],
                 "rubric": None, "numeric": None, "source_unit_ids": sorted({u for u, _ in picks})}
        elif qtype == "short":
            picks = [sentences[(variant + k) % len(sentences)] for k in range(2)]
            rubric = [{"point": p + (f" (point {variant})" if k == 0 else ""), "unit_id": u} for k, (u, p) in enumerate(picks)]
            q = {"type": "short", "stem": f"Explain {concept}: {focus} {tag}", "options": None, "rubric": rubric, "numeric": None,
                 "source_unit_ids": sorted({u for u, _ in picks})}
        else:
            q = {"type": "numeric", "stem": f"Compute {{a}} times {{b}} for {concept} {tag}.", "options": None,
                 "rubric": None, "source_unit_ids": [uid],
                 "numeric": {"params": {"a": [1, 9, 1], "b": [1, 9, 1]},
                             "solver": f"def solve(**p):\n    return p['a'] * p['b'] + {variant}", "tolerance": 0.01}}
        q.update(explanation=f"Because: {sent}", difficulty=difficulty)
        return self.question_hook(qtype, difficulty, variant, q) if self.question_hook else q

    def _BlindAnswer(self, user):
        question = re.search(r"Question: (.*?)\n\nOptions:", user, re.S).group(1)
        options = re.search(r"Options:\n(.*?)\n\nPassages:", user, re.S).group(1)
        passages = user.split("Passages:\n", 1)[1]
        pw = set(words(passages))
        fmt = re.search(r"^Answer format: (\w+)$", user, re.M)
        if fmt and fmt.group(1) == "multiple":
            lines = [ln for ln in options.splitlines() if ln.strip()]
            # an option is "stated in the passages" when most of its words are there
            share = [len(set(words(ln[3:])) & pw) / max(1, len(set(words(ln[3:])))) for ln in lines]
            picked = [chr(65 + i) for i, sh in enumerate(share) if sh >= 0.5]
            out = {"answer": ", ".join(picked), "answerable": bool(picked)}
        elif options.strip() != "(none)":
            lines = [ln for ln in options.splitlines() if ln.strip()]
            scores = [len(set(words(ln[3:])) & pw) for ln in lines]
            best = max(range(len(lines)), key=lambda i: (scores[i], -i))
            out = {"answer": chr(65 + best), "answerable": scores[best] > 0}
        elif (m := re.search(r"Compute (\S+) times (\S+) for .*\(v(\d+)", question)):
            out = {"answer": f"{float(m.group(1)) * float(m.group(2)) + int(m.group(3)):g}", "answerable": True}
        else:
            out = {"answer": " ".join(re.sub(r"\[U\d+\] ", "", passages).split())[:600], "answerable": bool(pw)}
        return self.blind_hook(question, out) if self.blind_hook else out

    def _KeyPointMarks(self, user):
        points = re.findall(r"^\d+\. (.*)$", user.split("Key points:\n", 1)[1].split("\n\nStudent answer:", 1)[0], re.M)
        answer = set(words(user.split("Student answer:\n", 1)[1]))
        hits = [bool(words(p)) and len(set(words(p)) & answer) / len(set(words(p))) >= 0.6 for p in points]
        return {"hits": self.marks_hook(points, answer, hits) if self.marks_hook else hits}

    def _MisconceptionPick(self, user):
        listed = [(int(i), t) for i, t in re.findall(r"^(\d+): (.*)$", user.split("Known misconceptions:\n", 1)[1]
                                                     .split("\n\nStudent answer:", 1)[0], re.M)]
        answer = set(words(user.split("Student answer:\n", 1)[1]))
        pick = next((i for i, t in listed if words(t) and len(set(words(t)) & answer) / len(set(words(t))) >= 0.5), None)
        out = {"misconception_id": pick}
        return self.pick_hook(listed, answer, out) if self.pick_hook else out


# --- media fakes (slice 4) ----------------------------------------------------------------------------

def png(seed: int, size: int = 8) -> bytes:
    """A tiny valid PNG whose pixels depend on `seed`: stands in for a video frame."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    rows = b"".join(b"\x00" + bytes((seed * 7 + x * 3 + y) % 256 for x in range(size) for _ in range(3)) for y in range(size))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def make_pptx(slides: list[list[str]], *, extra: dict[str, bytes] | None = None) -> bytes:
    """A minimal valid OOXML presentation: one slide part per list of text lines."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("ppt/presentation.xml", "<p:presentation/>")
        for i, lines in enumerate(slides, 1):
            body = "".join(f"<a:p><a:t>{t}</a:t></a:p>" for t in lines)
            z.writestr(f"ppt/slides/slide{i}.xml", f"<p:sld>{body}</p:sld>")
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


DIAGRAM = "[diagram]"


class FakeConverter:
    """PPTX -> PDF with PyMuPDF: one page per slide part, its text in a box. A line `[diagram]` draws a vector
    figure (box plus arrows) instead of text."""

    def __init__(self):
        self.calls = 0
        self.fail: str | None = None       # message to raise ConversionError with
        self.garbage = False               # write a file that is not a PDF

    def to_pdf(self, src: Path, out: Path) -> None:
        self.calls += 1
        if self.fail:
            out.write_bytes(b"%PDF-partial")      # a half-written output must not survive
            raise ConversionError(self.fail)
        if self.garbage:
            out.write_bytes(b"not a pdf at all")
            return
        with zipfile.ZipFile(src) as z:
            names = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                           key=lambda n: int(re.findall(r"\d+", n)[0]))
            slides = [re.findall(r"<a:t>(.*?)</a:t>", z.read(n).decode()) for n in names]
        doc = pymupdf.open()
        for lines in slides:
            page = doc.new_page(width=720, height=405)
            y = 30
            for line in lines:
                if line == DIAGRAM:
                    shape = page.new_shape()
                    shape.draw_rect(pymupdf.Rect(120, 140, 360, 330))
                    shape.draw_line((360, 235), (520, 235))
                    shape.draw_rect(pymupdf.Rect(520, 190, 660, 280))
                    shape.finish(color=(0, 0, 0), width=2)
                    shape.commit()
                elif line.startswith("[table] "):          # "a|b;c|d": a ruled grid with one text cell per entry
                    rows = [r.split("|") for r in line[8:].split(";")]
                    x0, y0, cw, ch = 60, 120, 140, 40
                    shape = page.new_shape()
                    for i, row in enumerate(rows):
                        for j, cell in enumerate(row):
                            r = pymupdf.Rect(x0 + j * cw, y0 + i * ch, x0 + (j + 1) * cw, y0 + (i + 1) * ch)
                            shape.draw_rect(r)
                            page.insert_textbox(pymupdf.Rect(r.x0 + 6, r.y0 + 8, r.x1 - 2, r.y1), cell, fontsize=14, fontname="helv")
                    shape.finish(color=(0, 0, 0), width=1)
                    shape.commit()
                elif line.startswith("[dense] "):         # a text-only slide: words fill almost the whole page
                    assert page.insert_textbox(pymupdf.Rect(5, 5, 715, 400), line[8:], fontsize=14, fontname="helv") > 0
                else:
                    page.insert_textbox(pymupdf.Rect(40, y, 680, y + 40), line, fontsize=16, fontname="helv")
                    y += 44
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(doc.tobytes())


MP4_HEAD = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"
EBML_HEAD = b"\x1a\x45\xdf\xa3" + b"\x00" * 8            # webm / mkv


def make_video(script: dict | None = None, *, head: bytes = MP4_HEAD, raw: bytes | None = None) -> bytes:
    """A file with a real container signature and a JSON 'script' the fake media tools read back:
    {duration, words: [[start, end, text]], cuts: [seconds], video: bool, audio: bool}."""
    return head + (raw if raw is not None else json.dumps(script or {"duration": 10, "words": [], "cuts": []}).encode())


def _script(path: Path) -> dict:
    raw = path.read_bytes()
    try:
        return json.loads(raw[raw.index(b"{"):])          # whatever container head precedes the script
    except ValueError as e:                               # no "{" (index) or broken JSON
        raise MediaError("corrupt media") from e


class FakeProber:
    def __init__(self):
        self.calls = 0

    def probe(self, path: Path) -> MediaInfo:
        self.calls += 1
        sc = _script(path)
        return MediaInfo(float(sc["duration"]), bool(sc.get("video", True)), bool(sc.get("audio", True)))


class FakeTranscriber:
    def __init__(self):
        self.calls = 0
        self.hook = None                   # optional callable run before transcribing (raise, stall, ...)

    def transcribe(self, path: Path) -> Transcript:
        self.calls += 1
        if self.hook:
            self.hook()
        return Transcript([Word(float(a), float(b), t) for a, b, t in _script(path)["words"]], "en")


class FakeScenes:
    def __init__(self):
        self.calls = 0

    def cuts(self, path: Path) -> list[float]:
        self.calls += 1
        return [float(c) for c in _script(path)["cuts"]]


class FakeFrames:
    def __init__(self):
        self.calls: list[float] = []

    def frame(self, path: Path, t: float) -> bytes:
        self.calls.append(t)
        return png(int(t * 10))


def fake_media() -> Media:
    return Media(FakeConverter(), FakeProber(), FakeTranscriber(), FakeScenes(), FakeFrames())


def make_pdf(pages: list[tuple[str, bool]]) -> bytes:
    """A4 pages: (text, has_diagram). The diagram is vector art (boxes and arrows) with no text, so nothing in the
    page text describes it: only a VLM description can make it findable."""
    doc = pymupdf.open()
    for text, diagram in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 523, 300), text, fontsize=11, fontname="helv")
        if diagram:
            shape = page.new_shape()
            shape.draw_rect(pymupdf.Rect(122, 430, 260, 590))
            shape.draw_line((260, 510), (360, 510))
            shape.draw_rect(pymupdf.Rect(360, 430, 503, 590))
            shape.finish(color=(0, 0, 0), width=2)
            shape.commit()
    return doc.tobytes()
