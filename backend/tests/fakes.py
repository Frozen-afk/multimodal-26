"""Deterministic stand-ins for the model backends, so the whole pipeline runs without GPUs or weights.

They are lexical on purpose: a hashed bag-of-words embedder, an overlap reranker and a rule-based
chat model that reads the same prompt sections the real models see. What they prove is the plumbing
(ids, citations, persistence, fail-closed rules), not answer quality.
"""

import hashlib
import json
import math
import re

from app.llm import EMBED_DIM, ChatReply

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
        self.raw_hook = None          # (schema_name) -> raw text or None

    def chat(self, *, model, messages, response_format, temperature, seed):
        name = response_format["json_schema"]["name"]
        user = messages[-1]["content"]
        self.calls.append({"model": model, "schema": name, "user": user})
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
        if self.answer_hook:
            claims = self.answer_hook(q, passages, claims)
        return {"claims": claims}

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
