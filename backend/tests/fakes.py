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
    """Answers DraftAnswer, ClaimVerdicts and SufficiencyCheck prompts. Hooks let a test misbehave."""

    def __init__(self):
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
