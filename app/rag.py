"""Policy copilot retrieval (local TF-IDF) + optional LLM synthesis.

Retrieval runs entirely on-box with sklearn TF-IDF over the lender's credit
policy markdown — no embeddings service, no key, reproducible in tests.
If an OpenAI-compatible LLM is configured it only *phrases* the retrieved
passages; it never sees raw applicant data, and any failure falls back to a
deterministic extractive answer with citations.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SYNONYMS = {
    "dti": "debt-to-income ratio debts income",
    "affordability": "debt-to-income income expenses repayment capacity",
    "decline": "adverse action reasons decline notify applicant",
    "credit score": "credit bureau score bands eligibility",
    "verify": "verification income documents channel broker",
    "price": "interest rate pricing risk-based premium",
    "late": "delinquency payment history adverse",
}


def load_chunks(policy_path: str | Path) -> list[dict]:
    text = Path(policy_path).read_text(encoding="utf-8")
    chunks, title, buf = [], "Credit Policy", []
    for line in text.splitlines():
        if line.startswith("## "):
            if buf:
                chunks.append({"title": title, "text": "\n".join(buf).strip()})
            title, buf = line[3:].strip(), []
        elif line.startswith("# "):
            title = line[2:].strip()
        else:
            buf.append(line)
    if buf:
        chunks.append({"title": title, "text": "\n".join(buf).strip()})
    return [c for c in chunks if len(c["text"]) > 40]


class PolicyRetriever:
    def __init__(self, policy_path: str | Path):
        self.chunks = load_chunks(policy_path)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        expanded = question.lower()
        for key, terms in SYNONYMS.items():
            if key in expanded:
                expanded += " " + terms
        q = self.vectorizer.transform([expanded])
        sims = cosine_similarity(q, self.matrix)[0]
        order = sims.argsort()[::-1][:top_k]
        return [
            {"title": self.chunks[i]["title"], "passage": self._trim(self.chunks[i]["text"]),
             "score": round(float(sims[i]), 4)}
            for i in order if sims[i] > 0
        ]

    @staticmethod
    def _trim(text: str, limit: int = 520) -> str:
        clean = re.sub(r"\s+", " ", text).strip()
        return clean if len(clean) <= limit else clean[:limit].rsplit(" ", 1)[0] + "…"

    def answer(self, question: str, settings=None) -> dict:
        hits = self.search(question)
        if settings is not None and getattr(settings, "llm_enabled", False):
            try:
                return {"answer": self._llm_answer(question, hits, settings), "sources": hits, "synthesis": "llm"}
            except Exception:
                pass  # fall through to extractive answer — never fail the user
        if not hits:
            return {"answer": "The credit policy does not cover that directly. Ask about eligibility, "
                              "debt-to-income, credit score, verification, pricing, or decline reasons.",
                    "sources": [], "synthesis": "extractive"}
        lead = hits[0]
        answer = f"Per the policy section \"{lead['title']}\": {lead['passage']}"
        if len(hits) > 1:
            answer += f" See also \"{hits[1]['title']}\"."
        return {"answer": answer, "sources": hits, "synthesis": "extractive"}

    @staticmethod
    def _llm_answer(question: str, hits: list[dict], settings) -> str:
        context = "\n\n".join(f"[{h['title']}] {h['passage']}" for h in hits)
        body = json.dumps({
            "model": settings.ai_model,
            "messages": [{"role": "user", "content":
                          f"Answer using ONLY these policy passages; cite section titles. "
                          f"Question: {question}\n\nPassages:\n{context}"}],
        }).encode()
        req = urllib.request.Request(
            settings.ai_base_url.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {settings.ai_api_key}"})
        with urllib.request.urlopen(req, timeout=45) as resp:  # noqa: S310 operator-configured URL
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]
