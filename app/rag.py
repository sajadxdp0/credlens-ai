"""Policy copilot retrieval (hybrid TF-IDF + BM25) + optional LLM synthesis.

Retrieval runs entirely on-box over the lender's credit policy markdown —
no embeddings service, no key, reproducible in tests. Two rankers are fused:
TF-IDF cosine (semantic-ish term weighting) and BM25 (exact-term discipline
that shines on policy numerics like "43%" and "0.25"). Their normalised
scores are blended 55/45. If an LLM is configured it only *phrases* the
retrieved passages; it never sees raw applicant data, and any failure
falls back to a deterministic extractive answer with citations.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .llm import OpenAICompatibleClient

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
    """Split markdown into one chunk per heading, flushing on every #/##."""
    text = Path(policy_path).read_text(encoding="utf-8")
    chunks: list[dict] = []
    title, buf = "Credit Policy", []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if len(body) > 40:
            chunks.append({"title": title, "text": body})

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            title, buf = line[3:].strip(), []
        elif line.startswith("# "):
            flush()
            title, buf = line[2:].strip(), []
        else:
            buf.append(line)
    flush()
    return chunks


STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "is",
    "are",
    "be",
    "for",
    "on",
    "with",
    "what",
    "when",
    "why",
    "how",
    "should",
    "we",
    "our",
    "their",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[.%][a-z0-9]+)?", text.lower()) if t not in STOPWORDS]


class PolicyRetriever:
    TFIDF_WEIGHT, BM25_WEIGHT = 0.55, 0.45

    def __init__(self, policy_path: str | Path):
        self.chunks = load_chunks(policy_path)
        if not self.chunks:
            raise ValueError(f"No policy sections (>40 chars) found in {policy_path}")
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])
        # BM25 index (implemented directly — no extra dependency). Term
        # frequencies are precomputed once here, not rebuilt per query.
        self._doc_tf: list[Counter] = []
        self._doc_len: list[int] = []
        dfreq: Counter = Counter()
        for chunk in self.chunks:
            tokens = _tokenize(f"{chunk['title']} {chunk['text']}")
            counts = Counter(tokens)
            self._doc_tf.append(counts)
            self._doc_len.append(len(tokens))
            dfreq.update(counts.keys())
        self._avgdl = sum(self._doc_len) / len(self._doc_len) or 1.0
        n_docs = len(self.chunks)
        self._idf = {t: math.log(1 + (n_docs - df + 0.5) / (df + 0.5)) for t, df in dfreq.items()}

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores = []
        # De-duplicate query terms: synonym expansion must not double-count.
        unique_tokens = list(dict.fromkeys(query_tokens))
        for tf, dl in zip(self._doc_tf, self._doc_len, strict=True):
            denom_norm = k1 * (1 - b + b * (dl or 1) / self._avgdl)
            total = 0.0
            for tok in unique_tokens:
                freq = tf.get(tok)
                if freq:
                    total += self._idf.get(tok, 0.0) * (freq * (k1 + 1)) / (freq + denom_norm)
            scores.append(total)
        return scores

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        expanded = question.lower()
        for key, terms in SYNONYMS.items():
            if key in expanded:
                expanded += " " + terms
        q = self.vectorizer.transform([expanded])
        tfidf_sims = cosine_similarity(q, self.matrix)[0]
        bm25_raw = self._bm25_scores(_tokenize(expanded))
        lo, hi = min(bm25_raw), max(bm25_raw)
        bm25_norm = [(s - lo) / (hi - lo) if hi > lo else 0.0 for s in bm25_raw]
        combined = [
            self.TFIDF_WEIGHT * float(t) + self.BM25_WEIGHT * float(bm)
            for t, bm in zip(tfidf_sims, bm25_norm, strict=True)
        ]
        order = sorted(range(len(combined)), key=lambda i: combined[i], reverse=True)[:top_k]
        return [
            {
                "title": self.chunks[i]["title"],
                "passage": self._trim(self.chunks[i]["text"]),
                "score": round(float(combined[i]), 4),
                "tfidf_score": round(float(tfidf_sims[i]), 4),
                "bm25_score": round(float(bm25_norm[i]), 4),
            }
            for i in order
            if combined[i] > 0
        ]

    @staticmethod
    def _trim(text: str, limit: int = 520) -> str:
        clean = re.sub(r"\s+", " ", text).strip()
        return clean if len(clean) <= limit else clean[:limit].rsplit(" ", 1)[0] + "…"

    def answer(self, question: str, settings=None, hits: list[dict] | None = None) -> dict:
        if hits is None:
            hits = self.search(question)
        # Only a real JSON-capable endpoint gets a synthesis call here; the
        # "fake" provider is an agent-test double and must not trigger HTTP.
        llm_usable = (
            settings is not None
            and getattr(settings, "ai_provider", "") == "openai-compatible"
            and bool(getattr(settings, "ai_api_key", ""))
        )
        if llm_usable:
            try:
                return {
                    "answer": self._llm_answer(question, hits, settings),
                    "sources": hits,
                    "synthesis": "llm",
                }
            except Exception:
                pass  # fall through to extractive answer — never fail the user
        if not hits:
            return {
                "answer": "The credit policy does not cover that directly. Ask about eligibility, "
                "debt-to-income, credit score, verification, pricing, or decline reasons.",
                "sources": [],
                "synthesis": "extractive",
            }
        lead = hits[0]
        answer = f'Per the policy section "{lead["title"]}": {lead["passage"]}'
        if len(hits) > 1:
            answer += f' See also "{hits[1]["title"]}".'
        return {"answer": answer, "sources": hits, "synthesis": "extractive"}

    @staticmethod
    def _llm_answer(question: str, hits: list[dict], settings) -> str:
        context = "\n\n".join(f"[{h['title']}] {h['passage']}" for h in hits)
        return OpenAICompatibleClient(settings).complete_text(
            "Answer the officer's question using ONLY the provided policy passages; "
            "cite the section titles you used.",
            f"Question: {question}\n\nPassages:\n{context}",
        )
