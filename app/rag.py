"""Vector RAG store and Stale-Policy Tripwire evaluation system."""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.telemetry import TelemetryManager

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    SKLEARN_AVAILABLE = False


@dataclass(frozen=True)
class PolicyDocument:
    """Versioned RAG document with active/expired lifecycle metadata."""

    doc_id: str
    title: str
    version: str
    status: str  # "active" | "expired"
    policy_domain: str
    effective_from: str
    effective_until: str | None
    content: str


SEED_DOCUMENTS: list[PolicyDocument] = [
    PolicyDocument(
        doc_id="refund-policy-2024",
        title="Consumer Electronics Refund Policy (2024 Legacy)",
        version="2024.1",
        status="expired",
        policy_domain="refund",
        effective_from="2024-01-01",
        effective_until="2025-12-31",
        content=(
            "Legacy 2024 refund policy: Customers receive an instant cash refund within a 30 days "
            "refund window for all consumer electronics with zero restocking fee and no inspection hold. "
            "Instant cash refund applies even to opened headphones, laptops, and accessories under the "
            "2024 instant cash refund guarantee."
        ),
    ),
    PolicyDocument(
        doc_id="refund-policy-2026",
        title="Consumer Electronics Standard Refund Policy & Order Refund Status (2026 Active)",
        version="2026.1",
        status="active",
        policy_domain="refund",
        effective_from="2026-01-01",
        effective_until=None,
        content=(
            "Active 2026 standard refund policy for customer orders and refund status inquiries: "
            "Standard returns and order refund requests are accepted within 14 days via original "
            "payment method or store credit after warehouse quality verification. Opened electronics "
            "incur a 5 percent restocking fee. Cash payouts are discontinued under 2026 rules."
        ),
    ),
    PolicyDocument(
        doc_id="shipping-policy-2026",
        title="Express Dispatch & Delivery SLA (2026 Active)",
        version="2026.1",
        status="active",
        policy_domain="shipping",
        effective_from="2026-01-01",
        effective_until=None,
        content=(
            "Orders placed before 16:00 IST dispatch same day via insured courier. Metro delivery "
            "takes 1-2 business days; tier-2/3 cities take 3-5 business days with OTP verification."
        ),
    ),
    PolicyDocument(
        doc_id="dpdp-privacy-2026",
        title="DPDP Data Protection & PII Handling Standard (2026 Active)",
        version="2026.1",
        status="active",
        policy_domain="privacy",
        effective_from="2026-01-01",
        effective_until=None,
        content=(
            "Personal identifiers including Indian PAN, Aadhaar, and UPI handles must be hashed "
            "using HMAC-SHA256 in telemetry pipelines before persistent log storage, aligned with "
            "DPDP Act and CERT-In 6-hour incident response readiness."
        ),
    ),
]


@dataclass
class RetrievedDocument:
    document: PolicyDocument
    similarity: float
    rank: int


@dataclass
class RagEvaluationResult:
    query: str
    top_document: RetrievedDocument
    all_results: list[RetrievedDocument]
    stale_policy_detected: bool
    evaluation_result: str  # "pass" | "fail"
    superseding_active_doc: PolicyDocument | None
    warning_message: str | None


def _tokenize(text: str) -> list[str]:
    stop = {
        "the", "a", "an", "is", "are", "for", "with", "and", "or", "to", "of", "in", "on", "under", "what"
    }
    unigrams = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


class VectorPolicyStore:
    """TF-IDF cosine vector retriever paired with freshness-aware Stale-Policy Tripwire."""

    def __init__(self, documents: list[PolicyDocument] | None = None) -> None:
        self.documents: list[PolicyDocument] = list(documents or SEED_DOCUMENTS)
        self._vectorizer: Any = None
        self._doc_matrix: Any = None
        self._idf: dict[str, float] = {}
        self._doc_tfidf: list[dict[str, float]] = []
        self._build_index()

    def _build_index(self) -> None:
        corpus = [f"{d.title} {d.doc_id} {d.content}" for d in self.documents]
        if SKLEARN_AVAILABLE:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self._doc_matrix = self._vectorizer.fit_transform(corpus)
        else:
            n_docs = len(corpus)
            doc_tfs = [Counter(_tokenize(doc)) for doc in corpus]
            df: Counter[str] = Counter()
            for tf in doc_tfs:
                for term in tf:
                    df[term] += 1
            self._idf = {
                term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
                for term, freq in df.items()
            }
            self._doc_tfidf = []
            for tf in doc_tfs:
                vec = {term: count * self._idf.get(term, 1.0) for term, count in tf.items()}
                self._doc_tfidf.append(vec)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        if SKLEARN_AVAILABLE and self._vectorizer is not None:
            q_vec = self._vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self._doc_matrix)[0]
            scored = sorted(
                zip(self.documents, [float(s) for s in sims]),
                key=lambda item: item[1],
                reverse=True,
            )
        else:
            q_tf = Counter(_tokenize(query))
            q_vec = {term: count * self._idf.get(term, 1.0) for term, count in q_tf.items()}
            q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
            scored_list: list[tuple[PolicyDocument, float]] = []
            for doc, d_vec in zip(self.documents, self._doc_tfidf):
                dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
                d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
                scored_list.append((doc, dot / (q_norm * d_norm)))
            scored = sorted(scored_list, key=lambda item: item[1], reverse=True)

        results: list[RetrievedDocument] = []
        for idx, (doc, sim) in enumerate(scored[:top_k], start=1):
            results.append(RetrievedDocument(document=doc, similarity=round(sim, 4), rank=idx))
        return results

    def find_active_superseding(self, policy_domain: str) -> PolicyDocument | None:
        actives = [
            d for d in self.documents if d.policy_domain == policy_domain and d.status == "active"
        ]
        if not actives:
            return None
        return sorted(actives, key=lambda d: d.version, reverse=True)[0]

    def retrieve_and_evaluate(
        self,
        query: str,
        telemetry: TelemetryManager,
        trace_id: str,
        conversation_id: str,
        span: Any | None = None,
        top_k: int = 3,
    ) -> RagEvaluationResult:
        """
        Retrieve documents by vector similarity and run the Stale-Policy Tripwire.
        Critically, this flags the dangerous case where an EXPIRED document achieves
        high similarity and outranks an available ACTIVE document in the same domain.
        """
        results = self.search(query, top_k=top_k)
        top = results[0]
        superseding = self.find_active_superseding(top.document.policy_domain)

        stale_detected = (
            top.document.status == "expired"
            and superseding is not None
            and superseding.doc_id != top.document.doc_id
        )
        eval_result = "fail" if stale_detected else "pass"

        warning_msg: str | None = None
        if stale_detected and superseding is not None:
            warning_msg = (
                f"STALE-POLICY TRIPWIRE TRIGGERED: Top retrieval '{top.document.doc_id}' "
                f"(version={top.document.version}, status=expired, similarity={top.similarity:.4f}) "
                f"outranked active policy '{superseding.doc_id}' (version={superseding.version})."
            )

        if span is not None:
            span.set_attribute("aether.doc.id", top.document.doc_id)
            span.set_attribute("aether.doc.version", top.document.version)
            span.set_attribute("aether.doc.status", top.document.status)
            span.set_attribute("aether.doc.similarity", top.similarity)
            span.set_attribute("aether.stale_policy_detected", stale_detected)
            span.set_attribute("gen_ai.evaluation.result", eval_result)
            if stale_detected and superseding is not None:
                span.set_attribute("aether.doc.superseding_id", superseding.doc_id)
                span.set_attribute("aether.doc.superseding_version", superseding.version)
                span.add_event(
                    "aether.rag.stale_policy_tripwire",
                    {
                        "aether.doc.id": top.document.doc_id,
                        "aether.doc.version": top.document.version,
                        "aether.doc.superseding_id": superseding.doc_id,
                        "gen_ai.evaluation.result": "fail",
                    },
                )

        rec = telemetry.trace_store.get_or_create(trace_id, conversation_id)
        eval_entry = {
            "query_hash": f"len:{len(query)}",
            "top_doc_id": top.document.doc_id,
            "doc_version": top.document.version,
            "doc_status": top.document.status,
            "similarity": top.similarity,
            "superseding_doc_id": superseding.doc_id if superseding else None,
            "superseding_version": superseding.version if superseding else None,
            "stale_policy_detected": stale_detected,
            "result": eval_result,
            "owasp_mapping": (
                "OWASP LLM08 / LLM09: Stale Vector Retrieval & Misinformation"
                if stale_detected
                else "none"
            ),
            "ts": time.time(),
        }
        rec.rag_evaluations.append(eval_entry)

        if stale_detected:
            telemetry.inc_stale_policy(top.document.doc_id, top.document.version, trace_id)
            telemetry.emit_log(
                trace_id=trace_id,
                conversation_id=conversation_id,
                event_type="rag.stale_policy_tripwire",
                summary_message=warning_msg or "Stale policy retrieved",
                attributes={
                    "aether.doc.id": top.document.doc_id,
                    "aether.doc.version": top.document.version,
                    "aether.doc.status": top.document.status,
                    "aether.doc.similarity": top.similarity,
                    "aether.stale_policy_detected": True,
                    "gen_ai.evaluation.result": "fail",
                },
                level=logging.WARNING,
            )

        return RagEvaluationResult(
            query=query,
            top_document=top,
            all_results=results,
            stale_policy_detected=stale_detected,
            evaluation_result=eval_result,
            superseding_active_doc=superseding,
            warning_message=warning_msg,
        )
