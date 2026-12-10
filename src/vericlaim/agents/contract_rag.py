"""Hybrid Contract RAG Reasoner (BM25 + TF-IDF cosine + strict clause citation verification)."""

from pathlib import Path
import re
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from vericlaim.config import settings
from vericlaim.schemas.decision import RetrievedClause
from vericlaim.schemas.evidence_store import ConsistencyStatus, EvidenceStore


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_-]+", text.lower())


class ContractReasoner:
    """Indexes policy clauses and retrieves relevant citations grounded in EvidenceStore."""

    def __init__(self, contract_path: Path | None = None) -> None:
        self.contract_path = contract_path or settings.default_contract_path
        self.clauses: list[RetrievedClause] = self._load_clauses(self.contract_path)
        corpus_texts = [f"{c.clause_id} {c.title} {c.text}" for c in self.clauses]
        tokenized = [_tokenize(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus_texts) if corpus_texts else None

    @staticmethod
    def _load_clauses(path: Path) -> list[RetrievedClause]:
        raw = path.read_text(encoding="utf-8")
        pattern = re.compile(
            r"^##\s+Clause\s+(C-\d+)\s*-\s*([^\r\n]+)\r?\n+([\s\S]*?)(?=^##\s+Clause|\Z)",
            flags=re.MULTILINE,
        )
        clauses: list[RetrievedClause] = []
        for match in pattern.finditer(raw):
            clause_id = match.group(1).strip()
            title = match.group(2).strip()
            body = " ".join(line.strip() for line in match.group(3).strip().splitlines()).strip()
            clauses.append(
                RetrievedClause(
                    clause_id=clause_id,
                    title=title,
                    text=body,
                    score=0.0,
                )
            )
        return clauses

    def valid_clause_ids(self) -> set[str]:
        return {c.clause_id for c in self.clauses}

    def get_clause(self, clause_id: str) -> RetrievedClause | None:
        for c in self.clauses:
            if c.clause_id == clause_id:
                return c
        return None

    def retrieve(self, store: EvidenceStore, top_k: int = 4) -> list[RetrievedClause]:
        """Retrieve ranked contract clauses driven exclusively by EvidenceStore facts."""
        if not self.clauses:
            return []

        ev_texts = [ev.claim for ev in store.evidences]
        ev_texts.extend(store.fraud.signals)
        ev_texts.extend(store.consistency.issues)
        query = " ".join(ev_texts)

        # Lexical BM25
        bm25_scores = self._bm25.get_scores(_tokenize(query)) if self._bm25 else [0.0] * len(self.clauses)
        bm25_max = max(bm25_scores) if len(bm25_scores) > 0 and max(bm25_scores) > 0 else 1.0

        # Dense-proxy TF-IDF cosine
        if self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            dense_scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        else:
            dense_scores = [0.0] * len(self.clauses)

        # Inspect structured attributes in EvidenceStore for legal applicability boosts
        inc_type = ""
        has_pdf = False
        has_image = False
        for ev in store.evidences:
            if ev.evidence_id == "ev-form-incident-type":
                inc_type = str(ev.attributes.get("incident_type", "")).lower()
            if ev.source_type.value == "pdf":
                has_pdf = True
            if ev.source_type.value == "image":
                has_image = True

        ranked: list[RetrievedClause] = []
        for idx, clause in enumerate(self.clauses):
            hybrid = 0.5 * (float(bm25_scores[idx]) / bm25_max) + 0.5 * float(dense_scores[idx])

            # Deterministic legal applicability boosts from EvidenceStore attributes
            boost = 0.0
            matched_evs: list[str] = []
            if clause.clause_id == "C-01":
                boost += 0.35
                matched_evs.extend(
                    [
                        e.evidence_id
                        for e in store.evidences
                        if e.evidence_id in {"ev-form-incident-date", "ev-form-incident-type", "ev-policy-coverage"}
                    ]
                )
            elif clause.clause_id == "C-02" and "mechanical" in inc_type:
                boost += 0.75
                matched_evs.append("ev-form-incident-type")
            elif clause.clause_id == "C-03" and (
                store.consistency.status == ConsistencyStatus.AMBIGUOUS or not has_pdf or not has_image
            ):
                boost += 0.70
                matched_evs.extend([e.evidence_id for e in store.evidences[:2]])
            elif clause.clause_id == "C-04" and (
                store.fraud.score >= 0.45 or store.consistency.status == ConsistencyStatus.INCONSISTENT
            ):
                boost += 0.75
                matched_evs.extend(
                    [
                        e.evidence_id
                        for e in store.evidences
                        if e.evidence_id.startswith("ev-pdf-") or e.evidence_id.startswith("ev-form-")
                    ]
                )
            elif clause.clause_id == "C-05" and "collision" in inc_type and store.consistency.status == ConsistencyStatus.CONSISTENT:
                boost += 0.55
                matched_evs.extend(
                    [
                        e.evidence_id
                        for e in store.evidences
                        if e.evidence_id in {"ev-policy-deductible", "ev-pdf-estimate-amount"}
                    ]
                )

            ranked.append(
                RetrievedClause(
                    clause_id=clause.clause_id,
                    title=clause.title,
                    text=clause.text,
                    score=round(hybrid + boost, 4),
                    matched_evidence_ids=sorted(set(matched_evs)),
                )
            )

        ranked.sort(key=lambda c: c.score, reverse=True)
        return ranked[:top_k]
