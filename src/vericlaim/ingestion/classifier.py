"""Zero-shot style domain classifier routing claims to auto or flagging out-of-domain dossiers."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from vericlaim.schemas.claim import ClaimInput


_DOMAIN_PROTOTYPES: dict[str, list[str]] = {
    "auto": [
        "car collision bumper door fender windshield vehicle parking accident engine mechanical failure auto",
        "vehicule voiture sinistre auto choc lateral pare-chocs portiere aile stationnement accident carrosserie",
    ],
    "home": [
        "water leak roof flood kitchen fire apartment house burglary window home property",
        "degat des eaux toiture incendie appartement maison cambriolage habitation fuite",
    ],
    "health": [
        "hospital surgery medical prescription doctor dental pharmacy illness clinic health",
        "hopital chirurgie ordonnance medecin dentaire pharmacie maladie sante",
    ],
    "liability": [
        "third party injury defamation professional negligence civil liability",
        "responsabilite civile prejudice corporel tiers faute professionnelle",
    ],
}


class DomainClassifier:
    """Deterministic TF-IDF prototype classifier (mimicking zero-shot NLI routing locally)."""

    def __init__(self) -> None:
        self._labels: list[str] = []
        corpus: list[str] = []
        for label, docs in _DOMAIN_PROTOTYPES.items():
            for doc in docs:
                self._labels.append(label)
                corpus.append(doc)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._matrix = self._vectorizer.fit_transform(corpus)

    def classify(self, claim: ClaimInput) -> dict[str, object]:
        text = " ".join(
            [
                claim.domain,
                claim.incident.type,
                claim.incident.description,
                claim.policy.product,
                " ".join(claim.policy.coverage),
            ]
        )
        vec = self._vectorizer.transform([text])
        sims = cosine_similarity(vec, self._matrix)[0]

        scores: dict[str, float] = {}
        for label, sim in zip(self._labels, sims):
            scores[label] = max(scores.get(label, 0.0), float(sim))

        total = sum(scores.values())
        if total > 0:
            probs = {k: round(v / total, 4) for k, v in scores.items()}
        else:
            probs = {claim.domain: 1.0}

        predicted = max(probs, key=probs.get)
        # If explicit domain is auto and auto keywords match or tie, keep auto
        in_scope = (predicted == "auto") or (
            claim.domain == "auto" and probs.get("auto", 0.0) >= 0.25
        )
        return {
            "declared_domain": claim.domain,
            "predicted_domain": predicted,
            "in_scope_auto": in_scope,
            "probabilities": probs,
        }
