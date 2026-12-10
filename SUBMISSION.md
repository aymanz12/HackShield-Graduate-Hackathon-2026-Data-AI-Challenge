# Checklist de rendu — Equipe COGNIXALPHA (`BRANCH_COGNIXALPHA`)

## A remettre

- [x] depot lisible avec instructions d'installation ([README.md](README.md)) ;
- [x] prototype executable sur au moins un dossier complet (`CLM-DEMO-001` et `CLM-SYN-001..004`) ;
- [x] schema ou contrat de l'EvidenceStore ([contracts/evidence-store.schema.json](contracts/evidence-store.schema.json) + `src/vericlaim/schemas/evidence_store.py`) ;
- [x] au moins une decision avec citations verifiables ([results/example-decision.json](results/example-decision.json)) ;
- [x] score de fraude et explication des signaux (`src/vericlaim/agents/fraud_aggregator.py`) ;
- [x] cas d'erreur ou de revue humaine (`CLM-SYN-002`, `CLM-SYN-003` et 6 perturbations) ;
- [x] evaluation avec protocole et chiffres ([results/benchmark-results.json](results/benchmark-results.json) + [VeriClaim_COGNIXALPHA_Report.pdf](VeriClaim_COGNIXALPHA_Report.pdf)) ;
- [x] limites, cout, latence et risques documentes dans le rapport PDF ;
- [x] presentation / demonstration prete via le portail FastAPI (`python -m vericlaim.cli serve`) ;
- [x] aucune donnee personnelle ni secret dans le depot.

## Format de demonstration

1. Presenter le dossier entrant (`CLM-DEMO-001` ou upload sur le portail web).
2. Montrer les sorties des specialistes (Formulaire, Image, Document PDF/TXT).
3. Montrer l'EvidenceStore valide par JSON Schema et les `evidence_id`.
4. Afficher la decision, les citations (`C-01`, `C-05`...) et le score de fraude explicable.
5. Executer un cas degrade (`CLM-SYN-002` piece manquante, `CLM-SYN-003` contradictions, ou test de perturbation).

## Reponses preparees aux questions de soutenance

- **Quelle partie est deterministe et quelle partie est probabiliste ?**
  - *Deterministe* : validation d'entrees, orchestration `ThreadPool`/`asyncio`, schema `EvidenceStore`, validation JSON Schema, regles de recoupage, garde-fou de citations (`validate_citations`) et transitions d'etats d'erreur.
  - *Probabiliste / ML* : classifieur domaine TF-IDF, scoreur de fraude `GradientBoostingClassifier` (blended 32 % avec 68 % regles metier), recherche contractuelle BM25 + TF-IDF, et fournisseur LLM/VLM optionnel via `.env`.
- **Comment empechez-vous l'arbitre d'utiliser une piece brute ?**
  - La signature de `BlindArbiter.arbitrate(store, retrieved_clauses, valid_clause_ids, error_states)` ne recoit ni `ClaimInput` ni aucun chemin de fichier. Le test `test_blind_arbiter_runs_without_raw_files` supprime physiquement les fichiers du disque avant d'invoquer l'arbitre.
- **Comment detectez-vous une citation inventee ?**
  - `validate_citations` verifie chaque identifiant contre `store.evidence_ids()` et `contract_reasoner.valid_clause_ids()`. Tout identifiant inconnu declenche `ErrorState.CITATION_INVALID`, purge la citation invalide et bascule en `human_review`.
- **Quels cas doivent obligatoirement etre transmis a un humain ?**
  - Pieces manquantes ou illisibles (`C-03`), contradictions materielles ou risque de fraude >= 0.55 (`C-04`), entree hors domaine ou date invalide (`invalid_input`), et toute sortie bloquee par le garde-fou de citations (`citation_invalid`).
- **Qu'avez-vous mesure, et quelles erreurs restent non mesurees ?**
  - Mesure : exactitude sur les 4 cas officiels + 24 cas holdout independants, F1/matrice de confusion fraude, 6 perturbations, 100 % citations valides, latence moyenne (50.13 ms) et p95 (68.85 ms). Non mesure a ce stade : evaluation vision sur les 13 945 photos reelles VehiDE (non encore telechargees) et calibration sur sinistres historiques reels.
