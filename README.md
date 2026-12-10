# VeriClaim Hackathon — Solution de l'équipe COGNIXALPHA (`BRANCH_COGNIXALPHA`)

VeriClaim est un prototype multimodal de tri, d'évaluation de risque de fraude et d'arbitrage explicable de sinistres automobiles, développé par **COGNIXALPHA** (**Aymane Azaagag**, **Mohamed Channa**) pour le **HackShield Graduate Hackathon E2**.

> **Note de soumission** : Ce dépôt correspond au fork de l'équipe sur la branche `BRANCH_COGNIXALPHA`. Aucune clé API, donnée personnelle ou archive lourde (VehiDE) n'est commitée.

---

## 1. Architecture implémentée (Niveau Avancé)

Le prototype implémente intégralement l'architecture de référence décrite dans [ARCHITECTURE.md](ARCHITECTURE.md) :

1. **Ingestion & Validation déterministe** (`src/vericlaim/ingestion/validator.py`) : vérification des dates ISO, des types de fichiers supportés (`.svg`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.pdf`, `.txt`, `.wav`, `.mp3`), protection contre le path traversal et détection des fichiers manquants ou vides (`invalid_input`, `extraction_failed`, `low_quality`).
2. **Classifieur de domaine** (`src/vericlaim/ingestion/classifier.py`) : routage TF-IDF zero-shot vers la chaîne automobile et rejet explicite des dossiers hors-domaine (ex. habitation).
3. **Orchestrateur `asyncio` déterministe** (`src/vericlaim/orchestrator/pipeline.py`) : exécute les agents spécialisés en parallèle (`FormAgent`, `ImageDamageAgent`, `DocumentAgent`, `AudioAgent`) puis enchaîne contrôle de cohérence, fraude, RAG et arbitrage.
4. **Frontière typée `EvidenceStore`** (`src/vericlaim/schemas/evidence_store.py`) : validée systématiquement par Pydantic v2 et JSON Schema Draft 2020-12 ([contracts/evidence-store.schema.json](contracts/evidence-store.schema.json)).
5. **Agents multimodaux** :
   - **FormAgent** : extraction du formulaire et de la couverture/franchise contractuelle.
   - **ImageDamageAgent** : parseur structurel SVG + analyse visuelle PIL/NumPy (netteté Laplacienne, contraste, zones de dommages) + adaptateur natif **VehiDE** (`src/vericlaim/integrations/vehide_adapter.py`).
   - **DocumentAgent** : extraction PDF (`pypdf`) et texte, avec **filtre anti-injection de prompt**.
   - **AudioAgent** : validation de durée/en-tête WAV et prise en charge des pièces audio optionnelles.
6. **Raisonnement & Fraude** :
   - **ConsistencyAuditor** : recoupement dates sinistre/devis, écarts de montants, cohérence visuelle et période de validité de police.
   - **FraudAggregator** : score dans `[0, 1]` combinant règles métier explicables (68 %) et `GradientBoostingClassifier` scikit-learn calibré sur profils FNOL synthétiques (32 %), sans jamais accuser automatiquement de fraude (Clause `C-04`).
   - **ContractReasoner** : RAG hybride (`rank-bm25` + TF-IDF bigrams + règles d'applicabilité légale) sur [data/synthetic-dataset/contracts/auto-policy-synthetic.md](data/synthetic-dataset/contracts/auto-policy-synthetic.md).
7. **Arbitre Aveugle & Garde-fou Citations** (`src/vericlaim/agents/blind_arbiter.py`) :
   - L'arbitre reçoit **uniquement** l'`EvidenceStore` validé et les clauses récupérées — jamais les pièces brutes.
   - Toute citation absente de l'`EvidenceStore` ou du contrat déclenche `citation_invalid` et oriente le dossier en revue humaine.
8. **Portail Web FastAPI & Lettre de sortie** (`src/vericlaim/api/`) : interface interactive pour soumettre un dossier (upload réel ou cas prédéfinis), inspecter l'`EvidenceStore`, traiter la file de revue humaine et lancer le banc d'évaluation.

---

## 2. Installation et démarrage rapide

Le prototype fonctionne **100 % hors-ligne et sans clé API obligatoire**.

### Prérequis
- Python 3.11+ (testé avec Python 3.12.14)
- `uv` ou `pip`

### Installation

```powershell
# Créer et activer l'environnement virtuel
uv venv --python 3.12 .venv
.venv\Scripts\activate

# Installer les dépendances
uv pip install -r requirements.txt
```

*(Optionnel)* Copier `.env.example` vers `.env` pour activer un fournisseur LLM compatible OpenAI (`LLM_API_KEY`, `LLM_MODEL`). Ne jamais commiter `.env`.

---

## 3. Commandes d'exécution

```powershell
# 1. Lancer la démonstration sur data/sample-claim (CLM-DEMO-001)
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m vericlaim.cli demo

# 2. Exécuter les 4 cas officiels de data/synthetic-dataset/
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m vericlaim.cli synthetic

# 3. Exécuter le benchmark complet (4 cas synthétiques + 24 cas holdout + 6 perturbations)
#    et générer results/example-decision.json + results/benchmark-results.json
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m vericlaim.cli benchmark

# 4. Lancer l'interface Web & API FastAPI sur http://127.0.0.1:8000
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m vericlaim.cli serve

# 5. Lancer la suite de tests automatisés
.venv\Scripts\python.exe -m pytest -v

# 6. Régénérer le rapport PDF complet
$env:PYTHONPATH="src"; .venv\Scripts\python.exe scripts\generate_report.py
```

---

## 4. Résultats attendus & Livrables

| Livrable | Emplacement |
| --- | --- |
| Exemple de décision conforme à `RESULTS_EXPECTATIONS.md` | [results/example-decision.json](results/example-decision.json) |
| Résultats complets du benchmark (Holdout + Perturbations) | [results/benchmark-results.json](results/benchmark-results.json) |
| Rapport PDF final de l'équipe COGNIXALPHA | [VeriClaim_COGNIXALPHA_Report.pdf](VeriClaim_COGNIXALPHA_Report.pdf) |
| Checklist de soutenance | [SUBMISSION.md](SUBMISSION.md) |
| Instructions VehiDE (téléchargement local non commité) | [data/vehide/README.md](data/vehide/README.md) |

---

## 5. Principes de sécurité et confidentialité

- Aucune donnée personnelle réelle ni secret/clé API dans le dépôt Git.
- Les images VehiDE (licence Apache 2.0) restent locales dans `data/vehide/` et sont ignorées par `.gitignore`.
- Toute décision émise sans preuve valide ou avec citation inventée est rejetée (`citation_invalid`).
