
<img src="enset.png" height="120" alt="ENSET" align="left"/>
<img src="univh2c.png" height="120" alt="Université Hassan II" align="right"/>
<br clear="both"/>
<br clear="both"/>
<br clear="both"/>


# Projet IA — Classification Robuste et Analyse de Décision en Environnement Critique

> **ÉCOLE NORMALE SUPÉRIEURE DE L'ENSEIGNEMENT TECHNIQUE**  
> Département Informatique — Université Hassan II de Casablanca

| | |
|---|---|
| **Réalisé par** | Marouane Mahboub · Abderahim Farahi |
| **Dataset** | Credit Card Fraud Detection — Kaggle |
| **Modèles** | LR Elastic Net · Random Forest · XGBoost + Optuna |
| **Année** | 2025-2026 |

---

## Table des Matières

- [Contexte](#contexte)
- [Structure du Projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Étape 1 — EDA & Préparation](#étape-1--eda--préparation)
- [Étape 2 — Développement des Modèles](#étape-2--développement-des-modèles)
- [Étape 3 — Évaluation & Calibration](#étape-3--évaluation--calibration)
- [Étape 4 — Interprétabilité SHAP](#étape-4--interprétabilité-shap)
- [Résultats](#résultats)
- [Livrables](#livrables)

---

## Contexte

Dans les scénarios réels (fraude bancaire, diagnostic médical, défaillance industrielle), les classes sont rarement équilibrées. Ce projet conçoit un système de classification robuste pour le **Credit Card Fraud Detection** (Kaggle) :

| Caractéristique | Valeur |
|---|---|
| Transactions totales | 284 807 |
| Transactions normales | 284 315 (99.828%) |
| Transactions frauduleuses | 492 (0.172%) |
| **Ratio déséquilibre** | **577.9 : 1** |
| Features | 30 initiales + 5 créées |
| Valeurs manquantes | Aucune |

---

## Structure du Projet

```
fraud_detection/
│
├── 📓 fraud_detection_mahboub_farahi.ipynb   ← Notebook complet (64 cellules)
├── 📄 generate_rapport.js                    ← Générateur rapport Word
├── 📋 README.md                              ← Ce fichier
├── 🔧 pyproject.toml                         ← Dépendances uv
├── 🔒 uv.lock
│
├── src/
│   ├── step1_eda.py              ← EDA, VIF, Feature Engineering, SMOTE
│   ├── step2_models.py           ← LR Elastic Net, RF, XGBoost + Optuna
│   ├── step3_evaluation.py       ← Métriques, Calibration
│   └── step4_interpretability.py ← SHAP
│
├── data/
│   ├── raw/
│   │   └── creditcard.csv        ← À télécharger (voir Installation)
│   └── processed/
│       ├── X_train.csv / X_test.csv
│       ├── y_train.csv / y_test.csv
│       ├── vif_results.csv
│       ├── model_comparison.csv
│       ├── shap_importance.csv
│       └── optuna_study_spw.csv / optuna_study_focal.csv
│
├── reports/
│   ├── figures/                  ← 19 figures générées automatiquement
│   │   ├── 01_class_distribution.png
│   │   ├── 02_amount_time_dist.png
│   │   ├── 03_correlation_matrix.png
│   │   ├── 04_resampling_comparison.png
│   │   ├── 05_lr_elasticnet_coeffs.png
│   │   ├── 06_rf_feature_importance.png
│   │   ├── 07_rf_proximity_outliers.png
│   │   ├── 08_optuna_convergence.png
│   │   ├── 09_precision_recall_curves.png
│   │   ├── 10_reliability_diagrams.png
│   │   ├── 11_calibration_comparison.png
│   │   ├── 12_model_comparison.png
│   │   ├── 13_shap_beeswarm.png
│   │   ├── 14_shap_bar_importance.png
│   │   ├── 15_shap_waterfall_fraud.png
│   │   ├── 16_shap_waterfall_false_negative.png
│   │   ├── 17_shap_dependence.png
│   │   ├── 18_shap_rf_importance.png
│   │   └── 19_lr_vs_shap_comparison.png
│   └── models/
│       ├── model1_lr_elasticnet.pkl
│       ├── model2_rf.pkl
│       └── model3_xgb.pkl
│
├── enset.png                     ← Logo ENSET
└── univh2c.png                   ← Logo Université H2C
```

---

## Installation

**1. Installer uv** (si pas encore fait) :
```bash
curl -Ls https://astral.sh/uv/install.sh | sh   # Linux/macOS
# ou
pip install uv                                    # Windows
```

**2. Cloner / se placer dans le projet :**
```bash
cd fraud_detection
```

**3. Installer les dépendances :**
```bash
uv sync
```

**4. Télécharger les données :**
```bash
# Option A — via Kaggle CLI
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip

# Option B — manuel
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Placer creditcard.csv dans data/raw/
```

---

## Utilisation

### Option A — Scripts Python (étape par étape)

```bash
# Étape 1 : EDA, Feature Engineering, VIF, SMOTE (~2 min)
uv run python src/step1_eda.py

# Étape 2 : LR + RF + XGBoost/Optuna (~20-30 min)
uv run python src/step2_models.py

# Étape 3 : Évaluation + Calibration (~1 min)
uv run python src/step3_evaluation.py

# Étape 4 : SHAP (~3 min)
uv run python src/step4_interpretability.py
```

### Option B — Jupyter Notebook (tout-en-un)

```bash
uv add jupyter
uv run jupyter notebook fraud_detection_mahboub_farahi.ipynb
```

### Option C — Générer le rapport Word

```bash
# Nécessite Node.js + docx installé
npm install docx
node generate_rapport.js
# → Rapport_IA_Mahboub_Farahi.docx
```

---

## Étape 1 — EDA & Préparation

### Distribution des classes

<img src="reports/figures/01_class_distribution.png" width="500" alt="Distribution des classes"/>

> Déséquilibre extrême : **577.9:1**. L'accuracy est donc inutilisable comme métrique.

### Distribution du Montant et du Temps

<img src="reports/figures/02_amount_time_dist.png" width="700" alt="Distribution montant et temps"/>

### Feature Engineering — 5 nouvelles variables créées

| Feature | Description | Justification |
|---|---|---|
| `Amount_log` | log1p(Amount) | Réduit l'asymétrie de distribution |
| `Amount_scaled` | StandardScaler(Amount) | Homogénéisation avec les PCA |
| `Hour` | Time mod 86400 / 3600 | Pattern horaire des fraudes |
| `Is_night` | 1 si heure ∈ [0h, 6h] | Segment à risque accru |
| `Amount_round` | 1 si montant entier | Montants ronds potentiellement suspects |

### Matrice de Corrélation

<img src="reports/figures/03_correlation_matrix.png" width="750" alt="Matrice de corrélation"/>

> Les composantes V1–V28 sont issues d'une PCA → orthogonales par construction → peu de colinéarité.

### VIF — Résultats clés

| Feature | VIF | Statut |
|---|---|---|
| Amount_scaled | 9.38 | ⚠ Proche du seuil (attendu : corrélé à Amount_log) |
| V2 | 4.45 | ✅ Acceptable |
| Tous les V* | < 2.0 | ✅ Très faible (PCA) |

**Conclusion :** Aucun VIF > 10 → aucune colinéarité critique.

### Comparaison des Stratégies de Rééchantillonnage

<img src="reports/figures/04_resampling_comparison.png" width="700" alt="Comparaison rééchantillonnage"/>

| Stratégie | Mécanisme | Résultat |
|---|---|---|
| `class_weight='balanced'` | Niveau algorithmique | Pas de modification des données |
| **SMOTE** | Interpolation k-NN | 394 → 227 451 fraudes synthétiques |
| **ADASYN** | Adaptatif (zones difficiles) | 394 → 227 475 fraudes synthétiques |

> ⚠️ Le rééchantillonnage est appliqué **uniquement sur le train set**. Le test set reste intact.

---

## Étape 2 — Développement des Modèles

### Modèle 1 — Régression Logistique Elastic Net

**Pénalité :** `J(w) = log-vraisemblance + λ[α‖w‖₁ + (1-α)/2 ‖w‖₂²]`

<img src="reports/figures/05_lr_elasticnet_coeffs.png" width="650" alt="Coefficients LR Elastic Net"/>

| Hyperparamètre | Valeur | Justification |
|---|---|---|
| solver | `saga` | Seul solver supportant Elastic Net + grands datasets |
| l1_ratio | `0.5` | Compromis L1 (sparsité) / L2 (stabilité) |
| C | `0.1` | Régularisation forte |
| class_weight | `balanced` | Compense le déséquilibre 577:1 |

---

### Modèle 2 — Random Forest + Matrice de Proximité

<img src="reports/figures/06_rf_feature_importance.png" width="650" alt="Feature Importance RF"/>

**OOB Score : 0.9994**

#### Analyse de Proximité & Outliers de Prédiction

<img src="reports/figures/07_rf_proximity_outliers.png" width="750" alt="Matrice de proximité et outliers"/>

| Groupe | Score outlier moyen | Interprétation |
|---|---|---|
| Transactions normales | 0.678 | Relativement homogènes |
| Transactions frauduleuses | **0.817** | Très hétérogènes — fraudes atypiques |

> Les 5 outliers avec score > 0.991 sont des **fraudes atypiques** (proba prédite < 0.31) → méritent une revue manuelle par les équipes anti-fraude.

---

### Modèle 3 — XGBoost Cost-Sensitive + Optuna

Deux stratégies comparées :

| Stratégie | Description | AUPRC CV |
|---|---|---|
| **scale_pos_weight** | w = n_négatifs / n_positifs ≈ 577, optimisé → **761** | **0.8518** ★ |
| Focal Loss custom | FL(pₜ) = -αₜ(1-pₜ)^γ log(pₜ), γ=1.945, α=0.601 | 0.8266 |

#### Convergence Optuna (TPE — Tree-structured Parzen Estimator)

<img src="reports/figures/08_optuna_convergence.png" width="750" alt="Convergence Optuna"/>

> Stabilisation après ~20 trials → espace de recherche bien exploré.

**Meilleurs hyperparamètres trouvés (SPW) :**
```
max_depth=4, learning_rate=0.230, n_estimators=508
subsample=0.738, colsample_bytree=0.799
reg_lambda=0.891, reg_alpha=4.355
min_child_weight=7, scale_pos_weight=761.5
```

---

## Étape 3 — Évaluation & Calibration

### Pourquoi pas l'Accuracy ?

> Un modèle prédisant **toujours la classe 0** obtiendrait **99.83% d'accuracy** sans détecter une seule fraude.

| Métrique | Formule | Pourquoi |
|---|---|---|
| **F1-Macro** | Moyenne non pondérée des F1 par classe | Pénalise les modèles qui ignorent la minorité |
| **AUPRC** | Aire sous la courbe Precision-Recall | Insensible aux vrais négatifs — baseline = 0.172% |
| **MCC** | (TP×TN−FP×FN) / √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)] | Tient compte des 4 cases — métrique la plus équilibrée |

### Courbes Precision-Recall

<img src="reports/figures/09_precision_recall_curves.png" width="680" alt="Courbes Precision-Recall"/>

### Résultats Comparatifs

| Modèle | F1-Macro | AUPRC | MCC | Recall | Precision |
|---|---|---|---|---|---|
| LR Elastic Net | 0.5481 | 0.7093 | 0.2260 | 0.9082 | 0.0580 |
| Random Forest | 0.9161 | 0.8503 | 0.8322 | 0.8367 | 0.8283 |
| **XGBoost** ★ | **0.9292** | **0.8746** | **0.8587** | **0.8367** | **0.8817** |

<img src="reports/figures/12_model_comparison.png" width="750" alt="Comparaison modèles"/>

**Matrice de confusion XGBoost (seuil optimal = 0.78) :**

```
                  Prédit Normal    Prédit Fraude
Réel Normal           56 853             11  (FP)
Réel Fraude               16  (FN)       82  (TP)
```

### Calibration

<img src="reports/figures/10_reliability_diagrams.png" width="750" alt="Reliability diagrams"/>

> Tous les modèles sont mal calibrés sur données déséquilibrées → recalibration nécessaire.

<img src="reports/figures/11_calibration_comparison.png" width="750" alt="Comparaison calibration"/>

| Modèle | Brier Original | Brier Platt | Brier Isotonic |
|---|---|---|---|
| LR Elastic Net | 0.0242 | 0.0013 ✓ | **0.0006 ✓✓** (÷40) |
| Random Forest | 0.0007 | 0.0005 ✓ | **0.0005 ✓** |
| XGBoost | 0.0005 | 0.0005 ✓ | **0.0004 ✓** |

> **Recommendation :** Isotonic Regression pour la mise en production (plus flexible que Platt Scaling).

---

## Étape 4 — Interprétabilité SHAP

**Théorie :** φᵢ = Σ_{S⊆F\{i}} [|S|!(|F|−|S|−1)! / |F|!] × [f(S∪{i}) − f(S)]

### Summary Plot (Beeswarm)

<img src="reports/figures/13_shap_beeswarm.png" width="680" alt="SHAP Beeswarm"/>

> Chaque point = une observation. Rouge = valeur feature élevée. Axe X = impact sur la prédiction de fraude.

### Importance Globale |SHAP|

<img src="reports/figures/14_shap_bar_importance.png" width="650" alt="SHAP Bar Importance"/>

**Top 5 features discriminantes :** `V14` · `V4` · `V12` · `V10` · `V7`

### Explication d'une Fraude Détectée

<img src="reports/figures/15_shap_waterfall_fraud.png" width="650" alt="SHAP Waterfall Fraude"/>

### Explication d'une Fraude Manquée (Faux Négatif)

<img src="reports/figures/16_shap_waterfall_false_negative.png" width="650" alt="SHAP Waterfall Faux Négatif"/>

> Ces cas correspondent exactement aux **outliers de proximité** identifiés à l'Étape 2 (score > 0.99).

### Dependence Plots

<img src="reports/figures/17_shap_dependence.png" width="750" alt="SHAP Dependence"/>

> Relation non-linéaire avec seuil critique pour V14 — interaction détectée avec V10.

### Comparaison LR vs XGBoost

<img src="reports/figures/19_lr_vs_shap_comparison.png" width="750" alt="LR vs SHAP"/>

> Corrélation Spearman = **0.312** → les deux modèles capturent des patterns différents.  
> La LR ne peut pas modéliser les interactions non-linéaires entre composantes PCA.

---

## Résultats

### 🏆 Meilleur Modèle : XGBoost

```
AUPRC  = 0.8746  |  MCC = 0.8587  |  F1-Macro = 0.9292
TP = 82  |  FP = 11  |  FN = 16  |  TN = 56 853
Seuil optimal = 0.78  (maximisation F1)
```

### Enseignements Clés

1. **Le déséquilibre (577:1) ne peut pas être ignoré** — l'accuracy est trompeuse
2. **XGBoost + scale_pos_weight (SPW=761)** est optimal — surpasse RF et LR sur toutes les métriques
3. **La calibration est indispensable** — Isotonic Regression divise le Brier de la LR par 40
4. **V14, V4, V12, V10** sont les signaux les plus discriminants selon SHAP
5. **Les outliers de proximité RF** (score > 0.99) identifient les fraudes atypiques à risque de faux négatif

---

## Livrables

| Fichier | Description |
|---|---|
| `fraud_detection_mahboub_farahi.ipynb` | Notebook Jupyter complet (64 cellules) |
| `src/step1_eda.py` · `step2_models.py` · `step3_evaluation.py` · `step4_interpretability.py` | Scripts Python modulaires |
| `Rapport_IA_Mahboub_Farahi.docx` | Rapport complet Word avec toutes les figures |
| `Rapport_IA_Mahboub_Farahi.pdf` | Version PDF du rapport |
| `reports/figures/*.png` | 19 figures générées automatiquement |
| `reports/models/*.pkl` | Modèles entraînés sérialisés |
| `data/processed/*.csv` | Splits, VIF, métriques, SHAP importance |

---

---

*Marouane Mahboub · Abderahim Farahi — ENSET — Projet Intelligence Artificielle — 2025-2026*
