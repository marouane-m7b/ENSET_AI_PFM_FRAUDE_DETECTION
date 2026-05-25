"""
ÉTAPE 1 : Analyse Exploratoire et Préparation (EDA)
====================================================
- Chargement des données (Credit Card Fraud Detection)
- Analyse de colinéarité : matrice de corrélation + VIF
- Analyse du déséquilibre de classes
- Comparaison : class_weight vs SMOTE vs ADASYN
- Feature Engineering basique
- Sauvegarde des datasets préparés pour les étapes suivantes
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from statsmodels.stats.outliers_influence import variance_inflation_factor

from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import NearMiss
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
DATA_RAW   = BASE_DIR / "data" / "raw"
DATA_PROC  = BASE_DIR / "data" / "processed"
FIGURES    = BASE_DIR / "reports" / "figures"

for d in [DATA_RAW, DATA_PROC, FIGURES]:
    d.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT DES DONNÉES
# ══════════════════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    """
    Charge creditcard.csv depuis data/raw/.
    Si absent, instructions pour le télécharger.
    """
    csv_path = DATA_RAW / "creditcard.csv"
    if not csv_path.exists():
        print("=" * 60)
        print("DONNÉES MANQUANTES")
        print("Téléchargez le dataset depuis Kaggle :")
        print("  kaggle datasets download -d mlg-ulb/creditcardfraud")
        print(f"  Décompressez creditcard.csv dans : {DATA_RAW}")
        print("=" * 60)
        raise FileNotFoundError(f"creditcard.csv introuvable dans {DATA_RAW}")

    df = pd.read_csv(csv_path)
    print(f"✅ Dataset chargé : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. ANALYSE EXPLORATOIRE DE BASE
# ══════════════════════════════════════════════════════════════════════════════

def basic_eda(df: pd.DataFrame) -> None:
    print("\n── Aperçu ──────────────────────────────────────")
    print(df.head(3).to_string())

    print("\n── Types & Nulls ────────────────────────────────")
    info = pd.DataFrame({
        "dtype":   df.dtypes,
        "nulls":   df.isnull().sum(),
        "pct_null": (df.isnull().mean() * 100).round(2),
    })
    print(info[info["nulls"] > 0] if info["nulls"].any() else "  → Aucune valeur manquante")

    print("\n── Distribution de la cible ─────────────────────")
    vc = df["Class"].value_counts()
    print(vc)
    ratio = vc[0] / vc[1]
    print(f"  Ratio majority/minority : {ratio:.1f}:1  (déséquilibre extrême)")

    # Plot distribution cible
    fig, ax = plt.subplots(figsize=(5, 4))
    vc.plot(kind="bar", ax=ax, color=["steelblue", "crimson"], edgecolor="white")
    ax.set_title("Distribution des classes (0=Normal, 1=Fraude)")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Nombre de transactions")
    ax.set_xticklabels(["Normal (0)", "Fraude (1)"], rotation=0)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES / "01_class_distribution.png", dpi=150)
    plt.close()
    print(f"  Figure sauvegardée → {FIGURES / '01_class_distribution.png'}")

    # Distribution Amount & Time
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df["Amount"].hist(bins=80, ax=axes[0], color="steelblue", edgecolor="white")
    axes[0].set_title("Distribution du montant (Amount)")
    axes[0].set_xlabel("Montant (€)")
    axes[0].set_ylabel("Fréquence")
    axes[0].set_yscale("log")

    df["Time"].hist(bins=80, ax=axes[1], color="seagreen", edgecolor="white")
    axes[1].set_title("Distribution du temps (Time)")
    axes[1].set_xlabel("Secondes depuis 1ère transaction")
    plt.tight_layout()
    plt.savefig(FIGURES / "02_amount_time_dist.png", dpi=150)
    plt.close()
    print(f"  Figure sauvegardée → {FIGURES / '02_amount_time_dist.png'}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée des variables supplémentaires :
    - Amount_log   : log1p du montant (réduit l'asymétrie)
    - Amount_scaled: standardisation du montant
    - Hour         : heure de la journée (Time % 86400 / 3600)
    - Is_night     : flag transactions nocturnes (0h-6h)
    - Amount_round : flag montant rond (potentiellement frauduleux)
    """
    df = df.copy()

    df["Amount_log"]   = np.log1p(df["Amount"])
    df["Amount_scaled"] = StandardScaler().fit_transform(df[["Amount"]])

    df["Hour"]     = (df["Time"] % 86400) / 3600
    df["Is_night"] = ((df["Hour"] >= 0) & (df["Hour"] < 6)).astype(int)
    df["Amount_round"] = (df["Amount"] % 1 == 0).astype(int)

    # Supprimer Time et Amount bruts (remplacés par features dérivées)
    df = df.drop(columns=["Time", "Amount"])

    print(f"\n✅ Feature Engineering terminé : {df.shape[1]} variables (+ 5 nouvelles)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4. ANALYSE DE COLINÉARITÉ
# ══════════════════════════════════════════════════════════════════════════════

def collinearity_analysis(df: pd.DataFrame) -> None:
    """
    Matrice de corrélation + VIF sur les features numériques.
    Les V* sont des composantes PCA → peu de colinéarité attendue.
    """
    features = [c for c in df.columns if c != "Class"]
    corr = df[features].corr()

    # Heatmap corrélation
    fig, ax = plt.subplots(figsize=(18, 14))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap="RdBu_r", center=0,
                linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Matrice de Corrélation des Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "03_correlation_matrix.png", dpi=150)
    plt.close()
    print(f"\n  Figure sauvegardée → {FIGURES / '03_correlation_matrix.png'}")

    # Corrélation avec la cible
    target_corr = corr["Class"] if "Class" in corr.columns else df[features + ["Class"]].corr()["Class"]
    target_corr = df[features + ["Class"]].corr()["Class"].drop("Class").abs().sort_values(ascending=False)
    print("\n── Top 10 features corrélées avec Class ─────────")
    print(target_corr.head(10).to_string())

    # VIF — on prend un sous-ensemble pour ne pas saturer la mémoire
    print("\n── VIF (Variance Inflation Factor) ──────────────")
    print("  Calcul en cours (peut prendre ~30s)...")
    # Sous-échantillon pour VIF (calcul coûteux)
    sample = df[features].sample(min(5000, len(df)), random_state=42)
    # Ajouter constante pour VIF
    sample_const = sample.copy()
    sample_const.insert(0, "const", 1.0)

    vif_data = pd.DataFrame({
        "Feature": features,
        "VIF": [variance_inflation_factor(sample_const.values, i + 1)
                for i in range(len(features))]
    }).sort_values("VIF", ascending=False)

    print(vif_data.to_string(index=False))
    print("\n  → VIF > 10 : colinéarité problématique")
    print("  → VIF > 5  : colinéarité modérée")
    problematic = vif_data[vif_data["VIF"] > 10]
    if not problematic.empty:
        print(f"\n  ⚠ Features avec VIF > 10 :\n{problematic.to_string(index=False)}")
    else:
        print("  ✅ Aucune colinéarité critique détectée (attendu : V* sont PCA)")

    # Sauvegarde VIF
    vif_data.to_csv(DATA_PROC / "vif_results.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════
# 5. TRAITEMENT DU DÉSÉQUILIBRE — COMPARAISON DE STRATÉGIES
# ══════════════════════════════════════════════════════════════════════════════

def imbalance_comparison(X_train, y_train) -> dict:
    """
    Compare 3 stratégies de gestion du déséquilibre via
    une Logistic Regression rapide (baseline pour comparaison uniquement).

    Retourne les datasets rééchantillonnés pour les étapes suivantes.
    """
    from sklearn.metrics import f1_score, matthews_corrcoef, average_precision_score
    from sklearn.preprocessing import StandardScaler as SS

    scaler = SS()
    X_scaled = scaler.fit_transform(X_train)

    strategies = {}

    # ── A. class_weight='balanced' (niveau algorithmique) ──
    print("\n  [A] Logistic Regression avec class_weight='balanced'")
    lr_balanced = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    lr_balanced.fit(X_scaled, y_train)
    strategies["class_weight"] = {"model": lr_balanced, "scaler": scaler,
                                   "X": X_scaled, "y": y_train}

    # ── B. SMOTE (niveau données) ──
    print("  [B] SMOTE oversampling...")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_smote, y_smote = smote.fit_resample(X_scaled, y_train)
    print(f"       Après SMOTE : {pd.Series(y_smote).value_counts().to_dict()}")
    strategies["smote"] = {"X": X_smote, "y": y_smote, "scaler": scaler}

    # ── C. ADASYN (niveau données, adaptatif) ──
    print("  [C] ADASYN oversampling...")
    adasyn = ADASYN(random_state=42)
    X_adasyn, y_adasyn = adasyn.fit_resample(X_scaled, y_train)
    print(f"       Après ADASYN : {pd.Series(y_adasyn).value_counts().to_dict()}")
    strategies["adasyn"] = {"X": X_adasyn, "y": y_adasyn, "scaler": scaler}

    # Comparaison visuelle — distribution après rééchantillonnage
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    labels = ["Original\n(class_weight)", "SMOTE", "ADASYN"]
    datasets_y = [y_train, y_smote, y_adasyn]
    colors = [["steelblue", "crimson"]] * 3

    for ax, y_data, label, col in zip(axes, datasets_y, labels, colors):
        counts = pd.Series(y_data).value_counts().sort_index()
        ax.bar(counts.index, counts.values, color=col, edgecolor="white", width=0.4)
        ax.set_title(label, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal", "Fraude"])
        ax.set_ylabel("Nombre d'échantillons")
        for i, v in zip(counts.index, counts.values):
            ax.text(i, v + max(counts.values)*0.01, f"{v:,}", ha="center", fontsize=9)

    plt.suptitle("Comparaison des Stratégies de Rééchantillonnage", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "04_resampling_comparison.png", dpi=150)
    plt.close()
    print(f"\n  Figure sauvegardée → {FIGURES / '04_resampling_comparison.png'}")

    return strategies


# ══════════════════════════════════════════════════════════════════════════════
# 6. SPLIT TRAIN/TEST & SAUVEGARDE
# ══════════════════════════════════════════════════════════════════════════════

def split_and_save(df: pd.DataFrame) -> tuple:
    """
    Split stratifié 80/20. Sauvegarde les splits pour les étapes suivantes.
    Le test set reste INTACT (jamais rééchantillonné).
    """
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"\n── Split Train/Test (stratifié) ─────────────────")
    print(f"  Train : {X_train.shape[0]:,} ({y_train.mean()*100:.3f}% fraudes)")
    print(f"  Test  : {X_test.shape[0]:,}  ({y_test.mean()*100:.3f}% fraudes)")

    # Sauvegarde
    X_train.to_csv(DATA_PROC / "X_train.csv", index=False)
    X_test.to_csv(DATA_PROC / "X_test.csv", index=False)
    y_train.to_csv(DATA_PROC / "y_train.csv", index=False)
    y_test.to_csv(DATA_PROC / "y_test.csv", index=False)
    print(f"  ✅ Splits sauvegardés dans {DATA_PROC}")

    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("ÉTAPE 1 : EDA & PRÉPARATION")
    print("=" * 60)

    # 1. Chargement
    df = load_data()

    # 2. EDA de base
    basic_eda(df)

    # 3. Feature Engineering
    df = feature_engineering(df)

    # 4. Split
    X_train, X_test, y_train, y_test = split_and_save(df)

    # 5. Colinéarité
    print("\n── Analyse de Colinéarité ───────────────────────")
    collinearity_analysis(pd.concat([X_train, y_train], axis=1))

    # 6. Comparaison stratégies déséquilibre
    print("\n── Comparaison Stratégies Déséquilibre ──────────")
    strategies = imbalance_comparison(X_train.values, y_train.values)

    print("\n" + "=" * 60)
    print("✅ ÉTAPE 1 TERMINÉE")
    print(f"   Figures → {FIGURES}")
    print(f"   Données → {DATA_PROC}")
    print("   Prochaine étape : uv run python src/step2_models.py")
    print("=" * 60)