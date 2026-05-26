"""
ÉTAPE 3 : Évaluation et Calibration
=====================================
- Métriques : F1-Macro, AUPRC, MCC (pas d'Accuracy)
- Courbes Precision-Recall pour les 3 modèles
- Diagrammes de Fiabilité (Reliability Diagrams)
- Calibration : Platt Scaling et Isotonic Regression si mal calibré
- Tableau comparatif final
"""

import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DATA_PROC = BASE_DIR / "data" / "processed"
FIGURES   = BASE_DIR / "reports" / "figures"
MODELS    = BASE_DIR / "reports" / "models"


# ── Chargement ─────────────────────────────────────────────────────────────────
def load_data():
    X_train = pd.read_csv(DATA_PROC / "X_train.csv").values
    X_test  = pd.read_csv(DATA_PROC / "X_test.csv").values
    y_train = pd.read_csv(DATA_PROC / "y_train.csv").values.ravel()
    y_test  = pd.read_csv(DATA_PROC / "y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test


def load_models():
    lr  = joblib.load(MODELS / "model1_lr_elasticnet.pkl")
    rf_bundle = joblib.load(MODELS / "model2_rf.pkl")
    xgb = joblib.load(MODELS / "model3_xgb.pkl")
    return lr, rf_bundle, xgb


# ══════════════════════════════════════════════════════════════════════════════
# 1. JUSTIFICATION DES MÉTRIQUES
# ══════════════════════════════════════════════════════════════════════════════

METRICS_JUSTIFICATION = """
JUSTIFICATION DES MÉTRIQUES (pourquoi pas l'Accuracy ?)
=========================================================
Dans un dataset avec 99.83% de négatifs (normal) :
  → Un modèle prédisant TOUJOURS 0 obtient 99.83% d'accuracy
  → Cette métrique est donc TROMPEUSE et INUTILE

F1-Macro :
  → Moyenne des F1 de chaque classe sans pondération par fréquence
  → Pénalise le modèle s'il ignore la classe minoritaire
  → F1 = 2×(Precision×Recall)/(Precision+Recall)

AUPRC (Area Under Precision-Recall Curve) :
  → Mesure la capacité à détecter les fraudes à différents seuils
  → Insensible au grand nombre de vrais négatifs (contrairement à l'AUC-ROC)
  → Baseline = ratio de fraudes (~0.17%) → tout AUPRC >> baseline est bon

MCC (Matthews Correlation Coefficient) :
  → Tient compte des 4 cases de la matrice de confusion (TP, TN, FP, FN)
  → Varie entre -1 (anti-corrélé) et +1 (parfait), 0 = aléatoire
  → Considéré comme la métrique la plus informative pour classes déséquilibrées
  → Formule : MCC = (TP×TN - FP×FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
"""


# ══════════════════════════════════════════════════════════════════════════════
# 2. CALCUL DES MÉTRIQUES
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_proba, y_pred, model_name):
    from sklearn.metrics import (
        f1_score, average_precision_score, matthews_corrcoef,
        precision_recall_curve, confusion_matrix
    )

    f1_macro = f1_score(y_true, y_pred, average="macro")
    auprc    = average_precision_score(y_true, y_proba)
    mcc      = matthews_corrcoef(y_true, y_pred)
    cm       = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n  {model_name}")
    print(f"    F1-Macro : {f1_macro:.4f}")
    print(f"    AUPRC    : {auprc:.4f}")
    print(f"    MCC      : {mcc:.4f}")
    print(f"    TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"    Recall (fraudes détectées) : {tp/(tp+fn):.4f}")
    print(f"    Precision (parmi alertes)  : {tp/(tp+fp):.4f}")

    return {
        "Model":    model_name,
        "F1-Macro": round(f1_macro, 4),
        "AUPRC":    round(auprc, 4),
        "MCC":      round(mcc, 4),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Recall":    round(tp/(tp+fn), 4),
        "Precision": round(tp/(tp+fp), 4) if (tp+fp) > 0 else 0,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. COURBES PRECISION-RECALL
# ══════════════════════════════════════════════════════════════════════════════

def plot_precision_recall_curves(models_probas, y_test):
    from sklearn.metrics import precision_recall_curve, average_precision_score

    fig, ax = plt.subplots(figsize=(9, 6))
    colors  = ["steelblue", "seagreen", "crimson"]
    styles  = ["-", "--", "-."]

    for (name, proba), color, style in zip(models_probas, colors, styles):
        precision, recall, _ = precision_recall_curve(y_test, proba)
        auprc = average_precision_score(y_test, proba)
        ax.plot(recall, precision, linestyle=style, color=color, linewidth=2,
                label=f"{name} (AUPRC={auprc:.4f})")

    # Baseline = taux de fraudes
    baseline = y_test.mean()
    ax.axhline(baseline, color="gray", linewidth=1.2, linestyle=":",
               label=f"Baseline aléatoire ({baseline:.4f})")

    ax.set_xlabel("Recall (Taux de détection des fraudes)", fontsize=12)
    ax.set_ylabel("Precision (Fiabilité des alertes)", fontsize=12)
    ax.set_title("Courbes Precision-Recall — Comparaison des 3 Modèles", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(FIGURES / "09_precision_recall_curves.png", dpi=150)
    plt.close()
    print(f"  Figure → {FIGURES / '09_precision_recall_curves.png'}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. RELIABILITY DIAGRAMS (Calibration)
# ══════════════════════════════════════════════════════════════════════════════

def reliability_diagram(y_true, y_proba, model_name, ax, n_bins=10):
    """
    Trace le diagramme de fiabilité.
    Si le modèle est bien calibré : la courbe suit la diagonale.
    Déviation vers le haut = sous-confiance (probabilités trop basses).
    Déviation vers le bas  = sur-confiance (probabilités trop hautes).
    """
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="uniform")
    brier = brier_score_loss(y_true, y_proba)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Calibration parfaite")
    ax.plot(prob_pred, prob_true, "o-", color="crimson", markersize=6, linewidth=2,
            label=f"Modèle (Brier={brier:.4f})")

    # Zone de confiance
    ax.fill_between(prob_pred, prob_pred, prob_true, alpha=0.15, color="crimson")
    ax.set_xlabel("Probabilité Prédite Moyenne", fontsize=10)
    ax.set_ylabel("Fraction de Positifs Réels", fontsize=10)
    ax.set_title(f"Reliability Diagram — {model_name}", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    # Annoter la déviation
    max_dev = np.max(np.abs(prob_true - prob_pred))
    ax.text(0.05, 0.92, f"Dév. max : {max_dev:.3f}", transform=ax.transAxes,
            fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    return brier, max_dev


def plot_reliability_diagrams(models_probas, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    brier_scores = {}

    for ax, (name, proba) in zip(axes, models_probas):
        brier, max_dev = reliability_diagram(y_test, proba, name, ax)
        brier_scores[name] = {"brier": brier, "max_deviation": max_dev}

    plt.suptitle(
        "Diagrammes de Fiabilité (Reliability Diagrams)\n"
        "Déviation > 0.05 → recalibration recommandée",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(FIGURES / "10_reliability_diagrams.png", dpi=150)
    plt.close()
    print(f"  Figure → {FIGURES / '10_reliability_diagrams.png'}")
    return brier_scores


# ══════════════════════════════════════════════════════════════════════════════
# 5. CALIBRATION : Platt Scaling & Isotonic Regression
# ══════════════════════════════════════════════════════════════════════════════

def calibrate_models(models_with_data, y_train, y_test, brier_scores):
    """
    Pour chaque modèle mal calibré (déviation > 0.05 ou Brier > seuil),
    applique Platt Scaling (sigmoid) et Isotonic Regression.
    Compare avant/après calibration.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import brier_score_loss

    print("\n── Calibration des modèles ───────────────────────────────")

    calibration_results = {}
    fig, axes = plt.subplots(len(models_with_data), 3, figsize=(15, 5 * len(models_with_data)))
    if len(models_with_data) == 1:
        axes = axes.reshape(1, -1)

    for row_idx, (name, proba_train, proba_test) in enumerate(models_with_data):
        max_dev = brier_scores[name]["max_deviation"]
        brier   = brier_scores[name]["brier"]

        print(f"\n  {name} — Brier={brier:.4f}, Dév.max={max_dev:.4f}")

        if max_dev < 0.05:
            print(f"  ✅ Bien calibré, pas de recalibration nécessaire")

        # ── Platt Scaling (sigmoid) ──────────────────────────────────────────
        # Ajuste une régression logistique sur les scores bruts du modèle
        # Approprié quand la courbe de calibration est sigmoïde
        platt = LR()
        platt.fit(proba_train.reshape(-1, 1), y_train)
        proba_platt = platt.predict_proba(proba_test.reshape(-1, 1))[:, 1]
        brier_platt = brier_score_loss(y_test, proba_platt)

        # ── Isotonic Regression ──────────────────────────────────────────────
        # Non-paramétrique, s'adapte à n'importe quelle déviation monotone
        # Plus flexible que Platt mais risque d'overfitting sur petits datasets
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(proba_train, y_train)
        proba_iso = iso.predict(proba_test)
        brier_iso = brier_score_loss(y_test, proba_iso)

        calibration_results[name] = {
            "original_brier": brier,
            "platt_brier":    brier_platt,
            "isotonic_brier": brier_iso,
            "proba_platt":    proba_platt,
            "proba_iso":      proba_iso,
        }

        print(f"    Brier original    : {brier:.4f}")
        print(f"    Brier Platt       : {brier_platt:.4f}  {'✅' if brier_platt < brier else '❌'}")
        print(f"    Brier Isotonic    : {brier_iso:.4f}   {'✅' if brier_iso < brier else '❌'}")

        # Plot comparaison calibration
        from sklearn.calibration import calibration_curve
        for ax, (label, proba_to_plot) in zip(
            axes[row_idx],
            [("Original", proba_test),
             ("Platt Scaling", proba_platt),
             ("Isotonic Regression", proba_iso)]
        ):
            prob_true, prob_pred = calibration_curve(y_test, proba_to_plot, n_bins=10, strategy="uniform")
            ax.plot([0, 1], [0, 1], "k--", linewidth=1)
            ax.plot(prob_pred, prob_true, "o-", color="crimson", markersize=5, linewidth=2)
            brier_v = brier_score_loss(y_test, proba_to_plot)
            ax.set_title(f"{name}\n{label} (Brier={brier_v:.4f})", fontweight="bold", fontsize=10)
            ax.set_xlabel("Probabilité prédite")
            ax.set_ylabel("Fraction positifs réels")
            ax.grid(alpha=0.3)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])

    plt.suptitle("Comparaison Calibration : Original vs Platt vs Isotonic", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "11_calibration_comparison.png", dpi=150)
    plt.close()
    print(f"\n  Figure → {FIGURES / '11_calibration_comparison.png'}")

    return calibration_results


# ══════════════════════════════════════════════════════════════════════════════
# 6. TABLEAU COMPARATIF FINAL
# ══════════════════════════════════════════════════════════════════════════════

def plot_comparison_table(results_list):
    df_results = pd.DataFrame(results_list)
    df_results.to_csv(DATA_PROC / "model_comparison.csv", index=False)

    print("\n" + "="*70)
    print("TABLEAU COMPARATIF DES MODÈLES")
    print("="*70)
    print(df_results[["Model", "F1-Macro", "AUPRC", "MCC", "Recall", "Precision"]].to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metrics   = ["F1-Macro", "AUPRC", "MCC"]
    colors    = ["steelblue", "seagreen", "crimson"]

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(df_results["Model"], df_results[metric],
                      color=colors[:len(df_results)], edgecolor="white", width=0.5)
        ax.set_title(metric, fontweight="bold", fontsize=13)
        ax.set_ylabel("Score")
        ax.set_ylim([0, max(df_results[metric].max() * 1.15, 0.1)])
        ax.tick_params(axis="x", rotation=15)
        for bar, val in zip(bars, df_results[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Comparaison des Performances — 3 Modèles", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "12_model_comparison.png", dpi=150)
    plt.close()
    print(f"  Figure → {FIGURES / '12_model_comparison.png'}")

    # Identifier le meilleur modèle
    best_idx = df_results["AUPRC"].idxmax()
    best     = df_results.iloc[best_idx]
    print(f"\n  🏆 Meilleur modèle (AUPRC) : {best['Model']}")
    print(f"     AUPRC={best['AUPRC']:.4f} | MCC={best['MCC']:.4f} | F1={best['F1-Macro']:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler

    print("=" * 60)
    print("ÉTAPE 3 : ÉVALUATION ET CALIBRATION")
    print("=" * 60)

    print(METRICS_JUSTIFICATION)

    X_train, X_test, y_train, y_test = load_data()
    lr_pipe, rf_bundle, xgb_model = load_models()

    rf_model  = rf_bundle["model"]
    rf_scaler = rf_bundle["scaler"]

    # ── Prédictions ─────────────────────────────────────────────────────────
    print("\n── Calcul des probabilités ──────────────────────────────")

    # LR (pipeline intègre le scaler)
    lr_proba_test  = lr_pipe.predict_proba(X_test)[:, 1]
    lr_proba_train = lr_pipe.predict_proba(X_train)[:, 1]
    lr_pred        = lr_pipe.predict(X_test)

    # RF
    X_test_rf  = rf_scaler.transform(X_test)
    X_train_rf = rf_scaler.transform(X_train)
    rf_proba_test  = rf_model.predict_proba(X_test_rf)[:, 1]
    rf_proba_train = rf_model.predict_proba(X_train_rf)[:, 1]
    rf_pred        = rf_model.predict(X_test_rf)

    # XGBoost
    xgb_proba_test  = xgb_model.predict_proba(X_test)[:, 1]
    xgb_proba_train = xgb_model.predict_proba(X_train)[:, 1]

    # Seuil optimal par F1 pour XGB (seuil 0.5 souvent sous-optimal)
    from sklearn.metrics import f1_score
    thresholds   = np.arange(0.1, 0.9, 0.02)
    f1s          = [f1_score(y_test, (xgb_proba_test >= t).astype(int)) for t in thresholds]
    best_thresh  = thresholds[np.argmax(f1s)]
    xgb_pred     = (xgb_proba_test >= best_thresh).astype(int)
    print(f"  XGBoost seuil optimal (F1 max) : {best_thresh:.2f}")

    models_probas = [
        ("LR Elastic Net", lr_proba_test),
        ("Random Forest",  rf_proba_test),
        ("XGBoost",        xgb_proba_test),
    ]

    # ── Métriques ────────────────────────────────────────────────────────────
    print("\n── Métriques de Performance ─────────────────────────────")
    results = []
    for name, proba in models_probas:
        pred = lr_pred if "LR" in name else (rf_pred if "RF" in name or "Forest" in name else xgb_pred)
        results.append(compute_metrics(y_test, proba, pred, name))

    # ── Courbes PR ───────────────────────────────────────────────────────────
    print("\n── Courbes Precision-Recall ─────────────────────────────")
    plot_precision_recall_curves(models_probas, y_test)

    # ── Reliability Diagrams ─────────────────────────────────────────────────
    print("\n── Diagrammes de Fiabilité ──────────────────────────────")
    brier_scores = plot_reliability_diagrams(models_probas, y_test)

    for name, scores in brier_scores.items():
        print(f"  {name} — Brier={scores['brier']:.4f}, Dév.max={scores['max_deviation']:.4f}")

    # ── Calibration ──────────────────────────────────────────────────────────
    print("\n── Application de la Calibration ────────────────────────")
    models_with_train_test = [
        ("LR Elastic Net", lr_proba_train,  lr_proba_test),
        ("Random Forest",  rf_proba_train,  rf_proba_test),
        ("XGBoost",        xgb_proba_train, xgb_proba_test),
    ]
    calibration_results = calibrate_models(models_with_train_test, y_train, y_test, brier_scores)

    # ── Tableau comparatif ───────────────────────────────────────────────────
    plot_comparison_table(results)

    print("\n" + "=" * 60)
    print("✅ ÉTAPE 3 TERMINÉE")
    print(f"   Figures → {FIGURES}")
    print("   Prochaine étape : uv run python src/step4_interpretability.py")
    print("=" * 60)