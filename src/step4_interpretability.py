"""
ÉTAPE 4 : Interprétabilité
============================
SHAP (Shapley Additive Explanations) sur le meilleur modèle (XGBoost)
et comparaison avec LR Elastic Net (coefficients).

Visualisations :
- Summary plot (beeswarm) : importance globale des features
- Bar plot : importance moyenne |SHAP|
- Waterfall plot : explication d'une prédiction individuelle (fraude)
- Force plot : visualisation de la contribution de chaque feature
- Decision plot : chemin de décision pour plusieurs observations
- Dependence plots : interaction entre features clés
"""

import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")  # backend non-interactif

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DATA_PROC = BASE_DIR / "data" / "processed"
FIGURES   = BASE_DIR / "reports" / "figures"
MODELS    = BASE_DIR / "reports" / "models"


# ══════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT
# ══════════════════════════════════════════════════════════════════════════════

def load_all():
    X_train = pd.read_csv(DATA_PROC / "X_train.csv")
    X_test  = pd.read_csv(DATA_PROC / "X_test.csv")
    y_train = pd.read_csv(DATA_PROC / "y_train.csv").values.ravel()
    y_test  = pd.read_csv(DATA_PROC / "y_test.csv").values.ravel()
    feat_names = X_train.columns.tolist()

    xgb_model  = joblib.load(MODELS / "model3_xgb.pkl")
    lr_pipe    = joblib.load(MODELS / "model1_lr_elasticnet.pkl")
    rf_bundle  = joblib.load(MODELS / "model2_rf.pkl")

    return (X_train.values, X_test.values, y_train, y_test,
            feat_names, xgb_model, lr_pipe, rf_bundle)


# ══════════════════════════════════════════════════════════════════════════════
# 2. SHAP — XGBoost (TreeExplainer)
# ══════════════════════════════════════════════════════════════════════════════

def shap_xgboost(xgb_model, X_test, y_test, feat_names):
    import shap

    print("\n── SHAP — XGBoost (TreeExplainer) ──────────────────────")
    print("  Calcul des valeurs SHAP (sous-échantillon 1000 obs)...")

    # TreeExplainer : exact et rapide pour les modèles à base d'arbres
    explainer = shap.TreeExplainer(xgb_model)

    # Sous-échantillon stratifié pour la visualisation
    rng = np.random.RandomState(42)
    idx_fraud  = np.where(y_test == 1)[0]
    idx_normal = np.where(y_test == 0)[0]
    n_each = min(500, len(idx_fraud), len(idx_normal))

    sample_idx = np.concatenate([
        rng.choice(idx_fraud,  n_each, replace=False),
        rng.choice(idx_normal, n_each, replace=False)
    ])
    X_sample = X_test[sample_idx]
    y_sample = y_test[sample_idx]

    shap_values = explainer.shap_values(X_sample)
    # Pour classif binaire XGBoost : shap_values est un tableau 2D directement
    if isinstance(shap_values, list):
        sv = shap_values[1]  # classe 1 (fraude)
    else:
        sv = shap_values

    print(f"  Valeurs SHAP calculées : {sv.shape}")

    # ── A. Summary Plot (Beeswarm) ────────────────────────────────────────────
    print("  Génération summary plot (beeswarm)...")
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(sv, X_sample, feature_names=feat_names,
                      show=False, max_display=20, plot_type="dot")
    plt.title("SHAP — Summary Plot (Beeswarm)\nImpact des features sur la prédiction de fraude",
              fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(FIGURES / "13_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure → {FIGURES / '13_shap_beeswarm.png'}")

    # ── B. Bar Plot (Importance Globale |SHAP|) ───────────────────────────────
    print("  Génération bar plot importance globale...")
    mean_abs_shap = np.abs(sv).mean(axis=0)
    fi_shap = pd.DataFrame({"Feature": feat_names, "Mean |SHAP|": mean_abs_shap})
    fi_shap = fi_shap.sort_values("Mean |SHAP|", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    top_n = 15
    fi_top = fi_shap.head(top_n)
    bars = ax.barh(fi_top["Feature"][::-1], fi_top["Mean |SHAP|"][::-1],
                   color="crimson", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Valeur SHAP moyenne (|impact| sur la sortie du modèle)")
    ax.set_title(f"SHAP — Top {top_n} Features les Plus Influentes\n(XGBoost, classe Fraude)",
                 fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, fi_top["Mean |SHAP|"][::-1]):
        ax.text(bar.get_width() + max(fi_top["Mean |SHAP|"]) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES / "14_shap_bar_importance.png", dpi=150)
    plt.close()
    print(f"  Figure → {FIGURES / '14_shap_bar_importance.png'}")

    # Sauvegarder l'importance SHAP
    fi_shap.to_csv(DATA_PROC / "shap_importance.csv", index=False)

    # ── C. Waterfall — Cas Fraude Typique ─────────────────────────────────────
    print("  Génération waterfall plot (fraude typique)...")

    fraud_local_idx = np.where(y_sample == 1)[0]
    if len(fraud_local_idx) > 0:
        # Prendre la fraude avec la proba la plus haute (cas clair)
        probas = xgb_model.predict_proba(X_sample[fraud_local_idx])[:, 1]
        clearest_fraud = fraud_local_idx[np.argmax(probas)]

        shap_exp = shap.Explanation(
            values=sv[clearest_fraud],
            base_values=explainer.expected_value if not isinstance(explainer.expected_value, list)
                        else explainer.expected_value[1],
            data=X_sample[clearest_fraud],
            feature_names=feat_names,
        )
        fig, ax = plt.subplots(figsize=(10, 7))
        shap.waterfall_plot(shap_exp, max_display=15, show=False)
        plt.title(
            "SHAP Waterfall — Explication d'une Fraude Détectée\n"
            "Rouge = contribution vers fraude | Bleu = contribution vers normal",
            fontweight="bold", fontsize=11
        )
        plt.tight_layout()
        plt.savefig(FIGURES / "15_shap_waterfall_fraud.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Figure → {FIGURES / '15_shap_waterfall_fraud.png'}")

    # ── D. Waterfall — Cas Fraude Manquée (Faux Négatif) ─────────────────────
    print("  Génération waterfall plot (faux négatif)...")
    preds_sample = xgb_model.predict(X_sample)
    fn_idx = np.where((y_sample == 1) & (preds_sample == 0))[0]

    if len(fn_idx) > 0:
        fn_case = fn_idx[0]
        shap_exp_fn = shap.Explanation(
            values=sv[fn_case],
            base_values=explainer.expected_value if not isinstance(explainer.expected_value, list)
                        else explainer.expected_value[1],
            data=X_sample[fn_case],
            feature_names=feat_names,
        )
        fig, ax = plt.subplots(figsize=(10, 7))
        shap.waterfall_plot(shap_exp_fn, max_display=15, show=False)
        plt.title(
            "SHAP Waterfall — Fraude MANQUÉE (Faux Négatif)\n"
            "Pourquoi le modèle a prédit 'Normal' alors que c'est une fraude",
            fontweight="bold", fontsize=11, color="darkred"
        )
        plt.tight_layout()
        plt.savefig(FIGURES / "16_shap_waterfall_false_negative.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Figure → {FIGURES / '16_shap_waterfall_false_negative.png'}")
    else:
        print("  ℹ Aucun faux négatif dans le sous-échantillon")

    # ── E. Dependence Plots (top 2 features) ─────────────────────────────────
    print("  Génération dependence plots...")
    top_features = fi_shap.head(2)["Feature"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, feat in zip(axes, top_features):
        feat_idx = feat_names.index(feat)
        shap.dependence_plot(
            feat_idx, sv, X_sample,
            feature_names=feat_names,
            ax=ax, show=False, alpha=0.5
        )
        ax.set_title(f"SHAP Dependence — {feat}", fontweight="bold")

    plt.suptitle("SHAP Dependence Plots — Interaction Feature/Impact",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "17_shap_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure → {FIGURES / '17_shap_dependence.png'}")

    return sv, explainer, X_sample, y_sample, fi_shap


# ══════════════════════════════════════════════════════════════════════════════
# 3. SHAP — Random Forest (TreeExplainer)
# ══════════════════════════════════════════════════════════════════════════════

def shap_random_forest(rf_bundle, X_test, y_test, feat_names):
    import shap

    print("\n── SHAP — Random Forest (TreeExplainer) ─────────────────")
    rf_model  = rf_bundle["model"]
    rf_scaler = rf_bundle["scaler"]

    X_test_sc = rf_scaler.transform(X_test)

    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_test_sc), min(300, len(X_test_sc)), replace=False)
    X_sample = X_test_sc[sample_idx]

    explainer_rf = shap.TreeExplainer(rf_model)
    sv_rf = explainer_rf.shap_values(X_sample)

    # RF multiclass : sv_rf est une liste [classe0, classe1]
    if isinstance(sv_rf, list):
        sv_rf_fraud = sv_rf[1]
    else:
        sv_rf_fraud = sv_rf

    # ── Force 2D if needed ────────────────────────────────────────────────────
    if sv_rf_fraud.ndim == 3:
        sv_rf_fraud = sv_rf_fraud[:, :, 1]  # keep class 1 slice

    # ── Bar plot (mean |SHAP|) — clean and readable ───────────────────────────
    mean_abs = np.abs(sv_rf_fraud).mean(axis=0)
    fi_rf = pd.DataFrame({"Feature": feat_names, "Mean |SHAP|": mean_abs})
    fi_rf = fi_rf.sort_values("Mean |SHAP|", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(fi_rf["Feature"][::-1], fi_rf["Mean |SHAP|"][::-1],
                   color="steelblue", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Valeur SHAP moyenne (|impact| sur la sortie du modèle)")
    ax.set_title("SHAP — Random Forest\nImportance Globale (classe Fraude)",
                 fontweight="bold", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, fi_rf["Mean |SHAP|"][::-1]):
        ax.text(bar.get_width() + max(fi_rf["Mean |SHAP|"]) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES / "18_shap_rf_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure → {FIGURES / '18_shap_rf_importance.png'}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. COMPARAISON SHAP vs Coefficients LR
# ══════════════════════════════════════════════════════════════════════════════

def compare_interpretability(lr_pipe, fi_shap, feat_names):
    """
    Compare l'importance selon :
    - LR : |coeff| (après standardisation)
    - XGB : Mean |SHAP|
    """
    print("\n── Comparaison SHAP (XGB) vs Coefficients LR ───────────")

    coefs = lr_pipe.named_steps["lr"].coef_[0]
    fi_lr = pd.DataFrame({"Feature": feat_names, "LR |Coeff|": np.abs(coefs)})
    fi_lr = fi_lr.sort_values("LR |Coeff|", ascending=False)

    # Fusion
    fi_merged = fi_shap.merge(fi_lr, on="Feature")
    fi_merged["LR_rank"]   = fi_merged["LR |Coeff|"].rank(ascending=False)
    fi_merged["SHAP_rank"] = fi_merged["Mean |SHAP|"].rank(ascending=False)

    top = fi_merged.head(15)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # LR coefficients
    axes[0].barh(top.sort_values("LR |Coeff|")["Feature"],
                 top.sort_values("LR |Coeff|")["LR |Coeff|"],
                 color="steelblue", edgecolor="white")
    axes[0].set_title("LR Elastic Net — |Coefficient|", fontweight="bold")
    axes[0].set_xlabel("Valeur absolue du coefficient")

    # SHAP XGB
    axes[1].barh(top.sort_values("Mean |SHAP|")["Feature"],
                 top.sort_values("Mean |SHAP|")["Mean |SHAP|"],
                 color="crimson", edgecolor="white", alpha=0.85)
    axes[1].set_title("XGBoost — Mean |SHAP|", fontweight="bold")
    axes[1].set_xlabel("Valeur SHAP moyenne absolue")

    plt.suptitle("Comparaison Interprétabilité : LR vs XGBoost (Top 15 Features)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES / "19_lr_vs_shap_comparison.png", dpi=150)
    plt.close()
    print(f"  Figure → {FIGURES / '19_lr_vs_shap_comparison.png'}")

    # Corrélation des rankings
    rank_corr = fi_merged["LR_rank"].corr(fi_merged["SHAP_rank"], method="spearman")
    print(f"  Corrélation Spearman des classements (LR vs SHAP) : {rank_corr:.3f}")
    if rank_corr > 0.7:
        print("  ✅ Bonne cohérence entre les deux modèles")
    else:
        print("  ⚠ Les deux modèles capturent des patterns différents")


# ══════════════════════════════════════════════════════════════════════════════
# 5. RÉSUMÉ NARRATIF POUR LE RAPPORT
# ══════════════════════════════════════════════════════════════════════════════

def print_interpretability_summary(fi_shap):
    top5 = fi_shap.head(5)["Feature"].tolist()

    print("\n" + "="*60)
    print("RÉSUMÉ INTERPRÉTABILITÉ — À INTÉGRER DANS LE RAPPORT")
    print("="*60)
    print(f"""
Les 5 variables les plus influentes pour détecter une fraude sont :
{chr(10).join(f"  {i+1}. {f}" for i, f in enumerate(top5))}

Lecture des graphiques SHAP :
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Beeswarm (summary plot) :
  - Chaque point = une observation
  - Axe X = valeur SHAP (impact sur log-odds de fraude)
  - Couleur = valeur de la feature (rouge=élevée, bleu=basse)
  - Ex: si V14 élevée + SHAP négatif → V14 élevée réduit le risque de fraude

• Waterfall plot (cas individuel) :
  - Part de la valeur attendue (E[f(x)]) = probabilité moyenne de fraude
  - Chaque feature pousse vers + (rouge) ou - (bleu) la prédiction finale
  - Explique POURQUOI une transaction spécifique est flaggée

• Dependence plot :
  - Montre comment l'impact d'une feature varie selon sa valeur
  - La coloration révèle les interactions avec d'autres features

Note : Les composantes V1-V28 sont issues d'une PCA confidentialisée
par la banque. Leurs noms réels ne sont pas disponibles publiquement.
    """)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("ÉTAPE 4 : INTERPRÉTABILITÉ")
    print("=" * 60)

    (X_train, X_test, y_train, y_test,
     feat_names, xgb_model, lr_pipe, rf_bundle) = load_all()

    # SHAP XGBoost
    sv, explainer, X_sample, y_sample, fi_shap = shap_xgboost(
        xgb_model, X_test, y_test, feat_names
    )

    # SHAP Random Forest
    shap_random_forest(rf_bundle, X_test, y_test, feat_names)

    # Comparaison LR vs SHAP
    compare_interpretability(lr_pipe, fi_shap, feat_names)

    # Résumé
    print_interpretability_summary(fi_shap)

    print("\n" + "=" * 60)
    print("✅ ÉTAPE 4 TERMINÉE — PROJET COMPLET")
    print(f"   Toutes les figures → {FIGURES}")
    print(f"   Figures générées :")
    for f in sorted(FIGURES.glob("*.png")):
        print(f"     {f.name}")
    print("=" * 60)