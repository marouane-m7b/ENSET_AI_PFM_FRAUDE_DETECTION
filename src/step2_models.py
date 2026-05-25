"""
ÉTAPE 2 : Développement des Modèles
=====================================
Modèle 1 : Régression Logistique avec Pénalité Élastique (Elastic Net)
Modèle 2 : Random Forest + Analyse de Proximité (outliers de prédiction)
Modèle 3 : XGBoost avec Cost-Sensitive Learning + Optuna (Bayesian Search)
"""

import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DATA_PROC = BASE_DIR / "data" / "processed"
FIGURES   = BASE_DIR / "reports" / "figures"
MODELS    = BASE_DIR / "reports" / "models"
MODELS.mkdir(parents=True, exist_ok=True)


# ── Chargement des splits ──────────────────────────────────────────────────────
def load_splits():
    X_train = pd.read_csv(DATA_PROC / "X_train.csv").values
    X_test  = pd.read_csv(DATA_PROC / "X_test.csv").values
    y_train = pd.read_csv(DATA_PROC / "y_train.csv").values.ravel()
    y_test  = pd.read_csv(DATA_PROC / "y_test.csv").values.ravel()
    feat_names = pd.read_csv(DATA_PROC / "X_train.csv").columns.tolist()
    return X_train, X_test, y_train, y_test, feat_names


# ══════════════════════════════════════════════════════════════════════════════
# MODÈLE 1 : Régression Logistique — Elastic Net
# ══════════════════════════════════════════════════════════════════════════════

def model1_logistic_elasticnet(X_train, y_train, X_test, y_test, feat_names):
    """
    Régression Logistique avec pénalité Elastic Net (mélange L1+L2).
    
    Justification hyperparamètres :
    - solver='saga'    : seul solver supportant elasticnet + grands datasets
    - l1_ratio=0.5     : compromis L1 (sparsité/sélection) et L2 (régularisation douce)
    - C=0.1            : régularisation forte (inverse de lambda), robustesse sur données bruitées
    - class_weight='balanced' : compense le déséquilibre 577:1
    - max_iter=1000    : convergence assurée sur ~230k échantillons
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    print("\n" + "="*60)
    print("MODÈLE 1 : Régression Logistique Elastic Net")
    print("="*60)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            C=0.1,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
            n_jobs=-1,
        ))
    ])

    print("  Entraînement...")
    pipe.fit(X_train, y_train)

    # Coefficients (importance des features)
    coefs = pipe.named_steps["lr"].coef_[0]
    coef_df = pd.DataFrame({"Feature": feat_names, "Coefficient": coefs})
    coef_df["Abs"] = coef_df["Coefficient"].abs()
    coef_df = coef_df.sort_values("Abs", ascending=False)

    # Features mises à 0 par L1
    n_zero = (coefs == 0).sum()
    print(f"  Features éliminées par L1 (coeff=0) : {n_zero}/{len(coefs)}")
    print(f"  Top 5 features :\n{coef_df.head(5).to_string(index=False)}")

    # Plot coefficients
    fig, ax = plt.subplots(figsize=(10, 6))
    top = coef_df.head(15)
    colors = ["crimson" if c > 0 else "steelblue" for c in top["Coefficient"]]
    ax.barh(top["Feature"], top["Coefficient"], color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Régression Logistique — Top 15 Coefficients Elastic Net", fontweight="bold")
    ax.set_xlabel("Coefficient (valeur)")
    plt.tight_layout()
    plt.savefig(FIGURES / "05_lr_elasticnet_coeffs.png", dpi=150)
    plt.close()

    # Sauvegarde
    joblib.dump(pipe, MODELS / "model1_lr_elasticnet.pkl")
    print(f"  ✅ Modèle sauvegardé → {MODELS / 'model1_lr_elasticnet.pkl'}")
    print(f"  Figure → {FIGURES / '05_lr_elasticnet_coeffs.png'}")

    return pipe


# ══════════════════════════════════════════════════════════════════════════════
# MODÈLE 2 : Random Forest + Matrice de Proximité
# ══════════════════════════════════════════════════════════════════════════════

def compute_proximity_matrix(rf_model, X, batch_size=500):
    """
    Calcule la matrice de proximité (n×n) :
    proximity[i,j] = proportion d'arbres où i et j finissent dans la même feuille.
    Utilise un sous-échantillon pour limiter la mémoire.
    """
    n = len(X)
    proximity = np.zeros((n, n))
    n_trees = len(rf_model.estimators_)

    for tree in rf_model.estimators_:
        leaves = tree.apply(X)   # indice de feuille pour chaque obs
        # Vecteur bool : même feuille ?
        for i in range(n):
            same_leaf = (leaves == leaves[i])
            proximity[i] += same_leaf

    proximity /= n_trees
    np.fill_diagonal(proximity, 0)  # s'exclure soi-même
    return proximity


def model2_random_forest(X_train, y_train, X_test, y_test, feat_names):
    """
    Random Forest avec :
    - class_weight='balanced_subsample' : pondération par batch d'arbres
    - n_estimators=300 : stabilité des estimations de proximité
    - max_depth=12      : profondeur suffisante sans overfitting excessif
    - min_samples_leaf=5: régularisation, feuilles pas trop petites
    
    Puis analyse des outliers de prédiction via la matrice de proximité.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    print("\n" + "="*60)
    print("MODÈLE 2 : Random Forest + Analyse de Proximité")
    print("="*60)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        max_features="sqrt",       # sqrt(p) features par split : standard
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
        oob_score=True,
    )

    print("  Entraînement Random Forest (n=300 arbres)...")
    rf.fit(X_train_sc, y_train)
    print(f"  OOB Score (accuracy approx) : {rf.oob_score_:.4f}")

    # Importance des features
    fi = pd.DataFrame({"Feature": feat_names, "Importance": rf.feature_importances_})
    fi = fi.sort_values("Importance", ascending=False)
    print(f"\n  Top 5 features :\n{fi.head(5).to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(10, 6))
    fi_top = fi.head(15)
    ax.barh(fi_top["Feature"][::-1], fi_top["Importance"][::-1], color="seagreen", edgecolor="white")
    ax.set_title("Random Forest — Importance des Features (Top 15)", fontweight="bold")
    ax.set_xlabel("Mean Decrease in Impurity")
    plt.tight_layout()
    plt.savefig(FIGURES / "06_rf_feature_importance.png", dpi=150)
    plt.close()

    # ── Matrice de Proximité sur un sous-échantillon ──────────────────────────
    print("\n  Calcul de la matrice de proximité (sous-échantillon 300 obs)...")
    
    # Stratifié : 150 normales + 150 fraudes (si dispo)
    idx_fraud  = np.where(y_test == 1)[0]
    idx_normal = np.where(y_test == 0)[0]
    n_fraud    = min(150, len(idx_fraud))
    n_normal   = min(150, len(idx_normal))
    
    sample_idx = np.concatenate([
        np.random.RandomState(42).choice(idx_fraud,  n_fraud,  replace=False),
        np.random.RandomState(42).choice(idx_normal, n_normal, replace=False)
    ])
    
    X_sample = X_test_sc[sample_idx]
    y_sample = y_test[sample_idx]
    
    prox = compute_proximity_matrix(rf, X_sample)

    # ── Détection des outliers de prédiction ─────────────────────────────────
    # Score d'outlier = 1 - (proximité moyenne avec les obs de MÊME CLASSE)
    outlier_scores = np.zeros(len(X_sample))
    for i in range(len(X_sample)):
        same_class = np.where(y_sample == y_sample[i])[0]
        same_class = same_class[same_class != i]
        if len(same_class) > 0:
            outlier_scores[i] = 1 - prox[i, same_class].mean()

    # Visualisation : heatmap de proximité
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Trier par classe pour la heatmap
    sort_idx = np.argsort(y_sample)
    prox_sorted = prox[np.ix_(sort_idx, sort_idx)]
    y_sorted    = y_sample[sort_idx]

    im = axes[0].imshow(prox_sorted, cmap="viridis", aspect="auto")
    plt.colorbar(im, ax=axes[0])
    axes[0].set_title("Matrice de Proximité (triée par classe)", fontweight="bold")
    axes[0].set_xlabel("Index observation")
    axes[0].set_ylabel("Index observation")
    n_boundary = (y_sorted == 0).sum()
    axes[0].axvline(n_boundary, color="red", linewidth=1.5, linestyle="--", label="Frontière classes")
    axes[0].axhline(n_boundary, color="red", linewidth=1.5, linestyle="--")
    axes[0].legend(loc="upper right", fontsize=8)

    # Outlier scores par classe
    df_outliers = pd.DataFrame({
        "outlier_score": outlier_scores,
        "true_class": y_sample,
        "predicted_proba": rf.predict_proba(X_sample)[:, 1]
    })
    
    for cls, color, label in [(0, "steelblue", "Normal"), (1, "crimson", "Fraude")]:
        mask = df_outliers["true_class"] == cls
        axes[1].scatter(
            df_outliers.loc[mask, "predicted_proba"],
            df_outliers.loc[mask, "outlier_score"],
            c=color, alpha=0.7, label=label, edgecolors="white", s=40
        )
    
    # Annoter les top outliers
    top_outliers = df_outliers.nlargest(10, "outlier_score")
    for idx_o, row in top_outliers.iterrows():
        axes[1].annotate(
            f"cls={int(row['true_class'])}", 
            (row["predicted_proba"], row["outlier_score"]),
            fontsize=7, xytext=(5, 2), textcoords="offset points"
        )
    
    axes[1].set_xlabel("Probabilité prédite (Fraude)")
    axes[1].set_ylabel("Score d'Outlier de Proximité")
    axes[1].set_title("Outliers de Prédiction — Proximité vs Probabilité", fontweight="bold")
    axes[1].legend()
    axes[1].axvline(0.5, color="gray", linewidth=0.8, linestyle=":")
    
    plt.suptitle(
        "Analyse de Proximité Random Forest\n"
        "Score d'outlier élevé + proba ~0.5 → cas ambigus où le modèle hésite",
        fontsize=11
    )
    plt.tight_layout()
    plt.savefig(FIGURES / "07_rf_proximity_outliers.png", dpi=150)
    plt.close()

    # Analyse textuelle des outliers
    print(f"\n  ── Analyse des Outliers de Prédiction ─────────────")
    print(f"  Score moyen outlier (Normal) : {df_outliers[df_outliers.true_class==0]['outlier_score'].mean():.4f}")
    print(f"  Score moyen outlier (Fraude) : {df_outliers[df_outliers.true_class==1]['outlier_score'].mean():.4f}")
    print(f"\n  Top 5 outliers (score le plus élevé) :")
    print(top_outliers[["outlier_score","true_class","predicted_proba"]].head(5).to_string())
    print("""
  INTERPRÉTATION :
  → Un outlier à classe=1 (fraude) avec score élevé = transaction frauduleuse
    atypique, différente des autres fraudes connues → le modèle hésite (proba ~0.5)
  → Un outlier à classe=0 (normal) avec score élevé = transaction normale mais
    ressemblant à des fraudes → risque de faux positif
  → Ces cas sont utiles pour l'audit : ils méritent une revue manuelle
    """)

    # Sauvegarde
    joblib.dump({"model": rf, "scaler": scaler}, MODELS / "model2_rf.pkl")
    df_outliers.to_csv(DATA_PROC / "rf_outliers.csv", index=False)
    print(f"  ✅ Modèle sauvegardé → {MODELS / 'model2_rf.pkl'}")
    print(f"  Figure → {FIGURES / '07_rf_proximity_outliers.png'}")

    return rf, scaler


# ══════════════════════════════════════════════════════════════════════════════
# MODÈLE 3 : XGBoost — Cost-Sensitive + Optuna
# ══════════════════════════════════════════════════════════════════════════════

def model3_xgboost_optuna(X_train, y_train, X_test, y_test):
    """
    XGBoost avec :
    A) scale_pos_weight  : poids des gradients de la classe minoritaire
    B) Focal Loss custom : coût asymétrique (pénalise plus les faux négatifs)
    
    Optimisation par Optuna (TPE — Tree-structured Parzen Estimator).
    """
    import xgboost as xgb
    import optuna
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import average_precision_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print("\n" + "="*60)
    print("MODÈLE 3 : XGBoost + Cost-Sensitive + Optuna")
    print("="*60)

    # Ratio pour scale_pos_weight
    neg  = (y_train == 0).sum()
    pos  = (y_train == 1).sum()
    spw  = neg / pos
    print(f"  scale_pos_weight recommandé : {spw:.1f} (neg/pos = {neg}/{pos})")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # ── Stratégie A : scale_pos_weight ────────────────────────────────────────
    print("\n  [A] Optimisation avec scale_pos_weight via Optuna...")

    def objective_spw(trial):
        params = {
            # max_depth [3,10] : arbres peu profonds → généralisation (évite overfitting sur majorité)
            # valeurs > 10 sur données déséquilibrées = surapprentissage classe majoritaire
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            # learning_rate [0.01,0.3] : grand lr converge vite mais instable; petit lr + n_estimators élevé
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            # n_estimators [100,600] : dépend du lr; sera affiné par early stopping
            "n_estimators":     trial.suggest_int("n_estimators", 100, 600),
            # subsample [0.6,1.0] : stochastic boosting, réduit variance
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            # colsample_bytree [0.5,1.0] : similaire au max_features du RF, diversifié les arbres
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            # lambda (L2) [0.01,10] : régularisation des poids des feuilles
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.01, 10.0, log=True),
            # alpha (L1) [0.0,5] : encourage la sparsité
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 5.0),
            # min_child_weight [1,20] : min somme des poids dans une feuille; élevé = plus de régularisation
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", spw * 0.5, spw * 2.0),
            "eval_metric":      "aucpr",
            "use_label_encoder": False,
            "random_state":     42,
            "n_jobs":           -1,
            "verbosity":        0,
        }
        scores = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            Xtr, Xval = X_train[tr_idx], X_train[val_idx]
            ytr, yval = y_train[tr_idx], y_train[val_idx]
            m = xgb.XGBClassifier(**params)
            m.fit(Xtr, ytr, eval_set=[(Xval, yval)],
                  verbose=False)
            proba = m.predict_proba(Xval)[:, 1]
            scores.append(average_precision_score(yval, proba))
        return np.mean(scores)

    study_spw = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="xgb_scale_pos_weight"
    )
    study_spw.optimize(objective_spw, n_trials=40, show_progress_bar=True)

    best_spw = study_spw.best_params
    print(f"\n  Meilleurs hyperparamètres (SPW) :\n  {best_spw}")
    print(f"  Meilleur AUPRC CV : {study_spw.best_value:.4f}")

    # ── Stratégie B : Focal Loss custom ───────────────────────────────────────
    print("\n  [B] Optimisation avec Focal Loss custom via Optuna...")

    def focal_loss_objective(y_pred, dtrain, gamma=2.0, alpha=0.75):
        """
        Focal Loss : réduit le poids des exemples bien classifiés (faciles)
        et se concentre sur les cas difficiles (fraudes rares).
        gamma : facteur de focalisation (>0 réduit la perte des exemples faciles)
        alpha : poids de la classe positive (fraude)
        
        Gradient et Hessian calculés manuellement pour XGBoost custom obj.
        """
        y_true = dtrain.get_label()
        sigma  = 1 / (1 + np.exp(-y_pred))     # sigmoid

        # pt : probabilité de la vraie classe
        pt = np.where(y_true == 1, sigma, 1 - sigma)
        at = np.where(y_true == 1, alpha, 1 - alpha)

        # Gradient de la Focal Loss
        grad = at * (gamma * (1 - pt)**gamma * (sigma - y_true)
                     - (1 - pt)**(gamma+1) * (y_true - sigma*(1-gamma*(sigma-y_true))))
        # Approximation du Hessian (positif)
        hess = at * (1 - pt)**gamma * sigma * (1 - sigma) * (
            gamma**2 * (sigma - y_true)**2 + (1 - pt) * (1 - 2*sigma*(1-sigma))
        )
        hess = np.maximum(hess, 1e-6)  # éviter 0
        return grad, hess

    def objective_focal(trial):
        params = {
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators":     trial.suggest_int("n_estimators", 100, 600),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.01, 10.0, log=True),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 5.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            # gamma focal [1,5] : plus élevé = focalisation accrue sur exemples difficiles
            "focal_gamma":      trial.suggest_float("focal_gamma", 1.0, 5.0),
            # alpha focal [0.5,0.95] : poids classe fraude dans la focal loss
            "focal_alpha":      trial.suggest_float("focal_alpha", 0.5, 0.95),
            "random_state":     42,
            "n_jobs":           -1,
        }
        focal_gamma = params.pop("focal_gamma")
        focal_alpha = params.pop("focal_alpha")

        import functools
        obj_fn = functools.partial(focal_loss_objective,
                                   gamma=focal_gamma, alpha=focal_alpha)

        scores = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            Xtr, Xval = X_train[tr_idx], X_train[val_idx]
            ytr, yval = y_train[tr_idx], y_train[val_idx]
            dtrain_fold = xgb.DMatrix(Xtr, label=ytr)
            dval_fold   = xgb.DMatrix(Xval, label=yval)
            booster = xgb.train(
                {**params, "verbosity": 0},
                dtrain_fold,
                num_boost_round=params.get("n_estimators", 200),
                obj=obj_fn,
                evals=[(dval_fold, "val")],
                verbose_eval=False,
            )
            raw_pred = booster.predict(dval_fold)
            proba = 1 / (1 + np.exp(-raw_pred))   # sigmoid sur sortie brute
            scores.append(average_precision_score(yval, proba))
        return np.mean(scores)

    study_focal = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="xgb_focal_loss"
    )
    study_focal.optimize(objective_focal, n_trials=30, show_progress_bar=True)

    best_focal = study_focal.best_params
    print(f"\n  Meilleurs hyperparamètres (Focal) :\n  {best_focal}")
    print(f"  Meilleur AUPRC CV : {study_focal.best_value:.4f}")

    # ── Graphiques de convergence Optuna ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, study, label in zip(
        axes,
        [study_spw, study_focal],
        ["scale_pos_weight", "Focal Loss"]
    ):
        trials_df = study.trials_dataframe()
        ax.plot(trials_df["number"], trials_df["value"], "o-", markersize=3,
                alpha=0.6, label="AUPRC trial", color="steelblue")
        best_so_far = trials_df["value"].cummax()
        ax.plot(trials_df["number"], best_so_far, "r-", linewidth=2, label="Meilleur cumulé")
        ax.set_xlabel("Numéro du Trial")
        ax.set_ylabel("AUPRC (CV)")
        ax.set_title(f"Convergence Optuna — XGBoost {label}", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES / "08_optuna_convergence.png", dpi=150)
    plt.close()
    print(f"  Figure convergence Optuna → {FIGURES / '08_optuna_convergence.png'}")

    # ── Entraînement final avec meilleurs params (SPW) ────────────────────────
    print("\n  Entraînement final (scale_pos_weight — meilleurs params)...")
    best_spw_clean = {k: v for k, v in best_spw.items()
                      if k not in ["focal_gamma", "focal_alpha"]}
    final_xgb = xgb.XGBClassifier(
        **best_spw_clean,
        eval_metric="aucpr",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    final_xgb.fit(X_train, y_train)

    joblib.dump(final_xgb, MODELS / "model3_xgb.pkl")
    print(f"  ✅ Modèle XGBoost sauvegardé → {MODELS / 'model3_xgb.pkl'}")

    # Sauvegarder les études Optuna
    study_spw.trials_dataframe().to_csv(DATA_PROC / "optuna_study_spw.csv", index=False)
    study_focal.trials_dataframe().to_csv(DATA_PROC / "optuna_study_focal.csv", index=False)

    return final_xgb, study_spw, study_focal


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("ÉTAPE 2 : DÉVELOPPEMENT DES MODÈLES")
    print("=" * 60)

    X_train, X_test, y_train, y_test, feat_names = load_splits()
    print(f"  Train : {X_train.shape}, Test : {X_test.shape}")

    # Modèle 1
    lr_pipe = model1_logistic_elasticnet(X_train, y_train, X_test, y_test, feat_names)

    # Modèle 2
    rf_model, rf_scaler = model2_random_forest(X_train, y_train, X_test, y_test, feat_names)

    # Modèle 3
    xgb_model, study_spw, study_focal = model3_xgboost_optuna(X_train, y_train, X_test, y_test)

    print("\n" + "=" * 60)
    print("✅ ÉTAPE 2 TERMINÉE")
    print(f"   Modèles → {MODELS}")
    print(f"   Figures → {FIGURES}")
    print("   Prochaine étape : uv run python src/step3_evaluation.py")
    print("=" * 60)