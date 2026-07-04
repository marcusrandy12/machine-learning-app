"""
pipeline.py
------------
Chaine de traitement complete pour le projet Premier League 2023/24.
Contient : chargement des donnees, definition des features, encodage,
standardisation, separation train/test, entrainement et evaluation
de 3 algorithmes (ElasticNet, Gradient Boosting, MLP).

Toutes les fonctions sont concues pour etre appelees depuis Streamlit
avec mise en cache (st.cache_data / st.cache_resource).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 1. DEFINITION DES VARIABLES
# ---------------------------------------------------------------------

TARGET = "Note_Efficacite"

# Variables numeriques retenues comme features du modele
NUM_FEATURES = [
    "Apparitions",
    "Minutes",
    "Minutes_Par_Apparition",
    "Buts",
    "Passes_Decisives",
    "Contributions_But",
    "Buts_Par_90",
    "Passes_Decisives_Par_90",
    "Contributions_But_Par_90",
    "Minutes_Par_But",
    "Minutes_Par_Passe_Decisive",
    "Cartons_Jaunes",
    "Cartons_Rouges",
    "Score_Discipline",
    "Clean_Sheets",
    "Pourcentage_Clean_Sheets",
]

# Variables categorielles retenues (encodage dummy)
CAT_FEATURES = ["Groupe_Poste", "Categorie_Discipline"]

ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

# Colonnes explicitement EXCLUES du modele, avec justification :
#  - Rang_* et Categorie_Performance : derivees directement (ou quasi
#    parfaitement correlees) de la variable cible -> fuite de donnees (data leakage)
#  - Saison / Competition / Nom_Championnat / Niveau_Championnat / Pays /
#    Date_Collecte_Donnees : constantes sur tout le dataset -> aucune information
#  - Equipe : 15 modalites pour seulement 52 observations -> encodee, elle
#    exploserait le nombre de colonnes par rapport au nombre de lignes
#    (risque fort de sur-apprentissage). Conservee uniquement a titre
#    d'affichage / filtre, jamais comme feature.
EXCLUDED_COLUMNS = {
    "Rang_Buts": "Fuite de donnees (derive du classement lie a la cible)",
    "Rang_Passes_Decisives": "Fuite de donnees",
    "Rang_Contributions_But": "Fuite de donnees",
    "Rang_Clean_Sheets": "Fuite de donnees",
    "Rang_Efficacite": "Fuite de donnees directe (corr. = -0.98 avec la cible)",
    "Categorie_Performance": "Categorie construite a partir de la cible elle-meme",
    "Saison": "Constante (2023/24 uniquement)",
    "Competition": "Constante (Premier League uniquement)",
    "Nom_Championnat": "Constante",
    "Niveau_Championnat": "Constante",
    "Pays": "Constante / non pertinent",
    "Date_Collecte_Donnees": "Metadonnee technique, non pertinente",
    "Equipe": "15 modalites pour 52 lignes -> risque de sur-apprentissage (p proche de n)",
    "Poste": "Redondant avec Groupe_Poste (version plus fine, moins de recul statistique)",
}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def get_feature_matrix(df: pd.DataFrame, target: str = None, num_features: list = None, cat_features: list = None):
    target = target or TARGET
    num_features = num_features if num_features is not None else NUM_FEATURES
    cat_features = cat_features if cat_features is not None else CAT_FEATURES
    X = df[list(num_features) + list(cat_features)].copy()
    y = df[target].copy()
    return X, y


# ---------------------------------------------------------------------
# 2. PRETRAITEMENT (encodage + standardisation)
# ---------------------------------------------------------------------

def build_preprocessor(num_features: list = None, cat_features: list = None) -> ColumnTransformer:
    """
    ColumnTransformer combinant :
      - StandardScaler sur les variables numeriques (moyenne=0, ecart-type=1)
      - OneHotEncoder (dummy encoding, drop='first' pour eviter le piege
        de la variable factice / multicolinearite parfaite) sur les
        variables categorielles.
    Integre dans un Pipeline, il est re-ajuste a chaque fold de validation
    croisee -> aucune fuite d'information entre train et test.

    num_features/cat_features : listes explicites, ou None pour utiliser
    le schema football par defaut (NUM_FEATURES/CAT_FEATURES).
    """
    num_features = list(num_features) if num_features is not None else NUM_FEATURES
    cat_features = list(cat_features) if cat_features is not None else CAT_FEATURES
    transformers = [("num", StandardScaler(), num_features)]
    if cat_features:
        transformers.append(
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_features)
        )
    return ColumnTransformer(transformers=transformers)


def get_encoded_feature_names(preprocessor: ColumnTransformer, num_features: list = None, cat_features: list = None):
    """Retourne les noms de colonnes apres transformation (pour l'affichage)."""
    num_features = list(num_features) if num_features is not None else NUM_FEATURES
    cat_features = list(cat_features) if cat_features is not None else CAT_FEATURES
    if not cat_features:
        return num_features
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(cat_features))
    return num_features + cat_names


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


# ---------------------------------------------------------------------
# 3. ENTRAINEMENT DES 3 MODELES (GridSearchCV, validation croisee)
# ---------------------------------------------------------------------

MODEL_GRIDS = {
    "ElasticNet": {
        "estimator": ElasticNet(max_iter=10000, random_state=42),
        "param_grid": {
            "model__alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0],
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        },
    },
    "GBM": {
        "estimator": GradientBoostingRegressor(random_state=42),
        "param_grid": {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [2, 3],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
        },
    },
    "MLP": {
        "estimator": MLPRegressor(max_iter=3000, random_state=42, early_stopping=True),
        "param_grid": {
            "model__hidden_layer_sizes": [(8,), (16, 8), (16,)],
            "model__alpha": [0.001, 0.01, 0.1],
            "model__learning_rate_init": [0.001, 0.01],
        },
    },
}

MODEL_LABELS = {
    "ElasticNet": "Regression ElasticNet (L1 + L2)",
    "GBM": "Gradient Boosting (arbres de decision)",
    "MLP": "Reseau de neurones MLP (Deep Learning)",
}


def train_all_models(X_train, y_train, X_test, y_test, num_features: list = None, cat_features: list = None,
                      n_splits: int = 5, random_state: int = 42):
    """
    Entraine les 3 modeles via GridSearchCV (validation croisee K-Fold),
    puis les evalue sur l'ensemble de test.
    Retourne un dict {nom_modele: {pipeline, best_params, cv_r2, metrics_test}}
    """
    n_splits = max(2, min(n_splits, len(X_train) // 3)) if len(X_train) < 5 * n_splits else n_splits
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results = {}
    for name, cfg in MODEL_GRIDS.items():
        pipe = Pipeline([("prep", build_preprocessor(num_features, cat_features)), ("model", cfg["estimator"])])
        gs = GridSearchCV(
            pipe, cfg["param_grid"], cv=kf, scoring="r2", n_jobs=-1, refit=True
        )
        gs.fit(X_train, y_train)

        pred_test = gs.predict(X_test)
        pred_train = gs.predict(X_train)

        metrics_test = {
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred_test))),
            "MAE": float(mean_absolute_error(y_test, pred_test)),
            "R2": float(r2_score(y_test, pred_test)),
        }
        metrics_train = {
            "RMSE": float(np.sqrt(mean_squared_error(y_train, pred_train))),
            "MAE": float(mean_absolute_error(y_train, pred_train)),
            "R2": float(r2_score(y_train, pred_train)),
        }

        results[name] = {
            "pipeline": gs.best_estimator_,
            "best_params": gs.best_params_,
            "cv_r2_mean": float(gs.best_score_),
            "metrics_test": metrics_test,
            "metrics_train": metrics_train,
            "pred_test": pred_test,
        }

    return results


def get_best_model_name(results: dict) -> str:
    """Le meilleur modele = celui avec le R2 test le plus eleve."""
    return max(results.keys(), key=lambda k: results[k]["metrics_test"]["R2"])


def predict_one(pipeline, row_dict: dict, all_features: list = None) -> float:
    """Predit la variable cible pour une seule observation (dict de features brutes)."""
    all_features = list(all_features) if all_features is not None else ALL_FEATURES
    row_df = pd.DataFrame([row_dict])[all_features]
    return float(pipeline.predict(row_df)[0])


def get_elasticnet_coefficients(results: dict, num_features: list = None, cat_features: list = None):
    """Extrait les coefficients d'ElasticNet avec leurs noms de variables (encodees)."""
    pipe = results["ElasticNet"]["pipeline"]
    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]
    names = get_encoded_feature_names(prep, num_features, cat_features)
    coefs = model.coef_
    df_coef = pd.DataFrame({"Variable": names, "Coefficient": coefs})
    df_coef["Abs"] = df_coef["Coefficient"].abs()
    df_coef = df_coef.sort_values("Abs", ascending=False).drop(columns="Abs")
    return df_coef


def get_gbm_feature_importance(results: dict, num_features: list = None, cat_features: list = None):
    pipe = results["GBM"]["pipeline"]
    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]
    names = get_encoded_feature_names(prep, num_features, cat_features)
    importances = model.feature_importances_
    df_imp = pd.DataFrame({"Variable": names, "Importance": importances})
    df_imp = df_imp.sort_values("Importance", ascending=False)
    return df_imp


# ---------------------------------------------------------------------
# 4. IMPORT D'UN NOUVEAU JEU DE DONNEES (sidebar)
# ---------------------------------------------------------------------

IDENTITY_COLUMNS = ["Joueur", "Equipe", "Poste"]
REQUIRED_COLUMNS = set(NUM_FEATURES) | set(CAT_FEATURES) | {TARGET} | set(IDENTITY_COLUMNS)
MIN_ROWS = 15  # en dessous, un split train/test + validation croisee n'a plus de sens


def validate_uploaded_dataset(df_new: pd.DataFrame):
    """
    Verifie qu'un CSV importe par l'utilisateur respecte le schema attendu par le pipeline.
    Retourne (est_valide: bool, message: str, dataframe_nettoye ou None).
    """
    missing = REQUIRED_COLUMNS - set(df_new.columns)
    if missing:
        return (
            False,
            "Colonnes manquantes dans le fichier : " + ", ".join(sorted(missing)) +
            ". Le fichier doit suivre le meme format que Premier_League_fr.csv.",
            None,
        )

    if len(df_new) < MIN_ROWS:
        return (
            False,
            f"Le fichier ne contient que {len(df_new)} ligne(s) ; au moins {MIN_ROWS} sont "
            "necessaires pour entrainer et valider un modele de maniere fiable.",
            None,
        )

    df_clean = df_new.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    dropped = len(df_new) - len(df_clean)

    if len(df_clean) < MIN_ROWS:
        return (
            False,
            f"Trop de lignes incompletes : seulement {len(df_clean)} ligne(s) exploitable(s) "
            f"apres nettoyage (minimum {MIN_ROWS}).",
            None,
        )

    for col in NUM_FEATURES:
        if not pd.api.types.is_numeric_dtype(df_clean[col]):
            return (
                False,
                f"La colonne '{col}' devrait etre numerique mais contient des valeurs non numeriques.",
                None,
            )

    msg = "Fichier valide."
    if dropped:
        msg += f" {dropped} ligne(s) contenant des valeurs manquantes ont ete ignorees."
    return True, msg, df_clean.reset_index(drop=True)


# ---------------------------------------------------------------------
# 5. NETTOYAGE UNIFIE : doublons, valeurs manquantes, valeurs aberrantes
# ---------------------------------------------------------------------

def clean_dataset(df: pd.DataFrame, target: str, num_features: list, cat_features: list,
                   identity_col: str = None, cap_outliers: bool = False, iqr_factor: float = 1.5):
    """
    Nettoyage final applique uniformement a tout jeu de donnees actif
    (par defaut ou importe), une fois le schema connu :
      1. Doublons stricts (toutes colonnes identiques) -> supprimes.
      2. Doublons d'identite (meme nom, statistiques differentes) -> signales
         mais PAS supprimes automatiquement (peut etre un homonyme legitime,
         ou un vrai doublon a trancher manuellement).
      3. Valeurs manquantes sur les colonnes reellement utilisees par le
         modele (cible + features) -> lignes supprimees.
      4. Valeurs aberrantes (methode IQR, facteur 1.5 par defaut) -> toujours
         DETECTEES et signalees ; plafonnees (winsorisation) uniquement si
         `cap_outliers=True`. Choix volontaire : dans un contexte sportif,
         une valeur extreme est souvent une performance reelle exceptionnelle
         (ex. 27 buts sur une saison) et non une erreur de saisie -> la
         suppression automatique et silencieuse serait trompeuse.

    Retourne (df_nettoye, rapport: dict).
    """
    df_work = df.copy()
    n_initial = len(df_work)

    relevant_cols = [c for c in ([target] + list(num_features) + list(cat_features)) if c in df_work.columns]

    # 1. Doublons stricts
    n_duplicates = int(df_work.duplicated().sum())
    df_work = df_work.drop_duplicates().reset_index(drop=True)

    # 2. Doublons d'identite (signales seulement)
    identity_duplicates = []
    if identity_col and identity_col in df_work.columns:
        dup_mask = df_work[identity_col].duplicated(keep=False)
        identity_duplicates = sorted(df_work.loc[dup_mask, identity_col].astype(str).unique().tolist())

    # 3. Valeurs manquantes sur les colonnes pertinentes
    n_before_na = len(df_work)
    df_work = df_work.dropna(subset=relevant_cols).reset_index(drop=True)
    n_missing_dropped = n_before_na - len(df_work)

    # 4. Valeurs aberrantes (IQR) : detection systematique, capping optionnel
    outliers_report = {}
    for col in num_features:
        if col not in df_work.columns or df_work[col].nunique() < 5:
            continue
        q1, q3 = df_work[col].quantile(0.25), df_work[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
        mask = (df_work[col] < lower) | (df_work[col] > upper)
        n_out = int(mask.sum())
        if n_out > 0:
            outliers_report[col] = {
                "count": n_out,
                "lower": float(lower),
                "upper": float(upper),
                "examples": df_work.loc[mask, col].round(2).tolist()[:5],
            }
            if cap_outliers:
                df_work[col] = df_work[col].clip(lower=lower, upper=upper)

    report = {
        "n_initial": n_initial,
        "n_duplicates_removed": n_duplicates,
        "identity_duplicates": identity_duplicates,
        "n_missing_dropped": int(n_missing_dropped),
        "n_final": len(df_work),
        "outliers": outliers_report,
        "outliers_capped": cap_outliers,
    }
    return df_work, report
