"""
explain.py
----------
Interpretabilite des predictions via SHAP (SHapley Additive exPlanations).

Choix methodologique : SHAP plutot que LIME.
SHAP offre une decomposition additive exacte (base_value + somme des
contributions = prediction), une coherence theorique plus forte (valeurs
de Shapley issues de la theorie des jeux) et un explainer dedie et exact
pour les modeles lineaires (LinearExplainer) et les arbres (TreeExplainer),
ce qui est preferable a LIME (approximation locale par echantillonnage,
moins stable) pour ElasticNet et GBM. Pour le MLP, KernelExplainer est
utilise (model-agnostic) ; le tres petit nombre d'observations (n=52)
rend son cout de calcul negligeable en pratique.
"""

import numpy as np
import pandas as pd
import shap

import pipeline as pl

# Traduction des noms de variables (bruts ou encodes) vers un libelle lisible
FRIENDLY_LABELS = {
    "Apparitions": "Nombre de matchs joues",
    "Minutes": "Minutes jouees (saison)",
    "Minutes_Par_Apparition": "Minutes moyennes par match",
    "Buts": "Buts marques",
    "Passes_Decisives": "Passes decisives",
    "Contributions_But": "Contributions offensives (buts+passes)",
    "Buts_Par_90": "Buts par 90 minutes",
    "Passes_Decisives_Par_90": "Passes decisives par 90 minutes",
    "Contributions_But_Par_90": "Contributions offensives par 90 minutes",
    "Minutes_Par_But": "Minutes necessaires par but",
    "Minutes_Par_Passe_Decisive": "Minutes necessaires par passe decisive",
    "Cartons_Jaunes": "Cartons jaunes",
    "Cartons_Rouges": "Cartons rouges",
    "Score_Discipline": "Score de discipline",
    "Clean_Sheets": "Matchs sans encaisser",
    "Pourcentage_Clean_Sheets": "Pourcentage de clean sheets",
}


def friendly_label(raw_name: str) -> str:
    """Traduit un nom de variable (y compris une modalite encodee type
    'Groupe_Poste_MIL') en libelle lisible par un non-technicien."""
    if raw_name in FRIENDLY_LABELS:
        return FRIENDLY_LABELS[raw_name]
    if raw_name.startswith("Groupe_Poste_"):
        return f"Poste = {raw_name.replace('Groupe_Poste_', '')}"
    if raw_name.startswith("Categorie_Discipline_"):
        return f"Discipline = {raw_name.replace('Categorie_Discipline_', '').replace('_', ' ')}"
    return raw_name.replace("_", " ")


def _get_transformed(pipeline_obj, X_df: pd.DataFrame) -> np.ndarray:
    prep = pipeline_obj.named_steps["prep"]
    return prep.transform(X_df)


def build_explainer(pipeline_obj, model_name: str, X_train_df: pd.DataFrame):
    """Construit l'explainer SHAP le plus adapte au type de modele."""
    model = pipeline_obj.named_steps["model"]
    X_train_t = _get_transformed(pipeline_obj, X_train_df)

    if model_name == "GBM":
        return shap.TreeExplainer(model)
    elif model_name == "ElasticNet":
        return shap.LinearExplainer(model, X_train_t)
    else:  # MLP -> model-agnostic, echantillon de fond reduit (n petit -> rapide)
        background_n = min(20, len(X_train_t))
        background = shap.sample(X_train_t, background_n) if len(X_train_t) > background_n else X_train_t
        return shap.KernelExplainer(model.predict, background)


def explain_single_prediction(pipeline_obj, model_name: str, X_train_df: pd.DataFrame, row_df: pd.DataFrame,
                               num_features: list = None, cat_features: list = None):
    """
    Explique une prediction individuelle.
    num_features/cat_features : listes explicites du schema actif (football
    par defaut si non precisees), pour que les libelles SHAP correspondent
    bien aux variables reellement utilisees par le modele.
    Retourne (df_contributions, base_value, prediction) ou :
      - df_contributions : DataFrame trie par |contribution| decroissante,
        colonnes ['Variable', 'Libelle', 'Contribution']
      - base_value : valeur de reference (prediction moyenne du modele)
      - prediction : somme(base_value + contributions) == prediction du modele
    """
    explainer = build_explainer(pipeline_obj, model_name, X_train_df)
    x_t = _get_transformed(pipeline_obj, row_df)

    if model_name == "MLP":
        shap_values = explainer.shap_values(x_t, nsamples=100, silent=True)
    else:
        shap_values = explainer.shap_values(x_t)

    shap_values = np.array(shap_values).reshape(-1)

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.array(base_value).reshape(-1)[0])
    else:
        base_value = float(base_value)

    feature_names = pl.get_encoded_feature_names(pipeline_obj.named_steps["prep"], num_features, cat_features)
    df_contrib = pd.DataFrame({
        "Variable": feature_names,
        "Libelle": [friendly_label(n) for n in feature_names],
        "Contribution": shap_values,
    })
    df_contrib["Abs"] = df_contrib["Contribution"].abs()
    df_contrib = df_contrib.sort_values("Abs", ascending=False).drop(columns="Abs").reset_index(drop=True)

    prediction = float(base_value + shap_values.sum())
    return df_contrib, base_value, prediction


def top_factors_sentences(df_contrib: pd.DataFrame, n: int = 3) -> tuple:
    """Genere des phrases simples pour les facteurs qui augmentent / diminuent le plus la note."""
    positifs = df_contrib[df_contrib["Contribution"] > 0].head(n)
    negatifs = df_contrib[df_contrib["Contribution"] < 0].sort_values("Contribution").head(n)

    phrases_pos = [f"{row['Libelle']} (+{row['Contribution']:.2f})" for _, row in positifs.iterrows()]
    phrases_neg = [f"{row['Libelle']} ({row['Contribution']:.2f})" for _, row in negatifs.iterrows()]
    return phrases_pos, phrases_neg
