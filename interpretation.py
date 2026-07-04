"""
interpretation.py
------------------
Moteur de commentaires et de recommandations de recrutement.
Approche : regles fondees sur les donnees (quantiles empiriques du
dataset d'entrainement), jamais de seuils arbitraires codes en dur.
Cela permet a l'appli de rester coherente si le dataset change.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. BANDES DE PERFORMANCE (calculees depuis les quantiles observes)
# ---------------------------------------------------------------------

def build_performance_bands(y_train: pd.Series) -> dict:
    """
    Construit 5 bandes de performance a partir des quantiles empiriques
    de la Note_Efficacite observee dans le jeu d'entrainement.
    (20e, 40e, 60e, 80e percentiles -> 5 tranches)
    """
    q20, q40, q60, q80 = y_train.quantile([0.20, 0.40, 0.60, 0.80]).values
    return {
        "q20": float(q20),
        "q40": float(q40),
        "q60": float(q60),
        "q80": float(q80),
    }


def classify_note(value: float, bands: dict) -> tuple:
    """Retourne (label, couleur, description courte) pour une note donnee."""
    if value >= bands["q80"]:
        return (
            "Classe mondiale",
            "#1a7a3c",
            "Parmi les 20% de joueurs les plus efficaces du championnat.",
        )
    elif value >= bands["q60"]:
        return (
            "Elite",
            "#3d9e5e",
            "Nettement au-dessus de la moyenne du championnat.",
        )
    elif value >= bands["q40"]:
        return (
            "Excellent / Solide",
            "#d9a441",
            "Dans la moyenne haute, contribution fiable.",
        )
    elif value >= bands["q20"]:
        return (
            "Bon",
            "#d97b3d",
            "Contribution correcte mais perfectible.",
        )
    else:
        return (
            "En developpement",
            "#c0392b",
            "Efficacite encore limitee sur cet echantillon de comparaison.",
        )


# ---------------------------------------------------------------------
# 2. COMMENTAIRE AUTOMATIQUE POUR UN JOUEUR (reel ou simule)
# ---------------------------------------------------------------------

def percentile_of(value: float, series: pd.Series) -> float:
    """Percentile (0-100) de `value` par rapport a la distribution `series`."""
    return float((series < value).mean() * 100)


def generate_commentary(
    stats: dict,
    prediction: float,
    df_reference: pd.DataFrame,
    bands: dict,
    position: str,
) -> dict:
    """
    Genere un commentaire structure pour un joueur (reel ou simule).
    `stats` : dict des variables brutes du joueur.
    `df_reference` : dataset complet (pour comparer aux pairs du meme poste).
    Retourne un dict avec label, forces, faiblesses, texte de synthese,
    et une recommandation de recrutement.
    """
    label, color, desc = classify_note(prediction, bands)

    # Comparaison au sein du meme groupe de poste uniquement (plus pertinent
    # pour un attaquant de se comparer a des attaquants, etc.)
    peers = df_reference[df_reference["Groupe_Poste"] == position]
    if len(peers) < 3:
        peers = df_reference  # fallback si trop peu de pairs au meme poste

    forces = []
    faiblesses = []

    check_metrics = [
        ("Score_Discipline", "score de discipline", False, "tres favorable (peu de cartons)", "plus eleve que la moyenne (vigilance disciplinaire)"),
    ]
    # Metriques offensives : pertinentes uniquement pour les joueurs de champ
    # non-gardiens (comparer un gardien a ses pairs sur les passes decisives
    # n'a pas de sens footballistique).
    if position != "GAR":
        check_metrics += [
            ("Buts_Par_90", "buts par 90 minutes", True, "nettement au-dessus de la moyenne", "en retrait par rapport a la moyenne"),
            ("Passes_Decisives_Par_90", "passes decisives par 90 minutes", True, "nettement au-dessus de la moyenne", "en retrait par rapport a la moyenne"),
            ("Contributions_But_Par_90", "contributions offensives par 90 minutes", True, "nettement au-dessus de la moyenne", "en retrait par rapport a la moyenne"),
        ]
    # Clean sheets : pertinent uniquement pour defenseurs et gardiens.
    if position in ("DEF", "GAR"):
        check_metrics += [
            ("Pourcentage_Clean_Sheets", "pourcentage de clean sheets", True, "nettement au-dessus de la moyenne", "en retrait par rapport a la moyenne"),
        ]

    for col, label_fr, higher_is_better, txt_force, txt_faiblesse in check_metrics:
        if col not in stats or col not in peers.columns:
            continue
        val = stats[col]
        ref_series = peers[col]
        if ref_series.std() == 0 or len(ref_series) < 3:
            continue
        raw_pct = percentile_of(val, ref_series)
        pct = raw_pct if higher_is_better else (100 - raw_pct)
        if pct >= 70:
            forces.append(f"{label_fr.capitalize()} {txt_force} des joueurs du meme poste.")
        elif pct <= 30:
            faiblesses.append(f"{label_fr.capitalize()} {txt_faiblesse} des joueurs du meme poste.")

    # Discipline
    if stats.get("Cartons_Rouges", 0) >= 1:
        faiblesses.append("A ete expulse au moins une fois sur la saison - point de vigilance disciplinaire.")
    if stats.get("Cartons_Jaunes", 0) <= 1 and stats.get("Cartons_Rouges", 0) == 0:
        forces.append("Comportement disciplinaire exemplaire (tres peu de cartons).")

    # Volume de jeu
    if stats.get("Minutes", 0) < 900:  # ~10 matchs pleins
        faiblesses.append("Faible volume de minutes jouees sur la saison -> prediction a interpreter avec prudence (echantillon d'action limite).")
    elif stats.get("Minutes", 0) > 2700:
        forces.append("Tres grande disponibilite / regularite (fort volume de minutes jouees).")

    return {
        "label": label,
        "color": color,
        "description": desc,
        "forces": forces,
        "faiblesses": faiblesses,
        "percentile_global": percentile_of(prediction, df_reference["Note_Efficacite"]),
    }


# ---------------------------------------------------------------------
# 3. RECOMMANDATION DE RECRUTEMENT
# ---------------------------------------------------------------------

def recruitment_recommendation(prediction: float, bands: dict, commentary: dict) -> dict:
    """
    Traduit la prediction + le commentaire en verdict de recrutement.
    Retourne {verdict, couleur, justification}
    """
    n_faiblesses = len(commentary["faiblesses"])
    n_forces = len(commentary["forces"])

    if prediction >= bands["q80"] and n_faiblesses <= 1:
        verdict = "Cible prioritaire"
        color = "#1a7a3c"
        justification = (
            "Profil statistique parmi les plus performants du panel de comparaison, "
            "peu de points de vigilance identifies. A envisager en priorite, sous reserve "
            "des criteres extra-sportifs habituels (cout de transfert, salaire, projet de jeu)."
        )
    elif prediction >= bands["q60"]:
        verdict = "Recommande"
        color = "#3d9e5e"
        justification = (
            "Bon niveau d'efficacite globale. Profil solide pour renforcer l'effectif, "
            "a confirmer par un scouting video complementaire sur les aspects non capture "
            "par les statistiques (positionnement, duels, lecture du jeu)."
        )
    elif prediction >= bands["q40"]:
        verdict = "A surveiller"
        color = "#d9a441"
        justification = (
            "Contribution correcte mais sans signal statistique fort. Peut convenir comme "
            "renfort de rotation ou pari sur la progression, selon le budget et la strategie du club."
        )
    elif prediction >= bands["q20"]:
        verdict = "Priorite secondaire"
        color = "#d97b3d"
        justification = (
            "Efficacite en dessous de la moyenne du panel. A ecarter sauf besoin tres specifique "
            "(remplacement d'urgence, prix tres avantageux, potentiel de progression identifie par le scouting)."
        )
    else:
        verdict = "Non recommande (sur ce critere)"
        color = "#c0392b"
        justification = (
            "Efficacite offensive/defensive faible sur l'echantillon de comparaison. "
            "Le recrutement ne devrait se justifier que par des criteres hors modele "
            "(experience, leadership, valeur marchande, urgence d'effectif)."
        )

    return {"verdict": verdict, "color": color, "justification": justification}


def model_reliability_note(results: dict, best_model: str) -> str:
    """Petit texte pedagogique sur la fiabilite du modele utilise."""
    m = results[best_model]["metrics_test"]
    r2 = m["R2"]
    if r2 >= 0.9:
        conf = "tres bonne"
    elif r2 >= 0.7:
        conf = "bonne"
    elif r2 >= 0.4:
        conf = "moderee"
    else:
        conf = "limitee"
    return (
        f"Le modele retenu ({best_model}) explique environ {r2*100:.0f}% de la variance "
        f"de la Note d'Efficacite sur l'echantillon de test (R2 = {r2:.2f}), ce qui traduit "
        f"une confiance {conf} dans cette prediction. Rappel important : l'echantillon total "
        f"ne compte que 52 joueurs, la prudence reste de mise avant toute decision operationnelle."
    )


# ---------------------------------------------------------------------
# 4. FORMULATIONS GRAND PUBLIC (mode Recruteur, sans jargon statistique)
# ---------------------------------------------------------------------

def trust_label(r2: float) -> str:
    """Traduit un R2 en mot simple, sans jamais afficher le chiffre au recruteur."""
    if r2 >= 0.9:
        return "tres fiable"
    elif r2 >= 0.7:
        return "fiable"
    elif r2 >= 0.4:
        return "a prendre avec prudence"
    else:
        return "peu fiable sur ce type de profil"


def simple_reliability_sentence(results: dict, best_name: str) -> str:
    lbl = trust_label(results[best_name]["metrics_test"]["R2"])
    return (
        f"Fiabilite de cette estimation : **{lbl}**. Base sur l'analyse de 52 joueurs de "
        f"Premier League 2023/24 — a combiner avec le scouting terrain/video avant toute decision."
    )


def simple_reliability_sentence_generic(results: dict, best_name: str, n_rows: int) -> str:
    lbl = trust_label(results[best_name]["metrics_test"]["R2"])
    return (
        f"Fiabilite de cette estimation : **{lbl}**. Base sur l'analyse de {n_rows} profils "
        f"du jeu de donnees importe — a combiner avec une expertise terrain avant toute decision."
    )


def simple_percentile_sentence(commentary: dict) -> str:
    p = commentary["percentile_global"]
    return f"Ce joueur fait mieux que **{p:.0f}%** des joueurs de la base de comparaison (toutes positions confondues)."


# ---------------------------------------------------------------------
# 5. CLASSEMENT TOP-N ET COMPARAISON 2 A 2
# ---------------------------------------------------------------------

def rank_top_players(df_ref: pd.DataFrame, n: int = 5, position: str = None, min_minutes: int = 0) -> pd.DataFrame:
    """Classe les joueurs par Note d'Efficacite reelle (decroissant)."""
    subset = df_ref[df_ref["Minutes"] >= min_minutes]
    if position and position != "Tous les postes":
        subset = subset[subset["Groupe_Poste"] == position]
    return subset.sort_values("Note_Efficacite", ascending=False).head(n)


COMPARISON_METRICS = [
    ("Note_Efficacite", "Note d'Efficacite", True),
    ("Buts", "Buts marques", True),
    ("Passes_Decisives", "Passes decisives", True),
    ("Buts_Par_90", "Buts par 90 minutes", True),
    ("Passes_Decisives_Par_90", "Passes decisives par 90 minutes", True),
    ("Minutes", "Minutes jouees", True),
    ("Pourcentage_Clean_Sheets", "Pourcentage de clean sheets", True),
    ("Cartons_Jaunes", "Cartons jaunes", False),
    ("Cartons_Rouges", "Cartons rouges", False),
]


def compare_two_players(row1: pd.Series, row2: pd.Series) -> pd.DataFrame:
    """Tableau comparatif statistique par statistique, avec l'avantage indique."""
    records = []
    for col, label, higher_is_better in COMPARISON_METRICS:
        v1, v2 = row1[col], row2[col]
        if v1 == v2:
            winner = "Egalite"
        elif higher_is_better:
            winner = row1["Joueur"] if v1 > v2 else row2["Joueur"]
        else:
            winner = row1["Joueur"] if v1 < v2 else row2["Joueur"]
        records.append({
            "Statistique": label,
            row1["Joueur"]: v1,
            row2["Joueur"]: v2,
            "Avantage": winner,
        })
    return pd.DataFrame(records)


def comparison_verdict(row1: pd.Series, row2: pd.Series) -> dict:
    """Synthese textuelle de la comparaison entre deux joueurs."""
    n1, n2 = row1["Note_Efficacite"], row2["Note_Efficacite"]
    diff = n1 - n2
    if abs(diff) < 0.05:
        return {
            "leader": None,
            "color": "#d9a441",
            "text": (
                f"Profils tres proches statistiquement (ecart de {abs(diff):.2f} sur la "
                f"Note d'Efficacite). Le choix devrait reposer sur d'autres criteres : prix, "
                f"age, duree de contrat, projet de jeu du club."
            ),
        }
    leader_row, other_row = (row1, row2) if diff > 0 else (row2, row1)
    return {
        "leader": leader_row["Joueur"],
        "color": "#3d9e5e",
        "text": (
            f"**{leader_row['Joueur']}** affiche une meilleure efficacite globale sur la saison "
            f"(ecart de {abs(diff):.2f} sur la Note d'Efficacite face a {other_row['Joueur']})."
        ),
    }


# =======================================================================
# 6. VERSIONS GENERIQUES (schema-driven) — pour un jeu de donnees sportif
#    quelconque importe par l'utilisateur, ne correspondant pas au schema
#    football par defaut. Aucun nom de colonne football n'est suppose ici :
#    tout provient du dict `schema` (target, num_features, identity_col,
#    team_col, position_col...) construit par schema.py.
# =======================================================================

def _friendly(col_name: str) -> str:
    """Libelle lisible d'une variable, sans dependre du vocabulaire football."""
    try:
        import explain as _ex
        return _ex.friendly_label(col_name)
    except Exception:
        return col_name.replace("_", " ")


def _ranked_features_by_correlation(df_reference: pd.DataFrame, target: str, num_features: list, top_n: int = 6):
    """Classe les variables numeriques par force de correlation (absolue) avec la
    cible, et retourne (variable, higher_is_better, correlation) pour les plus
    informatives -- sert de base generique aux commentaires et comparaisons."""
    rows = []
    for col in num_features:
        try:
            corr = df_reference[[col, target]].corr().iloc[0, 1]
        except Exception:
            continue
        if pd.isna(corr):
            continue
        rows.append((col, corr > 0, corr))
    rows.sort(key=lambda r: abs(r[2]), reverse=True)
    return rows[:top_n]


def generate_commentary_generic(
    stats: dict,
    prediction: float,
    df_reference: pd.DataFrame,
    bands: dict,
    schema: dict,
    position_value: str = None,
) -> dict:
    """
    Equivalent generique de generate_commentary(), pilote entierement par
    le schema detecte/confirme (aucune hypothese football).
    """
    label, color, desc = classify_note(prediction, bands)
    target = schema["target"]

    peers = df_reference
    if schema.get("position_col") and position_value is not None:
        candidate_peers = df_reference[df_reference[schema["position_col"]] == position_value]
        if len(candidate_peers) >= 3:
            peers = candidate_peers

    forces, faiblesses = [], []
    ranked = _ranked_features_by_correlation(df_reference, target, schema["num_features"], top_n=6)

    for col, higher_is_better, corr in ranked:
        if col not in stats or col not in peers.columns:
            continue
        ref_series = peers[col]
        if ref_series.std() == 0 or len(ref_series) < 3:
            continue
        raw_pct = percentile_of(stats[col], ref_series)
        pct = raw_pct if higher_is_better else (100 - raw_pct)
        label_fr = _friendly(col)
        if pct >= 70:
            forces.append(f"{label_fr} nettement au-dessus de la moyenne des profils comparables.")
        elif pct <= 30:
            faiblesses.append(f"{label_fr} en retrait par rapport aux profils comparables.")

    return {
        "label": label,
        "color": color,
        "description": desc,
        "forces": forces,
        "faiblesses": faiblesses,
        "percentile_global": percentile_of(prediction, df_reference[target]),
    }


def rank_top_players_generic(df_ref: pd.DataFrame, schema: dict, n: int = 5, position_value: str = None) -> pd.DataFrame:
    """Classe les observations par variable cible (decroissant), filtrable par
    la colonne de regroupement (poste/position) si elle existe dans le schema."""
    subset = df_ref
    if schema.get("position_col") and position_value and position_value != "Tous les profils":
        subset = subset[subset[schema["position_col"]] == position_value]
    return subset.sort_values(schema["target"], ascending=False).head(n)


def compare_two_players_generic(row1, row2, schema: dict, df_reference: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Version generique de compare_two_players() : les statistiques comparees
    sont choisies dynamiquement (les plus correlees a la cible), et le sens
    'plus haut = mieux' est deduit du signe de la correlation observee."""
    identity_col = schema["identity_col"]
    target = schema["target"]
    name1, name2 = row1[identity_col], row2[identity_col]

    ranked = _ranked_features_by_correlation(df_reference, target, schema["num_features"], top_n=top_n)
    metrics = [(target, "Variable cible : " + _friendly(target), True)] + [
        (col, _friendly(col), higher) for col, higher, _ in ranked
    ]

    records = []
    for col, label, higher_is_better in metrics:
        v1, v2 = row1[col], row2[col]
        if v1 == v2:
            winner = "Egalite"
        elif higher_is_better:
            winner = name1 if v1 > v2 else name2
        else:
            winner = name1 if v1 < v2 else name2
        records.append({"Statistique": label, str(name1): v1, str(name2): v2, "Avantage": winner})
    return pd.DataFrame(records)


def comparison_verdict_generic(row1, row2, schema: dict) -> dict:
    """Version generique de comparison_verdict()."""
    target = schema["target"]
    identity_col = schema["identity_col"]
    n1, n2 = row1[target], row2[target]
    diff = n1 - n2
    spread = max(abs(n1), abs(n2), 1e-6)
    if abs(diff) < 0.05 * spread:
        return {
            "leader": None,
            "color": "#d9a441",
            "text": (
                f"Profils tres proches statistiquement (ecart de {abs(diff):.2f} sur "
                f"{_friendly(target)}). Le choix devrait reposer sur d'autres criteres "
                f"(prix, age, contexte)."
            ),
        }
    leader_row, other_row = (row1, row2) if diff > 0 else (row2, row1)
    return {
        "leader": leader_row[identity_col],
        "color": "#3d9e5e",
        "text": (
            f"**{leader_row[identity_col]}** affiche une meilleure valeur sur {_friendly(target)} "
            f"(ecart de {abs(diff):.2f} face a {other_row[identity_col]})."
        ),
    }

