"""
schema.py
---------
Detection automatique du schema d'un jeu de donnees sportif importe,
quand il ne correspond pas exactement au format Premier League par defaut.

Objectif : accepter n'importe quel CSV "athletes en lignes, statistiques
en colonnes" (football, basketball, handball, etc.) sans exiger les
memes noms de colonnes que le jeu de donnees par defaut.

Approche : heuristiques par mots-cles + proprietes statistiques
(cardinalite, variance, colinearite avec la cible), TOUJOURS presentees
a l'utilisateur pour confirmation/correction avant entrainement -- on ne
fait jamais confiance aveuglement a une heuristique pour un choix aussi
structurant que la variable cible.
"""

import pandas as pd

TARGET_HINTS = [
    "rating", "efficiency", "efficacite", "note", "score", "index",
    "performance", "value", "impact", "rank_score", "note_efficacite",
]
IDENTITY_HINTS = ["player", "joueur", "name", "nom", "athlete", "athlete_name"]
TEAM_HINTS = ["team", "equipe", "club", "squad", "franchise"]
POSITION_HINTS = ["position", "poste", "role", "groupe_poste", "pos", "categorie"]
EXCLUDE_HINTS = [
    "rank", "classement", "_id", "date", "season", "saison", "competition",
    "country", "pays", "league", "championnat", "niveau", "collection",
]


def _is_suspect_column(col_name: str, series: pd.Series) -> bool:
    name = col_name.lower()
    if any(h in name for h in EXCLUDE_HINTS):
        return True
    if series.nunique(dropna=True) <= 1:
        return True
    return False


def matches_default_schema(df: pd.DataFrame, required_columns: set) -> bool:
    """Verifie si le fichier importe correspond exactement au schema du
    jeu de donnees Premier League par defaut (memes noms de colonnes)."""
    return required_columns.issubset(set(df.columns))


def infer_schema(df: pd.DataFrame) -> dict:
    """
    Propose un schema (cible, features, colonnes d'identite) pour un
    jeu de donnees sportif dont le format est inconnu.
    Ce schema est une SUGGESTION destinee a etre revue et ajustee par
    l'utilisateur dans l'interface, jamais appliquee automatiquement
    sans confirmation.
    """
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    object_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

    # --- variable cible ---
    target = None
    for c in numeric_cols:
        if any(h in c.lower() for h in TARGET_HINTS):
            target = c
            break
    if target is None and numeric_cols:
        # a defaut de correspondance par nom, on propose la variable numerique
        # au coefficient de variation le plus eleve (la plus "discriminante")
        cv = {c: df[c].std() / (abs(df[c].mean()) + 1e-9) for c in numeric_cols}
        target = max(cv, key=cv.get)

    # --- colonne d'identite (nom du joueur/athlete) ---
    identity_col = None
    for c in object_cols:
        if any(h in c.lower() for h in IDENTITY_HINTS) and df[c].nunique() >= 0.9 * len(df):
            identity_col = c
            break
    if identity_col is None:
        near_unique = [c for c in object_cols if df[c].nunique() >= 0.9 * len(df)]
        identity_col = near_unique[0] if near_unique else (object_cols[0] if object_cols else None)

    # --- colonne equipe/club ---
    team_col = None
    for c in object_cols:
        if c == identity_col:
            continue
        if any(h in c.lower() for h in TEAM_HINTS):
            team_col = c
            break

    # --- colonne poste/categorie (regroupement pour comparer des profils similaires) ---
    position_col = None
    remaining_obj = [c for c in object_cols if c not in (identity_col, team_col)]
    for c in remaining_obj:
        if any(h in c.lower() for h in POSITION_HINTS) and 2 <= df[c].nunique() <= 12:
            position_col = c
            break
    if position_col is None:
        low_card = [c for c in remaining_obj if 2 <= df[c].nunique() <= 12]
        position_col = low_card[0] if low_card else None

    # --- variables numeriques (features) ---
    num_features = [c for c in numeric_cols if c != target and not _is_suspect_column(c, df[c])]

    # --- detection heuristique de fuite de donnees (colonnes quasi deterministes de la cible) ---
    leak_suspects = []
    if target is not None:
        for c in num_features:
            try:
                corr = df[[c, target]].corr().iloc[0, 1]
                if pd.notna(corr) and abs(corr) > 0.995:
                    leak_suspects.append(c)
            except Exception:
                pass

    # --- variables categorielles (features) ---
    cat_features = [
        c for c in object_cols
        if c not in (identity_col, team_col)
        and not any(h in c.lower() for h in EXCLUDE_HINTS)
        and 2 <= df[c].nunique() <= 15
    ]

    return {
        "target": target,
        "identity_col": identity_col,
        "team_col": team_col,
        "position_col": position_col,
        "num_features": num_features,
        "cat_features": cat_features,
        "leak_suspects": leak_suspects,
        "numeric_cols_all": numeric_cols,
        "object_cols_all": object_cols,
    }


def basic_sanity_check(df: pd.DataFrame, min_rows: int = 15):
    """Validation minimale pour un jeu de donnees sportif generique
    (contrairement a validate_uploaded_dataset qui exige le schema football exact)."""
    if df.empty:
        return False, "Le fichier est vide.", None
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 2:
        return False, "Le fichier doit contenir au moins deux colonnes numeriques (dont une variable a predire).", None
    if len(df) < min_rows:
        return False, f"Le fichier ne contient que {len(df)} ligne(s) ; au moins {min_rows} sont necessaires.", None
    df_clean = df.dropna(how="all").reset_index(drop=True)
    if len(df_clean) < min_rows:
        return False, "Trop de lignes vides apres nettoyage.", None
    return True, "Fichier reconnu comme jeu de donnees sportif generique.", df_clean
