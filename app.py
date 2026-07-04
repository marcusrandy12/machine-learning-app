"""
app.py
------
Application Streamlit : prediction de la Note d'Efficacite des joueurs
de Premier League 2023/24.

Deux modes :
  - Mode RECRUTEUR (par defaut) : zero jargon, zero choix technique,
    juste "je cherche un joueur / je simule un profil -> verdict".
  - Mode ANALYSTE (technique) : EDA, pretraitement, comparaison des
    3 modeles, coefficients, hyperparametres (pour le rapport / le jury).

Lancer avec : streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import pipeline as pl
import interpretation as interp
import explain as ex
import report as rp
import schema as sch

# ======================================================================
# CONFIGURATION GENERALE
# ======================================================================

st.set_page_config(
    page_title="Sport Analytique - Premier League 2023/24",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.main { background-color: #0e1117; }
.metric-card {
    background: linear-gradient(135deg, #1a1f2c 0%, #232838 100%);
    border-radius: 12px;
    padding: 18px;
    border: 1px solid #2d3348;
    margin-bottom: 10px;
}
.verdict-box {
    border-radius: 12px;
    padding: 20px;
    margin: 10px 0;
    color: white;
}
.small-note {
    color: #9aa0ac;
    font-size: 0.85em;
}
h1, h2, h3 { color: #f0f2f6; }

/* ============== SIDEBAR — fond & titres (fond blanc) ============== */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e5e7eb;
}
section[data-testid="stSidebar"] h1 {
    font-size: 1.35em;
    margin-bottom: 0;
    color: #111827;
}
section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] p {
    color: #4b5563;
}
section[data-testid="stSidebar"] .small-note {
    color: #6b7280 !important;
}
section[data-testid="stSidebar"] h6 {
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.72em;
    margin-top: 1.1em;
    margin-bottom: 0.4em;
}
section[data-testid="stSidebar"] hr {
    border-color: #e5e7eb;
}

/* ============== SIDEBAR — boutons de navigation (transitions courtes = reactivite max) ============== */
section[data-testid="stSidebar"] [data-testid="stButton"] button {
    width: 100%;
    text-align: left;
    justify-content: flex-start;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
    padding: 0.55em 0.9em;
    font-size: 0.93em;
    font-weight: 500;
    background-color: #f3f4f6;
    color: #374151;
    will-change: transform, background-color;
    transition: transform 0.09s ease-out, box-shadow 0.09s ease-out,
                background-color 0.09s ease-out, border-color 0.09s ease-out;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    transform: translateX(3px);
    background-color: #e8effe;
    border-color: #a9c1fb;
    color: #1d4ed8;
    box-shadow: 0 2px 8px rgba(76,124,240,0.18);
}
section[data-testid="stSidebar"] [data-testid="stButton"] button:active {
    transform: translateX(3px) scale(0.95);
    background-color: #cddafd;
    transition: transform 0.04s ease-out, background-color 0.04s ease-out;
}
/* Page/mode actuellement selectionne (type="primary") */
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(135deg, #4c7cf0 0%, #3d63c9 100%);
    border-color: #3d63c9;
    color: #ffffff;
    font-weight: 600;
    box-shadow: 0 3px 10px rgba(76,124,240,0.3);
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover {
    transform: translateX(3px) scale(1.01);
    box-shadow: 0 4px 14px rgba(76,124,240,0.45);
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:active {
    transform: translateX(3px) scale(0.96);
}

/* Boutons places dans des colonnes (switch de mode) -> forme pilule, centres */
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button {
    border-radius: 999px;
    justify-content: center;
    text-align: center;
    font-weight: 600;
    padding: 0.55em 0.3em;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ======================================================================
# PAGE DE GARDE (splash screen anime, affichee une fois par session)
# ======================================================================

if "intro_seen" not in st.session_state:
    st.session_state.intro_seen = False

if not st.session_state.intro_seen:
    st.markdown(
        """
        <style>
        @keyframes fadeInDown { from {opacity:0; transform:translateY(-24px);} to {opacity:1; transform:translateY(0);} }
        @keyframes fadeInUp { from {opacity:0; transform:translateY(24px);} to {opacity:1; transform:translateY(0);} }
        @keyframes pulseIcon { 0%,100% {transform:scale(1);} 50% {transform:scale(1.08);} }
        .splash-wrap { text-align:center; padding: 50px 10px 10px 10px; }
        .splash-icon { font-size: 4.5em; display:inline-block; animation: fadeInDown 0.7s ease both, pulseIcon 2.4s ease-in-out 1s infinite; }
        .splash-title { font-size: 2.5em; font-weight: 800; color:#f0f2f6; margin: 14px 0 6px 0; animation: fadeInDown 0.8s ease 0.1s both; }
        .splash-subtitle { color:#9aa0ac; font-size:1.15em; max-width:640px; margin:0 auto 36px auto; line-height:1.5; animation: fadeInDown 0.9s ease 0.2s both; }
        .splash-grid { display:flex; flex-wrap:wrap; justify-content:center; gap:18px; max-width:940px; margin:0 auto; }
        .splash-card {
            background: linear-gradient(135deg, #1a1f2c 0%, #232838 100%);
            border:1px solid #2d3348; border-radius:14px; padding:22px 18px; width:200px;
            animation: fadeInUp 0.6s ease both;
        }
        .splash-card:nth-child(1){ animation-delay:0.30s; }
        .splash-card:nth-child(2){ animation-delay:0.42s; }
        .splash-card:nth-child(3){ animation-delay:0.54s; }
        .splash-card:nth-child(4){ animation-delay:0.66s; }
        .splash-card-icon { font-size:2em; margin-bottom:8px; }
        .splash-card-title { color:#f0f2f6; font-weight:700; font-size:1.02em; margin-bottom:6px; }
        .splash-card-text { color:#9aa0ac; font-size:0.86em; line-height:1.45; }
        </style>
        <div class="splash-wrap">
          <div class="splash-icon">⚽</div>
          <div class="splash-title">Sport Analytique</div>
          <div class="splash-subtitle">
            Predisez la performance d'un athlete, comparez des profils et obtenez une
            recommandation de recrutement claire et expliquee — a partir de vos propres
            donnees, quel que soit le sport.
          </div>
          <div class="splash-grid">
            <div class="splash-card">
              <div class="splash-card-icon">🔍</div>
              <div class="splash-card-title">Rechercher</div>
              <div class="splash-card-text">Selectionnez un profil existant et obtenez sa note et son verdict.</div>
            </div>
            <div class="splash-card">
              <div class="splash-card-icon">🎛️</div>
              <div class="splash-card-title">Simuler</div>
              <div class="splash-card-text">Testez un profil hypothetique (essai, transfert, jeune talent).</div>
            </div>
            <div class="splash-card">
              <div class="splash-card-icon">🔎</div>
              <div class="splash-card-title">Comprendre</div>
              <div class="splash-card-text">Chaque prediction est expliquee (IA interpretable, methode SHAP).</div>
            </div>
            <div class="splash-card">
              <div class="splash-card-icon">📄</div>
              <div class="splash-card-title">Exporter</div>
              <div class="splash-card-text">Generez un rapport PDF pret a partager avec votre equipe.</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1.2, 1, 1.2])
    with col2:
        st.write("")
        if st.button("Commencer  →", type="primary", use_container_width=True, key="btn_start_splash"):
            st.session_state.intro_seen = True
            st.rerun()

    st.stop()

DATA_PATH = "data/Premier_League_fr.csv"


# ======================================================================
# CHARGEMENT & ENTRAINEMENT (mis en cache)
# ======================================================================

@st.cache_data
def load_dataset():
    return pl.load_data(DATA_PATH)


def _dataset_signature(_df: pd.DataFrame) -> str:
    """Cle de cache legere basee sur le contenu reel des donnees, pour que
    get_trained_models se re-entraine automatiquement si un nouveau
    fichier est importe (sans avoir a hasher tout le DataFrame)."""
    return str(pd.util.hash_pandas_object(_df, index=True).sum())


@st.cache_resource(show_spinner="Preparation de l'outil de prediction (entrainement des modeles)...")
def get_trained_models(_df: pd.DataFrame, dataset_signature: str, target: str, num_features_t: tuple, cat_features_t: tuple):
    num_features, cat_features = list(num_features_t), list(cat_features_t)
    X, y = pl.get_feature_matrix(_df, target=target, num_features=num_features, cat_features=cat_features)
    X_train, X_test, y_train, y_test = pl.split_data(X, y, test_size=0.2, random_state=42)
    results = pl.train_all_models(X_train, y_train, X_test, y_test, num_features=num_features, cat_features=cat_features)
    best_name = pl.get_best_model_name(results)
    bands = interp.build_performance_bands(y_train)
    return {
        "results": results,
        "best_name": best_name,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "bands": bands,
    }


def get_bundle(active_df: pd.DataFrame, schema: dict):
    """Wrapper pratique : calcule la signature puis recupere/entraine les modeles,
    selon le schema actif (football par defaut, ou schema generique confirme)."""
    return get_trained_models(
        active_df, _dataset_signature(active_df),
        schema["target"], tuple(schema["num_features"]), tuple(schema["cat_features"]),
    )


def get_active_schema() -> dict:
    """Retourne le schema actuellement actif : celui du jeu de donnees importe
    et configure par l'utilisateur, ou a defaut le schema football par defaut."""
    if st.session_state.get("custom_schema") is not None:
        s = st.session_state.custom_schema
        return {
            "is_default": False,
            "target": s["target"],
            "num_features": s["num_features"],
            "cat_features": s["cat_features"],
            "all_features": s["num_features"] + s["cat_features"],
            "identity_col": s["identity_col"],
            "team_col": s["team_col"],
            "position_col": s["position_col"],
        }
    return {
        "is_default": True,
        "target": pl.TARGET,
        "num_features": pl.NUM_FEATURES,
        "cat_features": pl.CAT_FEATURES,
        "all_features": pl.ALL_FEATURES,
        "identity_col": "Joueur",
        "team_col": "Equipe",
        "position_col": "Groupe_Poste",
    }


# ======================================================================
# SIDEBAR - IMPORT DE DONNEES (section tout en haut)
# Reconnait soit le schema football par defaut (fonctionnalites completes),
# soit n'importe quel autre jeu de donnees sportif (schema detecte
# automatiquement puis confirme/ajuste par l'utilisateur avant entrainement).
# ======================================================================

if "custom_df" not in st.session_state:
    st.session_state.custom_df = None
if "custom_df_name" not in st.session_state:
    st.session_state.custom_df_name = None
if "custom_schema" not in st.session_state:
    st.session_state.custom_schema = None
if "pending_df" not in st.session_state:
    st.session_state.pending_df = None
if "pending_suggestion" not in st.session_state:
    st.session_state.pending_suggestion = None
if "pending_file_name" not in st.session_state:
    st.session_state.pending_file_name = None

st.sidebar.title("⚽ Sport Analytique")
dataset_caption_placeholder = st.sidebar.empty()
dataset_caption_placeholder.caption("Chargement du jeu de donnees…")

with st.sidebar.expander("📂 Importer des donnees", expanded=False):
    st.caption(
        "Importez un CSV de n'importe quel sport (athletes en lignes, statistiques "
        "en colonnes). Sans import, le jeu de donnees par defaut reste utilise."
    )
    uploaded_file = st.file_uploader("Fichier CSV", type=["csv"], key="dataset_uploader", label_visibility="collapsed")

    if uploaded_file is not None and uploaded_file.name != st.session_state.get("_last_seen_upload"):
        st.session_state["_last_seen_upload"] = uploaded_file.name
        try:
            new_df_raw = pd.read_csv(uploaded_file)
            if sch.matches_default_schema(new_df_raw, pl.REQUIRED_COLUMNS):
                is_valid, msg, cleaned = pl.validate_uploaded_dataset(new_df_raw)
                if is_valid:
                    st.session_state.custom_df = cleaned
                    st.session_state.custom_schema = None  # -> schema football par defaut
                    st.session_state.custom_df_name = uploaded_file.name
                    st.session_state.pending_df = None
                    st.success(f"✅ Format Premier League reconnu. {msg}")
                else:
                    st.error(f"❌ {msg}")
            else:
                ok2, msg2, cleaned2 = sch.basic_sanity_check(new_df_raw)
                if ok2:
                    st.session_state.pending_df = cleaned2
                    st.session_state.pending_suggestion = sch.infer_schema(cleaned2)
                    st.session_state.pending_file_name = uploaded_file.name
                    st.info(f"📋 {msg2} Configurez le schema ci-dessous puis validez.")
                else:
                    st.error(f"❌ {msg2}")
        except Exception as exc:
            st.error(f"Erreur de lecture du fichier : {exc}")

    # --- Etape de configuration pour un jeu de donnees generique en attente ---
    if st.session_state.pending_df is not None:
        pdf_ = st.session_state.pending_df
        sugg = st.session_state.pending_suggestion
        st.markdown("**Configuration du schema detecte**")

        target_choice = st.selectbox(
            "Variable a predire (cible)", sugg["numeric_cols_all"],
            index=sugg["numeric_cols_all"].index(sugg["target"]) if sugg["target"] in sugg["numeric_cols_all"] else 0,
            key="cfg_target",
        )
        num_options = [c for c in sugg["numeric_cols_all"] if c != target_choice]
        num_choice = st.multiselect(
            "Variables numeriques (features)", num_options,
            default=[c for c in sugg["num_features"] if c in num_options],
            key="cfg_num",
        )
        cat_choice = st.multiselect(
            "Variables categorielles (features)", sugg["object_cols_all"],
            default=sugg["cat_features"], key="cfg_cat",
        )
        id_options = sugg["object_cols_all"] or ["(aucune colonne texte disponible)"]
        identity_choice = st.selectbox(
            "Colonne identifiant (nom du joueur/athlete)", id_options,
            index=id_options.index(sugg["identity_col"]) if sugg["identity_col"] in id_options else 0,
            key="cfg_identity",
        )
        team_options = ["(aucune)"] + [c for c in sugg["object_cols_all"] if c != identity_choice]
        team_choice = st.selectbox(
            "Colonne equipe/club (optionnel)", team_options,
            index=team_options.index(sugg["team_col"]) if sugg["team_col"] in team_options else 0,
            key="cfg_team",
        )
        pos_options = ["(aucune)"] + [c for c in sugg["object_cols_all"] if c not in (identity_choice, team_choice)]
        position_choice = st.selectbox(
            "Colonne poste/categorie (optionnel, pour comparer des profils similaires)", pos_options,
            index=pos_options.index(sugg["position_col"]) if sugg["position_col"] in pos_options else 0,
            key="cfg_position",
        )

        if sugg["leak_suspects"]:
            st.warning(
                "⚠️ Fortement correlees a la cible (risque de fuite de donnees), a "
                "deselectionner si non pertinentes : " + ", ".join(sugg["leak_suspects"]),
                icon="⚠️",
            )

        if not num_choice:
            st.error("Selectionnez au moins une variable numerique.")
        elif st.button("✅ Confirmer et entrainer", key="btn_confirm_schema", use_container_width=True):
            st.session_state.custom_df = pdf_
            st.session_state.custom_schema = {
                "target": target_choice,
                "num_features": num_choice,
                "cat_features": cat_choice,
                "identity_col": identity_choice,
                "team_col": None if team_choice == "(aucune)" else team_choice,
                "position_col": None if position_choice == "(aucune)" else position_choice,
            }
            st.session_state.custom_df_name = st.session_state.pending_file_name
            st.session_state.pending_df = None
            st.rerun()

    if st.session_state.custom_df is not None:
        st.info(
            f"📊 Donnees actives : **{st.session_state.custom_df_name}** "
            f"({len(st.session_state.custom_df)} lignes)"
        )
        st.button(
            "↩️ Revenir au jeu de donnees par defaut",
            key="btn_reset_dataset",
            use_container_width=True,
            on_click=lambda: st.session_state.update(custom_df=None, custom_schema=None, custom_df_name=None, pending_df=None),
        )

if st.session_state.custom_df is not None:
    df_raw = st.session_state.custom_df
    using_custom_data = True
else:
    df_raw = load_dataset()
    using_custom_data = False

schema = get_active_schema()

if using_custom_data:
    active_dataset_label = st.session_state.custom_df_name
    dataset_caption_placeholder.caption(f"📊 {active_dataset_label}")
else:
    active_dataset_label = "Premier_League_fr.csv (jeu de donnees par defaut)"
    dataset_caption_placeholder.caption("Premier League 2023/24 (jeu de donnees par defaut)")

# ------------------------------------------------------------------
# Nettoyage systematique : doublons, valeurs manquantes, valeurs
# aberrantes (detection IQR). Applique uniformement au jeu de donnees
# par defaut ET a tout import, une fois le schema connu.
# ------------------------------------------------------------------
if "cap_outliers" not in st.session_state:
    st.session_state.cap_outliers = False

df, cleaning_report = pl.clean_dataset(
    df_raw, schema["target"], schema["num_features"], schema["cat_features"],
    identity_col=schema["identity_col"], cap_outliers=st.session_state.cap_outliers,
)

n_outlier_vars = len(cleaning_report["outliers"])
with st.sidebar.expander("🧹 Qualite des donnees", expanded=False):
    c1, c2 = st.columns(2)
    c1.metric("Doublons supprimes", cleaning_report["n_duplicates_removed"])
    c2.metric("Lignes incompletes retirees", cleaning_report["n_missing_dropped"])

    if cleaning_report["identity_duplicates"]:
        st.warning(
            "⚠️ Identifiants apparaissant plusieurs fois avec des statistiques differentes "
            "(homonyme ou doublon a verifier manuellement) : " +
            ", ".join(cleaning_report["identity_duplicates"][:5]) +
            ("..." if len(cleaning_report["identity_duplicates"]) > 5 else ""),
            icon="⚠️",
        )

    if n_outlier_vars:
        st.caption(f"📈 Valeurs aberrantes detectees (methode IQR) sur {n_outlier_vars} variable(s) :")
        outlier_rows = [
            {"Variable": col, "Nb valeurs aberrantes": info["count"],
             "Borne basse": round(info["lower"], 2), "Borne haute": round(info["upper"], 2)}
            for col, info in cleaning_report["outliers"].items()
        ]
        st.dataframe(pd.DataFrame(outlier_rows), hide_index=True, use_container_width=True)
        st.caption(
            "Non supprimees par defaut : dans un contexte sportif, une valeur extreme est "
            "souvent une performance reelle exceptionnelle plutot qu'une erreur de saisie."
        )
        st.checkbox(
            "Plafonner les valeurs aberrantes (winsorisation IQR) avant entrainement",
            key="cap_outliers",
            help="Ramene les valeurs extremes aux bornes IQR (Q1-1.5xIQR, Q3+1.5xIQR) avant "
                 "d'entrainer les modeles. Decoche par defaut pour ne pas ecraser des "
                 "performances exceptionnelles legitimes.",
        )
    else:
        st.caption("✅ Aucune valeur aberrante detectee (methode IQR).")

st.sidebar.caption(
    f"📊 {len(df)} lignes chargees" + (" (jeu de donnees personnalise)" if using_custom_data else " (jeu de donnees par defaut)")
)
if using_custom_data and not schema["is_default"]:
    st.sidebar.caption(
        f"🎯 Cible : {schema['target']} · 👤 Identite : {schema['identity_col']}"
        + (f" · 🏷️ Groupe : {schema['position_col']}" if schema["position_col"] else "")
    )

# ======================================================================
# SIDEBAR - MODE + NAVIGATION (boutons anime, sans st.radio)
# ======================================================================

RECRUTEUR_PAGES = [
    ("Accueil", "🏠  Accueil"),
    ("Chercher un joueur", "🔍  Chercher un joueur"),
    ("Comparer 2 joueurs", "⚖️  Comparer 2 joueurs"),
    ("Top profils", "🏆  Top profils"),
    ("Simuler un profil", "🎛️  Simuler un profil"),
]
ANALYSTE_PAGES = [
    ("Vue d'ensemble technique", "🧭  Vue d'ensemble"),
    ("1. Exploration des donnees (EDA)", "📊  Exploration (EDA)"),
    ("2. Pretraitement", "🧪  Pretraitement"),
    ("3. Modelisation & Comparaison", "🤖  Modelisation"),
    ("4. Fiche Joueur (detaillee)", "📋  Fiche Joueur"),
    ("5. Simulateur (detaille)", "🎚️  Simulateur"),
]

if "app_mode" not in st.session_state:
    st.session_state.app_mode = "recruteur"
if "page_recruteur" not in st.session_state:
    st.session_state.page_recruteur = RECRUTEUR_PAGES[0][0]
if "page_analyste" not in st.session_state:
    st.session_state.page_analyste = ANALYSTE_PAGES[0][0]

st.sidebar.markdown("###### Mode d'utilisation")


def render_shap_explanation(pipeline_used, model_name, X_train, row_df, schema, technical=False):
    """
    Calcule et affiche l'explication SHAP d'une prediction individuelle.
    technical=False -> langage simple (mode Recruteur), sans jargon.
    technical=True  -> cadrage methodologique complet (mode Analyste).
    Retourne le DataFrame des contributions (utilise ensuite pour le rapport PDF).
    """
    with st.spinner("Analyse des facteurs determinants de cette prediction..."):
        contrib, base_value, reconstructed_pred = ex.explain_single_prediction(
            pipeline_used, model_name, X_train, row_df,
            num_features=schema["num_features"], cat_features=schema["cat_features"],
        )

    title = "🔎 Interpretabilite (SHAP) — decomposition de la prediction" if technical else "🔎 Pourquoi cette note ?"
    st.markdown(f"### {title}")

    top = contrib.head(8).copy()
    top["Sens"] = top["Contribution"].apply(lambda v: "Augmente la note" if v > 0 else "Diminue la note")
    fig = px.bar(
        top.sort_values("Contribution"), x="Contribution", y="Libelle", orientation="h",
        color="Sens",
        color_discrete_map={"Augmente la note": "#3d9e5e", "Diminue la note": "#c0392b"},
        title="Facteurs qui expliquent cette prediction",
    )
    fig.update_layout(yaxis_title="", xaxis_title=f"Impact sur {schema['target']}")
    st.plotly_chart(fig, use_container_width=True)

    pos, neg = ex.top_factors_sentences(contrib, n=3)
    if pos:
        st.caption("✅ Augmentent le plus la note : " + " · ".join(pos))
    if neg:
        st.caption("⚠️ Diminuent le plus la note : " + " · ".join(neg))

    if technical:
        st.caption(
            f"Valeur de base (prediction moyenne du modele) : {base_value:.3f} — "
            f"Base + somme des contributions = {reconstructed_pred:.3f} (verification de coherence). "
            "Methode : SHAP (LinearExplainer pour ElasticNet, TreeExplainer pour GBM, "
            "KernelExplainer pour MLP)."
        )
        with st.expander("Voir toutes les contributions (tableau complet)"):
            st.dataframe(contrib[["Libelle", "Contribution"]], use_container_width=True, hide_index=True)

    return contrib


def build_report_bytes(identity_dict, actual_or_pred, commentary, reco, reliability_sentence, contrib_df, key_stats):
    """Assemble les elements necessaires et genere le PDF (bytes) via report.py.
    `identity_dict` doit fournir les cles 'Joueur', 'Equipe', 'Poste' (valeurs
    generiques acceptees, quel que soit le sport)."""
    pos, neg = ex.top_factors_sentences(contrib_df, n=3)
    return rp.generate_recruiter_report(
        player_name=identity_dict.get("Joueur", "Profil"),
        team=identity_dict.get("Equipe", "—"),
        position=identity_dict.get("Poste", "—"),
        note=actual_or_pred,
        label=commentary["label"],
        label_color=commentary["color"],
        description=commentary["description"],
        forces=commentary["forces"],
        faiblesses=commentary["faiblesses"],
        verdict=reco,
        reliability_sentence=reliability_sentence,
        top_positive_factors=pos,
        top_negative_factors=neg,
        key_stats=key_stats,
        dataset_label=active_dataset_label,
    )



def render_report_button(report_key, generate_fn, file_label):
    """Affiche le bouton 'Generer' puis, une fois genere, un bouton de telechargement
    persistant (stocke en session_state pour survivre au rerun du clic de telechargement)."""
    if st.button("📄 Generer le rapport PDF", key=f"gen_{report_key}", use_container_width=False):
        st.session_state[f"pdf_{report_key}"] = generate_fn()
    if st.session_state.get(f"pdf_{report_key}"):
        st.download_button(
            "⬇️ Telecharger le rapport PDF",
            data=st.session_state[f"pdf_{report_key}"],
            file_name=file_label,
            mime="application/pdf",
            key=f"dl_{report_key}",
        )


def render_generic_simulator_form(df_ref, schema, key_prefix=""):
    """
    Genere un formulaire de saisie dynamique base sur schema['num_features']/
    ['cat_features'] -- utilise quand le jeu de donnees actif n'est pas le
    schema football par defaut (aucune convention de calcul 'par 90' ne peut
    etre supposee pour un sport quelconque, donc saisie directe des valeurs).
    Retourne (stats_sim: dict, position_value: str|None).
    """
    stats_sim = {}
    num_features = schema["num_features"]
    cat_features = schema["cat_features"]

    if num_features:
        cols = st.columns(3)
        for i, col_name in enumerate(num_features):
            series = df_ref[col_name].dropna()
            lo, hi = float(series.min()), float(series.max())
            default = float(series.median())
            span = (hi - lo) if hi > lo else max(abs(hi), 1.0)
            step = max(round(span / 50, 3), 0.01)
            with cols[i % 3]:
                stats_sim[col_name] = st.number_input(
                    ex.friendly_label(col_name),
                    value=round(default, 2),
                    min_value=round(lo - 0.1 * span, 2),
                    max_value=round(hi + 0.3 * span, 2),
                    step=step,
                    key=f"{key_prefix}num_{col_name}",
                )

    if cat_features:
        cat_cols = st.columns(min(3, len(cat_features)))
        for i, col_name in enumerate(cat_features):
            options = sorted(df_ref[col_name].dropna().unique())
            with cat_cols[i % len(cat_cols)]:
                stats_sim[col_name] = st.selectbox(
                    ex.friendly_label(col_name), options, key=f"{key_prefix}cat_{col_name}"
                )

    position_value = None
    pos_col = schema.get("position_col")
    if pos_col:
        if pos_col in stats_sim:
            position_value = stats_sim[pos_col]
        else:
            options = sorted(df_ref[pos_col].dropna().unique())
            position_value = st.selectbox(
                f"{ex.friendly_label(pos_col)} (regroupement pour comparaison)", options,
                key=f"{key_prefix}poscol_{pos_col}",
            )

    return stats_sim, position_value


def _set_mode(new_mode):
    st.session_state.app_mode = new_mode


def _set_page(state_key, value):
    st.session_state[state_key] = value


col_m1, col_m2 = st.sidebar.columns(2)
with col_m1:
    st.button(
        "🎯 Recruteur",
        key="btn_mode_recruteur",
        type="primary" if st.session_state.app_mode == "recruteur" else "secondary",
        use_container_width=True,
        on_click=_set_mode,
        args=("recruteur",),
    )
with col_m2:
    st.button(
        "🔬 Analyste",
        key="btn_mode_analyste",
        type="primary" if st.session_state.app_mode == "analyste" else "secondary",
        use_container_width=True,
        on_click=_set_mode,
        args=("analyste",),
    )

st.sidebar.markdown("###### Navigation")

if st.session_state.app_mode == "recruteur":
    current_pages = RECRUTEUR_PAGES
    current_key = "page_recruteur"
else:
    current_pages = ANALYSTE_PAGES
    current_key = "page_analyste"

for value, label in current_pages:
    is_selected = st.session_state[current_key] == value
    st.sidebar.button(
        label,
        key=f"nav_{value}",
        type="primary" if is_selected else "secondary",
        use_container_width=True,
        on_click=_set_page,
        args=(current_key, value),
    )

mode = "🎯 Recruteur (simple)" if st.session_state.app_mode == "recruteur" else "🔬 Analyste (technique)"
page = st.session_state[current_key]

st.sidebar.markdown("---")
if mode == "🎯 Recruteur (simple)":
    st.sidebar.markdown(
        '<p class="small-note">Vous cherchez juste une recommandation ? '
        "Restez dans ce mode : aucune notion technique requise.</p>",
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        '<p class="small-note">Projet INSSEDS - Mini-projet ML & Deep Learning<br>'
        "Pipeline : EDA -> Encodage -> Standardisation -> "
        "ElasticNet / GBM / MLP -> Interpretation</p>",
        unsafe_allow_html=True,
    )

# ======================================================================
# ===========================  MODE RECRUTEUR  =========================
# ======================================================================

if mode == "🎯 Recruteur (simple)" and page == "Accueil":
    st.title("⚽ Sport Analytique - Trouvez le bon profil")
    st.markdown(
        """
        Cet outil vous aide a **evaluer un athlete** (existant ou cible potentielle) et vous
        donne une **recommandation claire** : faut-il le recruter, le surveiller, ou passer votre chemin ?
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Profils en base", len(df))
    if schema["team_col"]:
        c2.metric(f"{schema['team_col']} distincts", df[schema["team_col"]].nunique())
    if schema["position_col"]:
        c3.metric(f"{schema['position_col']} distincts", df[schema["position_col"]].nunique())

    st.markdown("### Comment ca marche ?")
    colA, colB = st.columns(2)
    with colA:
        st.markdown(
            """
            **🔍 J'ai un profil en tete**
            Allez dans **"Chercher un joueur"** dans le menu de gauche, selectionnez-le
            dans la liste : vous obtenez immediatement sa note, ses points forts/faibles,
            et un verdict de recrutement.
            """
        )
    with colB:
        st.markdown(
            """
            **🎛️ Je veux tester un profil (essai, transfert)**
            Allez dans **"Simuler un profil"**, entrez ses statistiques : l'outil
            estime sa note et vous conseille.
            """
        )

    if schema["is_default"]:
        st.markdown("### Qu'est-ce que la Note d'Efficacite ?")
        st.info(
            "C'est un indicateur global de performance sur la saison : plus elle est haute, "
            "plus le joueur a ete decisif. Dans notre base, elle va d'environ **-0.05** "
            "(tres faible contribution) a **2.89** (saison exceptionnelle, ex. Erling Haaland).",
            icon="📊",
        )
    else:
        tmin, tmax = df[schema["target"]].min(), df[schema["target"]].max()
        st.markdown(f"### Qu'est-ce que « {schema['target']} » ?")
        st.info(
            f"C'est la variable que le modele cherche a predire a partir des donnees importees "
            f"(**{st.session_state.custom_df_name}**). Dans ce jeu de donnees, elle va de "
            f"**{tmin:.2f}** a **{tmax:.2f}**.",
            icon="📊",
        )

    st.warning(
        "⚠️ Cet outil est une **aide a la decision statistique**, pas un verdict absolu. "
        "Combinez-le toujours avec le scouting terrain/video, l'etat physique, le prix, et "
        "le projet sportif du club.",
        icon="⚠️",
    )


elif mode == "🎯 Recruteur (simple)" and page == "Chercher un joueur":
    st.title("🔍 Chercher un joueur")
    st.markdown("Selectionnez un joueur pour obtenir sa note, son profil et une recommandation de recrutement.")

    bundle = get_bundle(df, schema)
    results = bundle["results"]
    best_name = bundle["best_name"]
    bands = bundle["bands"]

    id_col = schema["identity_col"]
    team_col = schema["team_col"]
    pos_col = schema["position_col"]
    target_col = schema["target"]

    c1, c2 = st.columns(2)
    with c1:
        team_filter = st.multiselect(
            f"Filtrer par {team_col.lower()} (optionnel)", sorted(df[team_col].dropna().unique())
        ) if team_col else []
    with c2:
        pos_filter = st.multiselect(
            f"Filtrer par {pos_col.lower()} (optionnel)", sorted(df[pos_col].dropna().unique())
        ) if pos_col else []

    filtered = df.copy()
    if team_col and team_filter:
        filtered = filtered[filtered[team_col].isin(team_filter)]
    if pos_col and pos_filter:
        filtered = filtered[filtered[pos_col].isin(pos_filter)]

    player_name = st.selectbox(id_col, sorted(filtered[id_col].astype(str).unique()))

    player_row = df[df[id_col].astype(str) == player_name].iloc[0]
    stats = player_row[schema["all_features"]].to_dict()
    pipeline_used = results[best_name]["pipeline"]  # modele choisi automatiquement, en silence
    prediction = pl.predict_one(pipeline_used, stats, all_features=schema["all_features"])
    actual = player_row[target_col]

    if schema["is_default"] and player_row["Groupe_Poste"] in ("DEF", "GAR"):
        st.warning(
            "⚠️ Les defenseurs et gardiens obtiennent naturellement une note plus basse que "
            "les attaquants (la note recompense surtout buts et passes decisives). "
            "Comparez ce joueur a d'autres joueurs du meme poste, jamais a un attaquant.",
            icon="⚠️",
        )

    st.markdown("---")
    subtitle = f"⚽ {player_row[id_col]}"
    if team_col:
        subtitle += f" — {player_row[team_col]}"
    if pos_col:
        subtitle += f" ({player_row[pos_col]})"
    st.subheader(subtitle)

    c1, c2, c3 = st.columns(3)
    c1.metric(target_col.replace("_", " "), f"{actual:.2f}")
    if schema["is_default"]:
        c2.metric("Buts cette saison", int(player_row["Buts"]))
        c3.metric("Passes decisives", int(player_row["Passes_Decisives"]))
    else:
        top_feats = interp._ranked_features_by_correlation(df, target_col, schema["num_features"], top_n=2)
        for col_widget, (feat_col, _, _) in zip([c2, c3], top_feats):
            val = player_row[feat_col]
            disp = f"{val:.1f}" if isinstance(val, float) else val
            col_widget.metric(ex.friendly_label(feat_col), disp)

    if schema["is_default"]:
        commentary = interp.generate_commentary(stats, prediction, df, bands, player_row["Groupe_Poste"])
        reliability = interp.simple_reliability_sentence(results, best_name)
    else:
        pos_value = player_row[pos_col] if pos_col else None
        commentary = interp.generate_commentary_generic(stats, prediction, df, bands, schema, position_value=pos_value)
        reliability = interp.simple_reliability_sentence_generic(results, best_name, len(df))
    reco = interp.recruitment_recommendation(prediction, bands, commentary)

    colL, colR = st.columns([1, 1])
    with colL:
        st.markdown(
            f"""
            <div class="metric-card">
            <h4 style="color:{commentary['color']}">Niveau : {commentary['label']}</h4>
            <p>{commentary['description']}</p>
            <p class="small-note">{interp.simple_percentile_sentence(commentary)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if commentary["forces"]:
            st.markdown("**✅ Points forts**")
            for f in commentary["forces"]:
                st.markdown(f"- {f}")
        if commentary["faiblesses"]:
            st.markdown("**⚠️ Points de vigilance**")
            for f in commentary["faiblesses"]:
                st.markdown(f"- {f}")

    with colR:
        st.markdown(
            f"""
            <div class="verdict-box" style="background-color:{reco['color']}">
            <h4>🎯 Verdict : {reco['verdict']}</h4>
            <p>{reco['justification']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(reliability)

    with st.expander("Voir toutes les statistiques du joueur"):
        st.dataframe(player_row.to_frame().T, use_container_width=True, hide_index=True)

    st.markdown("---")
    X_train_ref = bundle["X_train"]
    row_features = player_row[schema["all_features"]].to_frame().T
    contrib_df = render_shap_explanation(pipeline_used, best_name, X_train_ref, row_features, schema, technical=False)

    st.markdown("### 📄 Rapport recruteur")
    st.caption("Genere un document PDF pret a etre partage ou archive, avec la note, le verdict et l'explication de la prediction.")
    identity_dict = {
        "Joueur": player_row[id_col],
        "Equipe": player_row[team_col] if team_col else "—",
        "Poste": player_row[pos_col] if pos_col else "—",
    }
    render_report_button(
        report_key=f"chercher_{player_name}",
        generate_fn=lambda: build_report_bytes(
            identity_dict, actual, commentary, reco, reliability, contrib_df,
            key_stats={target_col: f"{actual:.2f}"},
        ),
        file_label=f"rapport_{str(player_row[id_col]).replace(' ', '_')}.pdf",
    )


elif mode == "🎯 Recruteur (simple)" and page == "Comparer 2 joueurs":
    st.title("⚖️ Comparer deux joueurs")
    st.markdown("Selectionnez deux joueurs pour les comparer statistique par statistique et obtenir une synthese.")

    id_col = schema["identity_col"]
    team_col = schema["team_col"]
    pos_col = schema["position_col"]
    target_col = schema["target"]

    all_names = sorted(df[id_col].astype(str).unique())
    c1, c2 = st.columns(2)
    with c1:
        player1_name = st.selectbox(f"{id_col} 1", all_names, key="cmp_p1")
    with c2:
        others = [p for p in all_names if p != player1_name]
        player2_name = st.selectbox(f"{id_col} 2", others, key="cmp_p2")

    row1 = df[df[id_col].astype(str) == player1_name].iloc[0]
    row2 = df[df[id_col].astype(str) == player2_name].iloc[0]

    if pos_col and row1[pos_col] != row2[pos_col]:
        st.warning(
            "⚠️ Ces deux profils n'appartiennent pas au meme groupe/poste — la comparaison "
            "directe est moins pertinente si la cible favorise certains groupes. "
            "Interpretez la synthese avec prudence.",
            icon="⚠️",
        )

    st.markdown("---")
    colA, colB = st.columns(2)
    for col, row in zip([colA, colB], [row1, row2]):
        with col:
            st.markdown(f"### {row[id_col]}")
            caption_parts = [str(row[c]) for c in (team_col, pos_col) if c]
            if caption_parts:
                st.caption(" — ".join(caption_parts))
            st.metric(target_col.replace("_", " "), f"{row[target_col]:.2f}")

    st.markdown("### Comparaison detaillee")
    if schema["is_default"]:
        comp_table = interp.compare_two_players(row1, row2)
    else:
        comp_table = interp.compare_two_players_generic(row1, row2, schema, df)
    st.dataframe(comp_table, use_container_width=True, hide_index=True)

    if schema["is_default"]:
        verdict = interp.comparison_verdict(row1, row2)
    else:
        verdict = interp.comparison_verdict_generic(row1, row2, schema)
    st.markdown(
        f"""
        <div class="verdict-box" style="background-color:{verdict['color']}">
        <h4>🎯 Synthese</h4>
        <p>{verdict['text']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if schema["is_default"]:
        st.markdown("### Comparaison visuelle (buts et passes decisives par 90 minutes)")
        viz_df = pd.DataFrame({
            "Joueur": [row1["Joueur"], row2["Joueur"], row1["Joueur"], row2["Joueur"]],
            "Metrique": ["Buts / 90 min", "Buts / 90 min", "Passes decisives / 90 min", "Passes decisives / 90 min"],
            "Valeur": [row1["Buts_Par_90"], row2["Buts_Par_90"], row1["Passes_Decisives_Par_90"], row2["Passes_Decisives_Par_90"]],
        })
    else:
        top2 = interp._ranked_features_by_correlation(df, target_col, schema["num_features"], top_n=2)
        rows = []
        for feat_col, _, _ in top2:
            label = ex.friendly_label(feat_col)
            rows.append({"Joueur": str(row1[id_col]), "Metrique": label, "Valeur": row1[feat_col]})
            rows.append({"Joueur": str(row2[id_col]), "Metrique": label, "Valeur": row2[feat_col]})
        viz_df = pd.DataFrame(rows)
        st.markdown("### Comparaison visuelle (variables les plus determinantes)")
    fig = px.bar(viz_df, x="Metrique", y="Valeur", color="Joueur", barmode="group")
    st.plotly_chart(fig, use_container_width=True)


elif mode == "🎯 Recruteur (simple)" and page == "Top profils":
    st.title("🏆 Top profils")
    st.markdown("Classement des meilleurs profils de la base selon la variable cible, filtrable par groupe/poste.")

    bundle = get_bundle(df, schema)
    bands = bundle["bands"]

    id_col = schema["identity_col"]
    team_col = schema["team_col"]
    pos_col = schema["position_col"]
    target_col = schema["target"]

    if schema["is_default"]:
        c1, c2, c3 = st.columns(3)
        with c1:
            position_choice = st.selectbox("Poste", ["Tous les postes"] + sorted(df["Groupe_Poste"].unique()))
        with c2:
            n_top = st.slider("Nombre de profils affiches", 3, 10, 5)
        with c3:
            min_minutes = st.slider("Minutes minimum jouees", 0, 3000, 450, step=90,
                                     help="Filtre les joueurs ayant trop peu joue pour que leurs statistiques soient fiables.")
        if position_choice == "Tous les postes":
            st.info(
                "⚠️ Classement toutes positions confondues : les attaquants dominent naturellement "
                "(la note recompense surtout buts et passes decisives). Filtrez par poste pour "
                "comparer des profils vraiment comparables.",
                icon="⚠️",
            )
        top_df = interp.rank_top_players(df, n=n_top, position=position_choice, min_minutes=min_minutes)
    else:
        c1, c2 = st.columns(2)
        with c1:
            position_choice = st.selectbox(
                pos_col if pos_col else "Groupe",
                ["Tous les profils"] + (sorted(df[pos_col].dropna().unique()) if pos_col else []),
            )
        with c2:
            n_top = st.slider("Nombre de profils affiches", 3, 10, 5)
        top_df = interp.rank_top_players_generic(df, schema, n=n_top, position_value=position_choice)

    if top_df.empty:
        st.warning("Aucun profil ne correspond a ces filtres.")
    else:
        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            stats = row[schema["all_features"]].to_dict()
            if schema["is_default"]:
                commentary = interp.generate_commentary(stats, row[target_col], df, bands, row["Groupe_Poste"])
            else:
                pos_value = row[pos_col] if pos_col else None
                commentary = interp.generate_commentary_generic(stats, row[target_col], df, bands, schema, position_value=pos_value)
            reco = interp.recruitment_recommendation(row[target_col], bands, commentary)

            c1, c2 = st.columns([3, 1])
            with c1:
                header = f"#{rank} — {row[id_col]}"
                extras = [str(row[c]) for c in (team_col, pos_col) if c]
                if extras:
                    header += f" ({', '.join(extras)})"
                st.markdown(f"#### {header}")
                st.markdown(
                    f"<span style='color:{commentary['color']}; font-weight:600'>{commentary['label']}</span> "
                    f"— {commentary['description']}",
                    unsafe_allow_html=True,
                )
                if commentary["forces"]:
                    st.caption("✅ " + " · ".join(commentary["forces"][:2]))
            with c2:
                st.metric(target_col.replace("_", " "), f"{row[target_col]:.2f}")
                st.markdown(
                    f"<div style='background-color:{reco['color']}; color:white; padding:6px 10px;"
                    f"border-radius:8px; text-align:center; font-size:0.82em; font-weight:600'>{reco['verdict']}</div>",
                    unsafe_allow_html=True,
                )
            st.markdown("---")


elif mode == "🎯 Recruteur (simple)" and page == "Simuler un profil":
    st.title("🎛️ Simuler un profil")
    st.markdown(
        """
        Vous suivez un profil qui n'est pas dans notre base (jeune talent, autre
        championnat, essai) ? Entrez ses statistiques pour obtenir une estimation
        et une recommandation.
        """
    )

    bundle = get_bundle(df, schema)
    results = bundle["results"]
    best_name = bundle["best_name"]
    bands = bundle["bands"]
    target_col = schema["target"]

    st.subheader("Profil simule")

    if schema["is_default"]:
        c1, c2, c3 = st.columns(3)
        with c1:
            position = st.selectbox("Poste", sorted(df["Groupe_Poste"].unique()))
            apparitions = st.slider("Matchs joues", 0, 38, 25)
            minutes = st.slider("Minutes jouees (saison)", 0, 3420, int(apparitions * 75))
        with c2:
            buts = st.number_input("Buts marques", 0, 40, 5)
            passes_d = st.number_input("Passes decisives", 0, 25, 3)
            clean_sheets = st.number_input("Matchs sans encaisser (def./gardiens)", 0, 25, 0)
        with c3:
            cartons_j = st.number_input("Cartons jaunes", 0, 15, 2)
            cartons_r = st.number_input("Cartons rouges", 0, 3, 0)
            discipline_cat = st.selectbox("Comportement disciplinaire", sorted(df["Categorie_Discipline"].unique()))

        if position in ("DEF", "GAR"):
            st.warning(
                "⚠️ Un defenseur ou un gardien excellent obtiendra naturellement une note plus "
                "basse qu'un attaquant moyen (la note recompense surtout les buts/passes). "
                "Jugez le verdict en comparaison avec des joueurs du meme poste.",
                icon="⚠️",
            )

        minutes_par_app = minutes / apparitions if apparitions > 0 else 0
        contributions = buts + passes_d
        buts_par_90 = (buts / minutes * 90) if minutes > 0 else 0
        passes_par_90 = (passes_d / minutes * 90) if minutes > 0 else 0
        contrib_par_90 = (contributions / minutes * 90) if minutes > 0 else 0
        minutes_par_but = (minutes / buts) if buts > 0 else (minutes if minutes > 0 else 1)
        minutes_par_passe = (minutes / passes_d) if passes_d > 0 else (minutes if minutes > 0 else 1)
        score_discipline = cartons_j * 1 + cartons_r * 3
        pct_clean_sheets = (clean_sheets / apparitions * 100) if apparitions > 0 else 0

        stats_sim = {
            "Apparitions": apparitions, "Minutes": minutes, "Minutes_Par_Apparition": minutes_par_app,
            "Buts": buts, "Passes_Decisives": passes_d, "Contributions_But": contributions,
            "Buts_Par_90": buts_par_90, "Passes_Decisives_Par_90": passes_par_90,
            "Contributions_But_Par_90": contrib_par_90, "Minutes_Par_But": minutes_par_but,
            "Minutes_Par_Passe_Decisive": minutes_par_passe, "Cartons_Jaunes": cartons_j,
            "Cartons_Rouges": cartons_r, "Score_Discipline": score_discipline,
            "Clean_Sheets": clean_sheets, "Pourcentage_Clean_Sheets": pct_clean_sheets,
            "Groupe_Poste": position, "Categorie_Discipline": discipline_cat,
        }
        position_value = position
    else:
        stats_sim, position_value = render_generic_simulator_form(df, schema, key_prefix="simple_")

    if st.button("🔮 Obtenir la recommandation", type="primary"):
        pipeline_used = results[best_name]["pipeline"]
        prediction = pl.predict_one(pipeline_used, stats_sim, all_features=schema["all_features"])
        if schema["is_default"]:
            commentary = interp.generate_commentary(stats_sim, prediction, df, bands, position_value)
        else:
            commentary = interp.generate_commentary_generic(stats_sim, prediction, df, bands, schema, position_value=position_value)
        reco = interp.recruitment_recommendation(prediction, bands, commentary)
        st.session_state["sim_result_simple"] = {
            "prediction": prediction, "commentary": commentary, "reco": reco,
            "stats_sim": stats_sim, "position": position_value,
        }

    if "sim_result_simple" in st.session_state:
        res = st.session_state["sim_result_simple"]
        prediction, commentary, reco = res["prediction"], res["commentary"], res["reco"]
        stats_sim_r, position_r = res["stats_sim"], res["position"]

        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric(f"{target_col.replace('_',' ')} estimee", f"{prediction:.2f}")
            st.markdown(
                f"<p style='color:{commentary['color']}; font-weight:bold; font-size:1.2em'>{commentary['label']}</p>",
                unsafe_allow_html=True,
            )
            st.caption(commentary["description"])
        with c2:
            st.markdown(
                f"""
                <div class="verdict-box" style="background-color:{reco['color']}">
                <h4>🎯 Verdict : {reco['verdict']}</h4>
                <p>{reco['justification']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        colL, colR = st.columns(2)
        with colL:
            st.markdown("**✅ Points forts identifies**")
            if commentary["forces"]:
                for f in commentary["forces"]:
                    st.markdown(f"- {f}")
            else:
                st.markdown("- Aucun point fort marquant releve.")
        with colR:
            st.markdown("**⚠️ Points de vigilance**")
            if commentary["faiblesses"]:
                for f in commentary["faiblesses"]:
                    st.markdown(f"- {f}")
            else:
                st.markdown("- Aucun signal negatif marquant.")

        reliability = (
            interp.simple_reliability_sentence(results, best_name) if schema["is_default"]
            else interp.simple_reliability_sentence_generic(results, best_name, len(df))
        )
        st.caption(reliability)

        if schema["position_col"] and position_r is not None:
            st.markdown("### Ce profil compare aux profils existants du meme groupe")
            peers = df[df[schema["position_col"]] == position_r]
            fig2 = px.histogram(peers, x=target_col, nbins=15, title=f"Profils existants — {position_r}")
            fig2.add_vline(x=prediction, line_dash="dash", line_color="red", annotation_text="Ce profil")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")
        row_features_sim = pd.DataFrame([stats_sim_r])[schema["all_features"]]
        contrib_df = render_shap_explanation(
            results[best_name]["pipeline"], best_name, bundle["X_train"], row_features_sim, schema, technical=False
        )

        st.markdown("### 📄 Rapport recruteur")
        st.caption("Genere un document PDF resumant ce profil simule, pret a etre partage.")
        sim_identity = {"Joueur": "Profil simule", "Equipe": "—", "Poste": position_r if position_r else "—"}
        render_report_button(
            report_key="simuler_profil",
            generate_fn=lambda: build_report_bytes(
                sim_identity, prediction, commentary, reco, reliability, contrib_df,
                key_stats={target_col: f"{prediction:.2f}"},
            ),
            file_label="rapport_profil_simule.pdf",
        )
    else:
        st.info("Renseignez le profil ci-dessus puis cliquez sur **Obtenir la recommandation**.")


# ======================================================================
# ===========================  MODE ANALYSTE  ==========================
# ======================================================================

elif mode == "🔬 Analyste (technique)" and page == "Vue d'ensemble technique":
    st.title("⚽ Sport Analytique — Vue d'ensemble technique")
    st.markdown(
        """
        Documentation de la chaine de traitement complete, destinee au rapport du
        mini-projet et a la soutenance : EDA -> Encodage -> Standardisation ->
        Modelisation (ElasticNet / GBM / MLP) -> Interpretation.
        """
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes dans la base", len(df))
    if schema["team_col"]:
        c2.metric(schema["team_col"], df[schema["team_col"]].nunique())
    c3.metric("Variables analysees", df.shape[1])
    if schema["position_col"]:
        c4.metric(schema["position_col"], df[schema["position_col"]].nunique())
    if not schema["is_default"]:
        st.caption(
            f"Jeu de donnees personnalise : **{st.session_state.custom_df_name}** — "
            f"cible = `{schema['target']}`, {len(schema['num_features'])} variables numeriques, "
            f"{len(schema['cat_features'])} variables categorielles."
        )
    st.info(
        f"⚠️ Echantillon reduit (n={len(df)}). Attention particuliere portee a la regularisation "
        "des modeles (L1/L2) et a la validation croisee plutot qu'a un simple split isole.",
        icon="⚠️",
    )
    st.markdown(
        "Utilisez le menu de gauche pour parcourir l'EDA, le pretraitement, la comparaison "
        "des modeles, ou les vues detaillees Fiche Joueur / Simulateur (avec choix du modele "
        "et metriques completes, contrairement au mode Recruteur)."
    )

# ======================================================================
# PAGE 1 : EDA
# ======================================================================

elif page == "1. Exploration des donnees (EDA)":
    st.title("1. Exploration et analyse descriptive (EDA)")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Vue d'ensemble", "Distributions", "Colinearite", "Par groupe"]
    )

    with tab1:
        st.subheader("Apercu du jeu de donnees")
        st.dataframe(df.head(10), use_container_width=True)
        st.subheader("Statistiques descriptives (variables numeriques)")
        st.dataframe(
            df[schema["num_features"] + [schema["target"]]].describe().T.round(2),
            use_container_width=True,
        )
        if schema["is_default"]:
            st.markdown(
                f"""
                **Composition de l'echantillon :** {len(df)} joueurs, {df['Equipe'].nunique()} equipes
                de Premier League, saison 2023/24.
                Repartition par poste : {df['Groupe_Poste'].value_counts().to_dict()}
                """
            )
        else:
            parts = [f"{len(df)} lignes"]
            if schema["team_col"]:
                parts.append(f"{df[schema['team_col']].nunique()} valeurs distinctes de {schema['team_col']}")
            st.markdown(f"**Composition de l'echantillon :** {', '.join(parts)}.")
            if schema["position_col"]:
                st.markdown(f"Repartition par {schema['position_col']} : {df[schema['position_col']].value_counts().to_dict()}")

    with tab2:
        st.subheader(f"Repartition de la variable cible : {schema['target']}")
        fig = px.histogram(
            df, x=schema["target"], nbins=20, marginal="box",
            title=f"Distribution de {schema['target']}",
            color_discrete_sequence=["#3d9e5e"],
        )
        st.plotly_chart(fig, use_container_width=True)

        if schema["is_default"]:
            st.subheader("Repartition par categorie de performance (etiquette d'origine)")
            cat_counts = df["Categorie_Performance"].value_counts().reset_index()
            cat_counts.columns = ["Categorie", "Nombre"]
            fig2 = px.bar(cat_counts, x="Categorie", y="Nombre", color="Categorie")
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Distribution d'une variable numerique au choix")
        var_choice = st.selectbox("Variable a explorer", schema["num_features"], index=min(6, len(schema["num_features"]) - 1))
        fig3 = px.histogram(df, x=var_choice, nbins=20, color_discrete_sequence=["#4c7cf0"])
        st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        st.subheader(f"Matrice de correlation (variables numeriques vs {schema['target']})")
        corr_cols = schema["num_features"] + [schema["target"]]
        corr = df[corr_cols].corr().round(2)
        fig4 = px.imshow(
            corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            aspect="auto", title="Matrice de correlation",
        )
        fig4.update_layout(height=650)
        st.plotly_chart(fig4, use_container_width=True)

        if schema["is_default"]:
            st.warning(
                "⚠️ **Colinearite detectee** : les variables 'totaux' (Buts, Passes_Decisives, "
                "Contributions_But) sont tres fortement correlees a leurs equivalents 'Par 90' "
                "(coefficients > 0.85). Cette redondance est **volontairement geree** par la "
                "regularisation L1/L2 d'ElasticNet plutot que par une suppression manuelle de "
                "variables, conformement a la consigne du mini-projet sur l'attention "
                "particuliere a porter a la regularisation vu la petite taille de l'echantillon.",
                icon="⚠️",
            )
            st.markdown("### Variables exclues du modele et justification")
            excl_df = pd.DataFrame(
                [{"Variable": k, "Raison de l'exclusion": v} for k, v in pl.EXCLUDED_COLUMNS.items()]
            )
            st.dataframe(excl_df, use_container_width=True, hide_index=True)
        else:
            high_corr = corr[schema["target"]].drop(schema["target"]).abs().sort_values(ascending=False)
            strong = high_corr[high_corr > 0.85]
            if len(strong):
                st.warning(
                    "⚠️ **Colinearite forte avec la cible detectee** pour : " +
                    ", ".join(f"{c} ({v:.2f})" for c, v in strong.items()) +
                    ". Verifiez qu'il ne s'agit pas d'une fuite de donnees (variable derivee de la cible).",
                    icon="⚠️",
                )
            else:
                st.info("Aucune colinearite extreme (> 0.85) detectee entre une variable et la cible.", icon="ℹ️")

    with tab4:
        if schema["position_col"]:
            st.subheader(f"Comparaison par {schema['position_col']}")
            fig5 = px.box(
                df, x=schema["position_col"], y=schema["target"], color=schema["position_col"],
                points="all", title=f"{schema['target']} par {schema['position_col']}",
            )
            st.plotly_chart(fig5, use_container_width=True)

            metric_options = schema["num_features"] if schema["num_features"] else [schema["target"]]
            metric_poste = st.selectbox("Comparer une autre variable par groupe", metric_options)
            fig6 = px.box(df, x=schema["position_col"], y=metric_poste, color=schema["position_col"], points="all")
            st.plotly_chart(fig6, use_container_width=True)
        else:
            st.info("Aucune colonne de regroupement (poste/categorie) detectee dans ce jeu de donnees.", icon="ℹ️")

# ======================================================================
# PAGE 2 : PRETRAITEMENT
# ======================================================================

elif page == "2. Pretraitement":
    st.title("2. Pretraitement des donnees")

    st.markdown(
        """
        Le pretraitement repose sur deux etapes appliquees **exclusivement au sein
        d'un `Pipeline` scikit-learn**, afin que l'encodage et la standardisation
        soient recalcules a chaque pli de validation croisee a partir du train
        uniquement (aucune fuite d'information vers le test).
        """
    )

    tab0, tab1, tab2, tab3 = st.tabs(["Qualite des donnees", "Selection des variables", "Encodage (dummy)", "Standardisation"])

    with tab0:
        st.subheader("Nettoyage applique avant entrainement")
        st.markdown(
            "Ce nettoyage est applique **systematiquement**, au jeu de donnees par defaut "
            "comme a tout fichier importe, une fois le schema (cible + features) connu."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Lignes initiales", cleaning_report["n_initial"])
        c2.metric("Doublons stricts supprimes", cleaning_report["n_duplicates_removed"])
        c3.metric("Lignes finales", cleaning_report["n_final"])
        st.caption(f"Lignes retirees pour valeurs manquantes sur les colonnes utilisees par le modele : {cleaning_report['n_missing_dropped']}")

        if cleaning_report["identity_duplicates"]:
            st.warning(
                "⚠️ Identifiants presents plusieurs fois avec des statistiques differentes "
                "(a verifier manuellement -- homonyme possible ou vrai doublon) : " +
                ", ".join(cleaning_report["identity_duplicates"]),
                icon="⚠️",
            )
        else:
            st.caption("✅ Aucun doublon d'identite detecte.")

        st.markdown("#### Valeurs aberrantes (methode IQR, facteur 1.5)")
        st.markdown(
            r"""
            Une valeur est consideree aberrante si elle sort de l'intervalle
            $[Q1 - 1.5 \times IQR,\ Q3 + 1.5 \times IQR]$. Ces valeurs sont **toujours
            detectees et affichees**, mais **non supprimees par defaut** : dans un
            contexte sportif, une valeur extreme correspond souvent a une performance
            reelle exceptionnelle (ex. saison à 27 buts) plutot qu'a une erreur de saisie.
            La suppression automatique et silencieuse serait donc trompeuse.
            """
        )
        if cleaning_report["outliers"]:
            rows = [
                {
                    "Variable": col, "Nb aberrantes": info["count"],
                    "Borne basse": round(info["lower"], 2), "Borne haute": round(info["upper"], 2),
                    "Exemples": ", ".join(str(v) for v in info["examples"]),
                }
                for col, info in cleaning_report["outliers"].items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.info(
                f"Plafonnement (winsorisation) actuellement "
                f"{'**active**' if cleaning_report['outliers_capped'] else '**desactive**'} "
                "— reglable via la sidebar (section « Qualite des donnees »).",
                icon="ℹ️",
            )
        else:
            st.success("Aucune valeur aberrante detectee sur les variables numeriques retenues.", icon="✅")

    with tab1:
        st.subheader("Variables retenues comme features")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Variables numeriques ({len(schema['num_features'])})**")
            st.dataframe(pd.DataFrame({"Variable": schema["num_features"]}), hide_index=True, use_container_width=True)
        with c2:
            st.markdown(f"**Variables categorielles ({len(schema['cat_features'])})**")
            st.dataframe(pd.DataFrame({"Variable": schema["cat_features"]}), hide_index=True, use_container_width=True)
        st.markdown(f"**Variable cible :** `{schema['target']}`")

    with tab2:
        st.subheader("Encodage dummy (One-Hot, `drop='first'`)")
        st.markdown(
            """
            Chaque modalite des variables categorielles est transformee en colonne
            binaire (0/1). La modalite de reference est supprimee (`drop='first'`)
            pour eviter le **piege de la variable factice** (multicolinearite parfaite),
            important en particulier pour ElasticNet.
            """
        )
        if schema["cat_features"]:
            example_cols = [schema["identity_col"]] + schema["cat_features"] if schema["identity_col"] else schema["cat_features"]
            example = df[example_cols].head(6).copy()
            encoded_example = pd.get_dummies(example, columns=schema["cat_features"], drop_first=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Avant encodage**")
                st.dataframe(example, hide_index=True, use_container_width=True)
            with c2:
                st.markdown("**Apres encodage (extrait)**")
                st.dataframe(encoded_example, hide_index=True, use_container_width=True)
        else:
            st.info("Aucune variable categorielle selectionnee pour ce jeu de donnees.", icon="ℹ️")

    with tab3:
        st.subheader("Standardisation (Z-score)")
        st.markdown(
            r"""
            Chaque variable numerique est centree-reduite : $z = \dfrac{x - \mu}{\sigma}$.
            Indispensable pour ElasticNet (penalisation sensible a l'echelle) et le MLP
            (convergence de la descente de gradient), et neutre pour le GBM.
            """
        )
        var_std = st.selectbox("Variable a visualiser avant/apres standardisation", schema["num_features"], index=min(6, len(schema["num_features"]) - 1))
        raw = df[var_std]
        standardized = (raw - raw.mean()) / raw.std()

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(raw, nbins=15, title=f"Avant : {var_std}", color_discrete_sequence=["#c0392b"])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Moyenne = {raw.mean():.2f} | Ecart-type = {raw.std():.2f}")
        with c2:
            fig2 = px.histogram(standardized, nbins=15, title=f"Apres : {var_std} (standardise)", color_discrete_sequence=["#3d9e5e"])
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
            st.caption(f"Moyenne = {standardized.mean():.2f} | Ecart-type = {standardized.std():.2f}")

# ======================================================================
# PAGE 3 : MODELISATION
# ======================================================================

elif page == "3. Modelisation & Comparaison":
    st.title("3. Modelisation predictive - Competition d'algorithmes")

    with st.spinner("Preparation..."):
        bundle = get_bundle(df, schema)
    results = bundle["results"]
    best_name = bundle["best_name"]

    st.success(
        f"✅ Entrainement termine sur {len(bundle['X_train'])} joueurs (train) / "
        f"{len(bundle['X_test'])} joueurs (test). Meilleur modele : **{pl.MODEL_LABELS[best_name]}**",
        icon="✅",
    )

    st.subheader("Tableau comparatif des performances (ensemble de test)")
    rows = []
    for name, r in results.items():
        rows.append({
            "Modele": pl.MODEL_LABELS[name],
            "RMSE (test)": round(r["metrics_test"]["RMSE"], 3),
            "MAE (test)": round(r["metrics_test"]["MAE"], 3),
            "R2 (test)": round(r["metrics_test"]["R2"], 3),
            "R2 (CV, 5-fold)": round(r["cv_r2_mean"], 3),
        })
    comp_df = pd.DataFrame(rows).sort_values("R2 (test)", ascending=False)
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    fig = go.Figure()
    for metric in ["R2 (test)", "R2 (CV, 5-fold)"]:
        fig.add_trace(go.Bar(name=metric, x=comp_df["Modele"], y=comp_df[metric]))
    fig.update_layout(title="Comparaison du R2 par modele", barmode="group", yaxis_title="R2")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"""
        ### Interpretation
        - **{pl.MODEL_LABELS[best_name]}** obtient les meilleures performances sur l'ensemble de test
          (R2 = {results[best_name]['metrics_test']['R2']:.3f}), et sera utilise par defaut pour les
          predictions dans les vues detaillees Fiche Joueur / Simulateur, ainsi que dans le mode Recruteur.
        """
    )
    if best_name == "ElasticNet" and results["MLP"]["metrics_test"]["R2"] < results["ElasticNet"]["metrics_test"]["R2"]:
        st.info(
            "💡 **Point pedagogique** : le MLP (Deep Learning), plus complexe, sous-performe ici "
            "par rapport a ElasticNet. Avec seulement 52 observations, un modele lineaire "
            "regularise generalise generalement mieux qu'un reseau de neurones, qui a besoin "
            "de davantage de donnees pour estimer correctement ses nombreux parametres. "
            "Ceci illustre concretement la consigne de l'enonce sur l'importance de la "
            "regularisation (L1/L2) face a un petit echantillon.",
            icon="💡",
        )

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["Hyperparametres retenus", "Coefficients ElasticNet", "Importance des variables (GBM)"])

    with tab1:
        for name, r in results.items():
            st.markdown(f"**{pl.MODEL_LABELS[name]}**")
            st.json(r["best_params"])

    with tab2:
        st.markdown(
            "Coefficients d'ElasticNet apres standardisation : leur magnitude est directement "
            "comparable et indique l'impact relatif de chaque variable sur la Note d'Efficacite."
        )
        preproc_ref = results["ElasticNet"]["pipeline"].named_steps["prep"]
        coef_df = pl.get_elasticnet_coefficients(results, schema["num_features"], schema["cat_features"])
        fig_coef = px.bar(
            coef_df.head(15), x="Coefficient", y="Variable", orientation="h",
            color="Coefficient", color_continuous_scale="RdBu_r",
            title="Top 15 coefficients ElasticNet (variables standardisees)",
        )
        fig_coef.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_coef, use_container_width=True)

    with tab3:
        imp_df = pl.get_gbm_feature_importance(results, schema["num_features"], schema["cat_features"])
        fig_imp = px.bar(
            imp_df.head(15), x="Importance", y="Variable", orientation="h",
            title="Top 15 variables les plus importantes (Gradient Boosting)",
            color_discrete_sequence=["#4c7cf0"],
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Predictions vs valeurs reelles (ensemble de test)")
    model_for_scatter = st.selectbox("Modele a visualiser", list(results.keys()), format_func=lambda x: pl.MODEL_LABELS[x])
    y_test = bundle["y_test"]
    pred = results[model_for_scatter]["pred_test"]
    scatter_df = pd.DataFrame({"Reel": y_test.values, "Predit": pred})
    fig_sc = px.scatter(scatter_df, x="Reel", y="Predit", title=f"Reel vs Predit - {pl.MODEL_LABELS[model_for_scatter]}")
    min_v, max_v = scatter_df.min().min(), scatter_df.max().max()
    fig_sc.add_shape(type="line", x0=min_v, y0=min_v, x1=max_v, y1=max_v, line=dict(color="gray", dash="dash"))
    st.plotly_chart(fig_sc, use_container_width=True)

# ======================================================================
# PAGE 4 : FICHE JOUEUR DETAILLEE (mode Analyste)
# ======================================================================

elif page == "4. Fiche Joueur (detaillee)":
    st.title("4. Fiche Joueur - Vue detaillee (Analyste)")
    st.markdown("Version technique : choix du modele, metriques de fiabilite completes, comparaison inter-modeles.")

    with st.spinner("Chargement des modeles..."):
        bundle = get_bundle(df, schema)
    results = bundle["results"]
    best_name = bundle["best_name"]
    bands = bundle["bands"]

    id_col = schema["identity_col"]
    team_col = schema["team_col"]
    pos_col = schema["position_col"]
    target_col = schema["target"]

    c1, c2 = st.columns([2, 1])
    with c1:
        team_filter = st.multiselect(
            f"Filtrer par {team_col.lower()} (optionnel)", sorted(df[team_col].dropna().unique())
        ) if team_col else []
    with c2:
        pos_filter = st.multiselect(
            f"Filtrer par {pos_col.lower()} (optionnel)", sorted(df[pos_col].dropna().unique())
        ) if pos_col else []

    filtered = df.copy()
    if team_col and team_filter:
        filtered = filtered[filtered[team_col].isin(team_filter)]
    if pos_col and pos_filter:
        filtered = filtered[filtered[pos_col].isin(pos_filter)]

    player_name = st.selectbox(id_col, sorted(filtered[id_col].astype(str).unique()))
    model_choice = st.selectbox(
        "Modele utilise pour la prediction", list(results.keys()),
        index=list(results.keys()).index(best_name),
        format_func=lambda x: pl.MODEL_LABELS[x] + (" (recommande)" if x == best_name else ""),
    )

    player_row = df[df[id_col].astype(str) == player_name].iloc[0]
    stats = player_row[schema["all_features"]].to_dict()
    pipeline_used = results[model_choice]["pipeline"]
    prediction = pl.predict_one(pipeline_used, stats, all_features=schema["all_features"])
    actual = player_row[target_col]

    if schema["is_default"] and player_row["Groupe_Poste"] in ("DEF", "GAR"):
        st.warning(
            "⚠️ La Note d'Efficacite est fortement correlee aux buts et passes decisives "
            "(corr. ~0.91 sur l'ensemble du dataset). Les defenseurs et gardiens obtiennent "
            "structurellement des notes plus basses, independamment de leur qualite reelle a "
            "leur poste. Comparez ce joueur **uniquement a des joueurs du meme poste**, "
            "jamais a un attaquant.",
            icon="⚠️",
        )

    st.markdown("---")
    subtitle = f"⚽ {player_row[id_col]}"
    if team_col:
        subtitle += f" — {player_row[team_col]}"
    if pos_col:
        subtitle += f" ({player_row[pos_col]})"
    st.subheader(subtitle)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{target_col} reelle", f"{actual:.2f}")
    c2.metric(f"{target_col} predite", f"{prediction:.2f}", delta=f"{prediction - actual:+.2f}")
    if schema["is_default"]:
        c3.metric("Buts / Passes D.", f"{player_row['Buts']} / {player_row['Passes_Decisives']}")
        c4.metric("Minutes jouees", f"{int(player_row['Minutes'])}")
    else:
        top_feats = interp._ranked_features_by_correlation(df, target_col, schema["num_features"], top_n=2)
        for col_widget, (feat_col, _, _) in zip([c3, c4], top_feats):
            val = player_row[feat_col]
            disp = f"{val:.1f}" if isinstance(val, float) else val
            col_widget.metric(ex.friendly_label(feat_col), disp)

    if schema["is_default"]:
        commentary = interp.generate_commentary(stats, prediction, df, bands, player_row["Groupe_Poste"])
    else:
        pos_value = player_row[pos_col] if pos_col else None
        commentary = interp.generate_commentary_generic(stats, prediction, df, bands, schema, position_value=pos_value)
    reco = interp.recruitment_recommendation(prediction, bands, commentary)

    colL, colR = st.columns([1, 1])
    with colL:
        st.markdown(
            f"""
            <div class="metric-card">
            <h4 style="color:{commentary['color']}">Niveau : {commentary['label']}</h4>
            <p>{commentary['description']}</p>
            <p class="small-note">Percentile global (toutes positions confondues) : {commentary['percentile_global']:.0f}e percentile</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if commentary["forces"]:
            st.markdown("**✅ Points forts**")
            for f in commentary["forces"]:
                st.markdown(f"- {f}")
        if commentary["faiblesses"]:
            st.markdown("**⚠️ Points de vigilance**")
            for f in commentary["faiblesses"]:
                st.markdown(f"- {f}")

    with colR:
        st.markdown(
            f"""
            <div class="verdict-box" style="background-color:{reco['color']}">
            <h4>🎯 Verdict recrutement : {reco['verdict']}</h4>
            <p>{reco['justification']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(interp.model_reliability_note(results, model_choice))

    st.markdown("---")
    st.subheader("Comparaison predictions - tous les modeles")
    all_preds = {name: pl.predict_one(r["pipeline"], stats, all_features=schema["all_features"]) for name, r in results.items()}
    pred_df = pd.DataFrame({"Modele": [pl.MODEL_LABELS[k] for k in all_preds], "Prediction": list(all_preds.values())})
    fig = px.bar(pred_df, x="Modele", y="Prediction", color="Modele", title="Prediction selon chaque algorithme")
    fig.add_hline(y=actual, line_dash="dash", annotation_text="Valeur reelle", line_color="white")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Voir toutes les statistiques brutes du joueur"):
        st.dataframe(player_row.to_frame().T, use_container_width=True, hide_index=True)

    st.markdown("---")
    row_features = player_row[schema["all_features"]].to_frame().T
    contrib_df = render_shap_explanation(pipeline_used, model_choice, bundle["X_train"], row_features, schema, technical=True)

    st.markdown("### 📄 Rapport recruteur")
    identity_dict = {
        "Joueur": player_row[id_col],
        "Equipe": player_row[team_col] if team_col else "—",
        "Poste": player_row[pos_col] if pos_col else "—",
    }
    render_report_button(
        report_key=f"detail_fiche_{player_name}_{model_choice}",
        generate_fn=lambda: build_report_bytes(
            identity_dict, actual, commentary, reco,
            interp.model_reliability_note(results, model_choice),
            contrib_df,
            key_stats={
                target_col: f"{actual:.2f}",
                "Modele utilise": pl.MODEL_LABELS[model_choice],
            },
        ),
        file_label=f"rapport_{str(player_row[id_col]).replace(' ', '_')}.pdf",
    )

# ======================================================================
# PAGE 5 : SIMULATEUR DETAILLE (mode Analyste)
# ======================================================================

elif page == "5. Simulateur (detaille)":
    st.title("5. Simulateur - Vue detaillee (Analyste)")
    st.markdown(
        """
        Version technique : choix du modele, variables derivees affichees, comparaison
        inter-modeles.
        """
    )

    with st.spinner("Chargement des modeles..."):
        bundle = get_bundle(df, schema)
    results = bundle["results"]
    best_name = bundle["best_name"]
    bands = bundle["bands"]
    target_col = schema["target"]

    st.subheader("Profil simule")

    if schema["is_default"]:
        c1, c2, c3 = st.columns(3)
        with c1:
            position = st.selectbox("Poste", sorted(df["Groupe_Poste"].unique()))
            apparitions = st.slider("Apparitions (matchs joues)", 0, 38, 25)
            minutes = st.slider("Minutes jouees (saison)", 0, 3420, int(apparitions * 75))
        with c2:
            buts = st.number_input("Buts marques", 0, 40, 5)
            passes_d = st.number_input("Passes decisives", 0, 25, 3)
            clean_sheets = st.number_input("Clean sheets (def./gardiens)", 0, 25, 0)
        with c3:
            cartons_j = st.number_input("Cartons jaunes", 0, 15, 2)
            cartons_r = st.number_input("Cartons rouges", 0, 3, 0)
            discipline_cat = st.selectbox("Categorie de discipline", sorted(df["Categorie_Discipline"].unique()))

        minutes_par_app = minutes / apparitions if apparitions > 0 else 0
        contributions = buts + passes_d
        buts_par_90 = (buts / minutes * 90) if minutes > 0 else 0
        passes_par_90 = (passes_d / minutes * 90) if minutes > 0 else 0
        contrib_par_90 = (contributions / minutes * 90) if minutes > 0 else 0
        minutes_par_but = (minutes / buts) if buts > 0 else (minutes if minutes > 0 else 1)
        minutes_par_passe = (minutes / passes_d) if passes_d > 0 else (minutes if minutes > 0 else 1)
        score_discipline = cartons_j * 1 + cartons_r * 3
        pct_clean_sheets = (clean_sheets / apparitions * 100) if apparitions > 0 else 0

        with st.expander("Voir les variables derivees calculees automatiquement (Par 90, etc.)"):
            st.json({
                "Minutes_Par_Apparition": round(minutes_par_app, 1),
                "Contributions_But": contributions,
                "Buts_Par_90": round(buts_par_90, 2),
                "Passes_Decisives_Par_90": round(passes_par_90, 2),
                "Contributions_But_Par_90": round(contrib_par_90, 2),
                "Minutes_Par_But": round(minutes_par_but, 1),
                "Minutes_Par_Passe_Decisive": round(minutes_par_passe, 1),
                "Score_Discipline": score_discipline,
                "Pourcentage_Clean_Sheets": round(pct_clean_sheets, 1),
            })

        stats_sim = {
            "Apparitions": apparitions, "Minutes": minutes, "Minutes_Par_Apparition": minutes_par_app,
            "Buts": buts, "Passes_Decisives": passes_d, "Contributions_But": contributions,
            "Buts_Par_90": buts_par_90, "Passes_Decisives_Par_90": passes_par_90,
            "Contributions_But_Par_90": contrib_par_90, "Minutes_Par_But": minutes_par_but,
            "Minutes_Par_Passe_Decisive": minutes_par_passe, "Cartons_Jaunes": cartons_j,
            "Cartons_Rouges": cartons_r, "Score_Discipline": score_discipline,
            "Clean_Sheets": clean_sheets, "Pourcentage_Clean_Sheets": pct_clean_sheets,
            "Groupe_Poste": position, "Categorie_Discipline": discipline_cat,
        }
        position_value = position
    else:
        stats_sim, position_value = render_generic_simulator_form(df, schema, key_prefix="detail_")

    model_choice = st.selectbox(
        "Modele utilise", list(results.keys()),
        index=list(results.keys()).index(best_name),
        format_func=lambda x: pl.MODEL_LABELS[x] + (" (recommande)" if x == best_name else ""),
        key="sim_model_detail",
    )

    if st.button("🔮 Predire", type="primary", key="predict_detail"):
        pipeline_used = results[model_choice]["pipeline"]
        prediction = pl.predict_one(pipeline_used, stats_sim, all_features=schema["all_features"])
        if schema["is_default"]:
            commentary = interp.generate_commentary(stats_sim, prediction, df, bands, position_value)
        else:
            commentary = interp.generate_commentary_generic(stats_sim, prediction, df, bands, schema, position_value=position_value)
        reco = interp.recruitment_recommendation(prediction, bands, commentary)
        st.session_state["sim_result_detail"] = {
            "prediction": prediction, "commentary": commentary, "reco": reco,
            "stats_sim": stats_sim, "position": position_value, "model_choice": model_choice,
        }

    if "sim_result_detail" in st.session_state:
        res = st.session_state["sim_result_detail"]
        prediction, commentary, reco = res["prediction"], res["commentary"], res["reco"]
        stats_sim_r, position_r, model_choice_r = res["stats_sim"], res["position"], res["model_choice"]

        st.markdown("---")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric(f"{target_col} predite", f"{prediction:.2f}")
            st.markdown(
                f"<p style='color:{commentary['color']}; font-weight:bold; font-size:1.2em'>{commentary['label']}</p>",
                unsafe_allow_html=True,
            )
            st.caption(commentary["description"])
        with c2:
            st.markdown(
                f"""
                <div class="verdict-box" style="background-color:{reco['color']}">
                <h4>🎯 Verdict recrutement : {reco['verdict']}</h4>
                <p>{reco['justification']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        colL, colR = st.columns(2)
        with colL:
            if commentary["forces"]:
                st.markdown("**✅ Points forts identifies**")
                for f in commentary["forces"]:
                    st.markdown(f"- {f}")
            else:
                st.markdown("**✅ Points forts identifies** : aucun point fort marquant releve.")
        with colR:
            if commentary["faiblesses"]:
                st.markdown("**⚠️ Points de vigilance**")
                for f in commentary["faiblesses"]:
                    st.markdown(f"- {f}")
            else:
                st.markdown("**⚠️ Points de vigilance** : aucun signal negatif marquant.")

        st.info(interp.model_reliability_note(results, model_choice_r), icon="ℹ️")

        st.markdown("### Comparaison avec l'ensemble des modeles")
        all_preds = {name: pl.predict_one(r["pipeline"], stats_sim_r, all_features=schema["all_features"]) for name, r in results.items()}
        pred_df = pd.DataFrame({"Modele": [pl.MODEL_LABELS[k] for k in all_preds], "Prediction": list(all_preds.values())})
        fig = px.bar(pred_df, x="Modele", y="Prediction", color="Modele")
        st.plotly_chart(fig, use_container_width=True)

        if schema["position_col"] and position_r is not None:
            st.markdown("### Positionnement par rapport aux profils existants (meme groupe)")
            peers = df[df[schema["position_col"]] == position_r]
            fig2 = px.histogram(peers, x=target_col, nbins=15, title=f"Distribution {target_col} — {position_r}")
            fig2.add_vline(x=prediction, line_dash="dash", line_color="red", annotation_text="Profil simule")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")
        row_features_sim = pd.DataFrame([stats_sim_r])[schema["all_features"]]
        contrib_df = render_shap_explanation(
            results[model_choice_r]["pipeline"], model_choice_r, bundle["X_train"], row_features_sim, schema, technical=True
        )

        st.markdown("### 📄 Rapport recruteur")
        sim_identity = {"Joueur": "Profil simule", "Equipe": "—", "Poste": position_r if position_r else "—"}
        render_report_button(
            report_key="simuler_detail",
            generate_fn=lambda: build_report_bytes(
                sim_identity, prediction, commentary, reco,
                interp.model_reliability_note(results, model_choice_r),
                contrib_df,
                key_stats={target_col: f"{prediction:.2f}", "Modele utilise": pl.MODEL_LABELS[model_choice_r]},
            ),
            file_label="rapport_profil_simule_detaille.pdf",
        )
    else:
        st.info("Renseignez le profil ci-dessus puis cliquez sur **Predire**.")
