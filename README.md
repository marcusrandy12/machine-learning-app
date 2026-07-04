# Sport Analytique — Premier League 2023/24

Application Streamlit d'aide à la décision recrutement, construite pour le mini-projet
INSSEDS (Machine Learning & Deep Learning). Elle prédit la **Note d'Efficacité** d'un
joueur à partir de ses statistiques et transforme la prédiction en recommandation
de recrutement.

## Contenu

```
pl_app/
├── app.py              # Application Streamlit (2 modes, 11 pages)
├── pipeline.py          # Pretraitement + entrainement, parametrable par schema
├── interpretation.py    # Commentaires/recommandations (football + generiques)
├── explain.py            # Interpretabilite SHAP des predictions individuelles
├── report.py             # Generation de rapports PDF pour recruteurs
├── schema.py              # Detection automatique du schema d'un CSV sportif importe
├── requirements.txt
├── data/
│   └── Premier_League_fr.csv
└── README.md
```

## Installation

```bash
cd pl_app
python -m venv venv
source venv/bin/activate      # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## Lancement

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur (par défaut sur
`http://localhost:8501`).

## Contenu de l'application

**Mode Recruteur (simple, sans jargon) :**
1. **Accueil** — presentation et guide d'utilisation.
2. **Chercher un joueur** — selection d'un joueur existant, note, verdict, explication de la prediction, rapport PDF.
3. **Comparer 2 joueurs** — tableau comparatif statistique par statistique + synthese.
4. **Top profils** — classement des meilleurs joueurs, filtrable par poste et volume de jeu.
5. **Simuler un profil** — saisie manuelle d'un profil (essai, transfert) → prediction + recommandation + rapport PDF.

**Mode Analyste (technique) :**
6. **Vue d'ensemble technique**, **EDA**, **Pretraitement**, **Modelisation & Comparaison** — chaine complete documentee pour le rapport/la soutenance.
7. **Fiche Joueur / Simulateur (detailles)** — choix du modele, metriques completes, explication SHAP technique, rapport PDF.

**Fonctionnalites transversales :**
- **Interpretabilite (SHAP)** — chaque prediction est decomposee en facteurs qui augmentent/diminuent la note (LinearExplainer pour ElasticNet, TreeExplainer pour GBM, KernelExplainer pour MLP).
- **Rapport PDF automatique** — bouton "Generer le rapport PDF" disponible partout ou une prediction est affichee (fiche joueur, comparaison, simulateur), telechargeable.
- **Nettoyage systematique des donnees** — applique uniformement au jeu de donnees par
  defaut et a tout fichier importe, une fois le schema connu (visible dans la sidebar,
  section "🧹 Qualite des donnees", et en detail dans l'onglet dedie de la page
  Pretraitement) :
  - **Doublons stricts** (toutes colonnes identiques) -> supprimes automatiquement.
  - **Doublons d'identite** (meme nom, statistiques differentes) -> signales mais
    jamais supprimes automatiquement (peut etre un homonyme legitime).
  - **Valeurs manquantes** sur les colonnes reellement utilisees par le modele (cible
    + features) -> lignes supprimees.
  - **Valeurs aberrantes** (methode IQR, facteur 1.5) -> toujours detectees et
    affichees avec leurs bornes, mais **non supprimees par defaut** : dans un contexte
    sportif, une valeur extreme correspond souvent a une performance reelle
    exceptionnelle plutot qu'a une erreur de saisie. Un plafonnement (winsorisation)
    optionnel est disponible via une case a cocher dans la sidebar.

- **Import de donnees** — section en haut de la sidebar permettant d'importer un nouveau CSV.
  Deux cas :
  1. **Le fichier correspond exactement au schema Premier League par defaut** (memes noms de
     colonnes) -> toutes les fonctionnalites specifiques football restent actives (calculs
     par 90 minutes automatiques, logique par poste GAR/DEF/MIL/ATT, avertissements sur le
     biais offensif, etc.).
  2. **Le fichier est un jeu de donnees sportif different** (autres colonnes, autre sport) ->
     l'application detecte automatiquement la variable cible, les variables numeriques/
     categorielles, la colonne d'identite (nom de l'athlete), l'equipe et un eventuel
     regroupement (poste/categorie), via `schema.py`. Ces suggestions sont presentees dans
     un panneau de configuration editable (aucune hypothese n'est appliquee sans confirmation),
     puis les modeles sont entraines sur ce schema. Le simulateur devient alors un formulaire
     dynamique genere a partir des variables detectees, et les commentaires/recommandations
     utilisent des versions generiques (fondees sur la correlation avec la cible plutot que
     sur des regles specifiques au football).
  Dans les deux cas, le changement se propage automatiquement au mode Analyste et au mode
  Recruteur. Sans import (ou apres un clic sur "Revenir au jeu de donnees par defaut"),
  l'application utilise `Premier_League_fr.csv`.

## Notes méthodologiques

- **n = 52** observations seulement → attention portée à la régularisation
  (ElasticNet L1/L2, `subsample`/`max_depth` limités pour le GBM, `early_stopping`
  + `alpha` pour le MLP) et à la validation croisée K-Fold (5 plis) plutôt qu'à un
  simple split train/test isolé.
- Variables **Rang_\*** et **Categorie_Performance** exclues du modèle : elles sont
  dérivées de la cible elle-même (fuite de données).
- Variable **Equipe** exclue des features du modèle (15 modalités pour 52 lignes
  aurait démultiplié le nombre de colonnes par rapport aux observations) — elle
  reste disponible comme filtre dans l'interface.
- Les modèles sont mis en cache (`st.cache_resource`) : l'entraînement ne se relance
  pas à chaque interaction, seulement au premier chargement ou si les données changent.

## Limites à mentionner dans le rapport

- Échantillon réduit → intervalles de confiance larges, généralisation prudente.
- Les recommandations de recrutement sont **statistiques uniquement** : elles ne
  remplacent pas le scouting vidéo/terrain (duels, positionnement, état d'esprit,
  aspects contractuels).
