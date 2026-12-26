# Atelier 1 — Traitement de données textuelles (Machine Learning 2)

## Organisation

- `data/` : jeux de données et fichiers de résultats intermédiaires
  - `yelp-text-by-stars.csv` : avis Yelp et note (1 à 5)
  - `PubMed-multi-label-dataset.csv` : résumés médicaux et 14 labels (non versionné : 114 Mo, à remettre dans ce dossier)
  - `partie1_meilleures_mae.csv` : meilleure MAE de chaque étape de la partie 1, créé par `partie1_yelp.ipynb`
- `models/` : modèles sauvegardés par les notebooks
  - `Word2vec_entraine.h5` : Word2Vec Yelp utilisé par le LSTM
  - `model_lstm_features.h5` : sortie de la couche LSTM (bonus)
  - `pipeline_word2vec_mlp.joblib` : pipeline du meilleur traitement de la partie 1
- `src/` : code
  - `utils.py` : toutes les fonctions de prétraitement, vectorisation, modèles et évaluation

## Notebooks, dans l'ordre d'exécution

| # | Notebook | Contenu |
|---|---|---|
| 1 | `partie1_yelp.ipynb` | Prétraitement, sac de mots, TF-IDF, sélection de mots, SVD |
| 2 | `partie1_word2vec.ipynb` | Word2Vec appris sur Yelp, Word2Vec pré-entraîné de Google |
| 3 | `partie1_pipeline.ipynb` | Pipeline du meilleur traitement |
| 4 | `Word2Vec_creation.ipynb` | Création du Word2Vec utilisé par le LSTM (notebook fourni) |
| 5 | `LSTM_w2v_Entraine.ipynb` | LSTM sur Yelp : analyses et comparaison des notes |
| 6 | `LSTM_pubmed_multilabel.ipynb` | LSTM multi-label sur PubMed |

## Principaux résultats

| Tâche | Meilleure méthode | Score |
|---|---|---|
| Yelp (régression, MAE, plus bas = mieux) | Word2Vec Yelp (moyenne) + réseau de neurones | MAE = 0,511 |
| Yelp avec LSTM | LSTM + Word2Vec | MAE = 0,538 (après arrondi) |
| PubMed (multi-label, plus haut = mieux) | LSTM + Word2Vec PubMed + un seuil par label | F1 macro = 0,733 |