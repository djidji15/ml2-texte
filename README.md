# Atelier 1 — Traitement de données textuelles (Machine Learning 2)

Le projet est dans `Code/`.

## Organisation

- `Code/data/` : jeux de données. Le dossier est vide au rendu ; seul `data/.gitkeep` est conservé.
- `Code/models/` : modèles sauvegardés par les notebooks.
- `Code/notebooks/` : les trois notebooks du rendu.
- `Code/src/` : `utils.py`, fonctions de prétraitement, vectorisation, modèles et évaluation.

## Notebooks

| Notebook | Contenu |
|---|---|
| `notebooks/NLP.ipynb` | Partie 1 sur les avis Yelp : prétraitement, sac de mots, TF-IDF, sélection de mots, SVD, Word2Vec appris sur Yelp, Word2Vec de Google, puis pipeline du meilleur traitement. |
| `notebooks/LSTM_yelp_regression.ipynb` | Création du Word2Vec sur Yelp, puis LSTM pour prédire la note d'un avis. |
| `notebooks/LSTM_pub_med_MLL.ipynb` | LSTM multi-label sur les résumés PubMed. |

## Ordre d'exécution

1. `notebooks/NLP.ipynb`
2. `notebooks/LSTM_yelp_regression.ipynb`
3. `notebooks/LSTM_pub_med_MLL.ipynb`

Avant d'exécuter les notebooks, placer yelp-text-by-stars.csv et PubMed-multi-label-dataset.csv dans data/.
