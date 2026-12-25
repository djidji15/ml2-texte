"""Fonctions de l'atelier : prétraitement, vectorisation et comparaison de modèles.

Chaque traitement du TP est une petite fonction de ce module, appelée depuis les notebooks.
"""

import re
import string

import pandas as pd

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Ponctuation citée par le sujet, plus le reste de la ponctuation (apostrophe, ?, :, ...).
_PUNCTUATION = set(string.punctuation) | set(".,!$()*%@")
_PUNCT_TO_SPACE = str.maketrans({ch: " " for ch in _PUNCTUATION})
_STOPWORDS = None
_LEMMATIZER = None
_NEGATIONS = {"no", "not", "nor", "never", "none", "nobody", "nothing", "neither", "without"}


def load_reviews(path, sep=";", encoding="latin-1"):
    """Charge un CSV de commentaires.

    Le fichier Yelp est séparé par des points-virgules et n'est pas encodé en UTF-8.
    """
    return pd.read_csv(path, sep=sep, encoding=encoding)


def ensure_nltk_resources():
    """Télécharge les ressources NLTK utilisées par le prétraitement, si elles manquent."""
    import nltk

    resources = {
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
        "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    }
    for name, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def to_lowercase(text):
    """Passe tout le texte en minuscules."""
    return str(text).lower()


def normalize_contractions(text):
    """Écrit les contractions en toutes lettres avant d'enlever la ponctuation.

    Sans ça, « don't » ou « dont » devient « don » et la négation disparaît.
    Les formes avec apostrophe sont traitées d'abord, puis les mêmes mots
    écrits sans apostrophe.
    """
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"'d\b", " would", text)
    text = re.sub(r"\bit's\b", "it is", text)
    text = re.sub(r"'s\b", " ", text)
    sans_apostrophe = {
        "cant": "can not",
        "wont": "will not",
        "dont": "do not",
        "didnt": "did not",
        "doesnt": "does not",
        "isnt": "is not",
        "wasnt": "was not",
        "werent": "were not",
        "havent": "have not",
        "couldnt": "could not",
        "wouldnt": "would not",
        "shouldnt": "should not",
    }
    for mot, expansion in sans_apostrophe.items():
        text = re.sub(rf"\b{mot}\b", expansion, text)
    return text


def remove_punctuation(text):
    """Supprime la ponctuation, dont . , ! $ ( ) * % @.

    Chaque signe est remplacé par un espace pour ne pas coller les mots.
    """
    return text.translate(_PUNCT_TO_SPACE)


def tokenize(text):
    """Découpe le texte en tokens (lettres et chiffres)."""
    return _TOKEN_RE.findall(text)


def _stopwords():
    global _STOPWORDS
    if _STOPWORDS is None:
        from nltk.corpus import stopwords

        _STOPWORDS = set(stopwords.words("english")) - _NEGATIONS
    return _STOPWORDS


def remove_stopwords(tokens):
    """Retire les mots outils anglais, en gardant les négations (not, never, ...)."""
    stops = _stopwords()
    return [token for token in tokens if token not in stops and len(token) > 1]


def _wordnet_pos(tag):
    from nltk.corpus import wordnet

    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def _lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        from nltk.stem import WordNetLemmatizer

        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


def lemmatize_tokens(tokens):
    """Ramène chaque token à son lemme, selon sa classe (nom, verbe, adjectif, adverbe)."""
    if not tokens:
        return []
    from nltk import pos_tag

    tagged = pos_tag(tokens, lang="eng")
    lemmatizer = _lemmatizer()
    return [lemmatizer.lemmatize(word, _wordnet_pos(tag)) for word, tag in tagged]


def preprocess_text(text):
    """Enchaîne le prétraitement d'un commentaire et renvoie la liste de tokens."""
    text = to_lowercase(text)
    text = normalize_contractions(text)
    text = remove_punctuation(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    return lemmatize_tokens(tokens)


def split_train_test(texts, labels, test_size=0.2, random_state=42):
    """Sépare les textes et les notes en gardant la même répartition des classes."""
    from sklearn.model_selection import train_test_split

    return train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )


def vectorize_bow(train_texts, test_texts, max_features=3000, min_df=5):
    """Compte les mots. Le vocabulaire est appris sur l'apprentissage seulement."""
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(max_features=max_features, min_df=min_df)
    return vectorizer.fit_transform(train_texts), vectorizer.transform(test_texts), vectorizer


def vectorize_tfidf(X_train_bow, X_test_bow):
    """Rééquilibre le sac de mots. Le calcul est appris sur l'apprentissage seulement."""
    from sklearn.feature_extraction.text import TfidfTransformer

    transformer = TfidfTransformer()
    return transformer.fit_transform(X_train_bow), transformer.transform(X_test_bow), transformer


def _correlation_with_target(X, y):
    """Corrélation de Pearson entre chaque colonne et la note."""
    import numpy as np

    y = np.asarray(y, dtype=float)
    y_centered = y - y.mean()
    y_norm = np.sqrt((y_centered ** 2).sum())
    means = np.asarray(X.mean(axis=0)).ravel()
    xy = np.asarray(X.T.dot(y_centered)).ravel()
    sum_sq = np.asarray(X.multiply(X).sum(axis=0)).ravel()
    variance = np.clip(sum_sq - X.shape[0] * means ** 2, 0, None)
    denominator = np.sqrt(variance) * y_norm
    return np.divide(xy, denominator, out=np.zeros_like(xy), where=denominator > 0)


def _mlp():
    """Le réseau à deux couches utilisé partout dans l'atelier."""
    from sklearn.neural_network import MLPRegressor

    return MLPRegressor(
        hidden_layer_sizes=(64, 32), max_iter=40, random_state=42, early_stopping=True
    )


def forest_importances(X_train, y_train):
    """Importance de chaque mot dans une forêt aléatoire, apprise sur l'apprentissage.

    max_features="sqrt" limite les mots vus par chaque arbre : la forêt va plus vite.
    """
    from sklearn.ensemble import RandomForestRegressor

    matrix = X_train.toarray() if hasattr(X_train, "toarray") else X_train
    model = RandomForestRegressor(
        n_estimators=100, max_features="sqrt", random_state=42, n_jobs=-1
    )
    model.fit(matrix, y_train)
    return model.feature_importances_


def select_keywords(X_train, X_test, y_train, feature_names, k=1000, importances=None):
    """Garde les k mots les plus importants pour la forêt. Le choix est appris sur l'apprentissage."""
    import numpy as np

    if importances is None:
        importances = forest_importances(X_train, y_train)
    importances = np.asarray(importances)
    k = min(int(k), X_train.shape[1])
    chosen = np.sort(np.argsort(importances)[::-1][:k])
    X_train_selected = X_train[:, chosen]
    X_test_selected = X_test[:, chosen]
    table = pd.DataFrame(
        {
            "mot": np.asarray(feature_names)[chosen],
            "lien": importances[chosen],
            "correlation": _correlation_with_target(X_train_selected, y_train),
            "colonne": np.arange(k),
        }
    )
    table = table.sort_values("lien", ascending=False).reset_index(drop=True)
    return X_train_selected, X_test_selected, table


def compare_keyword_counts(
    X_train,
    y_train,
    feature_names,
    ks=(200, 500, 1000, 2000, 3000),
):
    """Choisit le nombre de mots sur une validation tirée de l'apprentissage.

    Le jeu de test n'est pas utilisé. L'apprentissage est coupé en fit (80 %)
    et validation (20 %), de façon stratifiée. La forêt et le réseau ne voient
    que le fit. La MAE, après arrondi de la note, est mesurée sur la validation.
    """
    from time import perf_counter

    from sklearn.metrics import mean_absolute_error

    X_fit, X_val, y_fit, y_val = split_train_test(X_train, y_train)
    importances = forest_importances(X_fit, y_fit)
    rows = []
    for k in ks:
        k = min(int(k), X_fit.shape[1])
        X_fit_selected, X_val_selected, _table = select_keywords(
            X_fit, X_val, y_fit, feature_names, k=k, importances=importances
        )
        model = _mlp()
        start = perf_counter()
        model.fit(X_fit_selected, y_fit)
        mae = mean_absolute_error(y_val, round_stars(model.predict(X_val_selected)))
        rows.append({"k": k, "mae": mae, "secondes": round(perf_counter() - start, 1)})
    result = pd.DataFrame(rows).sort_values(["mae", "k"]).reset_index(drop=True)
    best_k = int(result.loc[0, "k"])
    return result, best_k


def plot_keyword_choice(result):
    """MAE du réseau selon le nombre de mots gardés."""
    import matplotlib.pyplot as plt

    ordered = result.sort_values("k")
    best = result.loc[result["mae"].idxmin()]
    plt.figure(figsize=(8, 4))
    plt.plot(ordered["k"], ordered["mae"], marker="o", color="steelblue")
    plt.scatter([best["k"]], [best["mae"]], color="#c44e52", zorder=3)
    plt.xlabel("Nombre de mots gardés")
    plt.ylabel("MAE")
    plt.title("Choix du nombre de mots")
    plt.tight_layout()
    plt.show()


def keyword_directions(table, top_n=10):
    """Compte les mots qui montent la note et ceux qui la baissent."""
    positive = table[table["correlation"] > 0].nlargest(top_n, "correlation")[
        ["mot", "correlation"]
    ]
    negative = table[table["correlation"] < 0].nsmallest(top_n, "correlation")[
        ["mot", "correlation"]
    ]
    counts = {
        "gardes": int(len(table)),
        "positifs": int((table["correlation"] > 0).sum()),
        "negatifs": int((table["correlation"] < 0).sum()),
    }
    return positive.reset_index(drop=True), negative.reset_index(drop=True), counts


def plot_keyword_links(table, top_n=20):
    """Barres des mots dont le lien avec la note est le plus fort."""
    import matplotlib.pyplot as plt

    top = table.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["mot"], top["lien"], color="steelblue")
    plt.xlabel("Importance dans la forêt")
    plt.title(f"{top_n} mots les plus importants pour la forêt")
    plt.tight_layout()
    plt.show()


def plot_keyword_correlations(table, top_n=20):
    """Corrélation signée : positif va avec une note haute, négatif avec une note basse."""
    import matplotlib.pyplot as plt

    top = table.reindex(table["correlation"].abs().sort_values(ascending=False).index).head(top_n)
    top = top.sort_values("correlation")
    colors = ["#c44e52" if value < 0 else "#4c72b0" for value in top["correlation"]]
    plt.figure(figsize=(8, 6))
    plt.barh(top["mot"], top["correlation"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Corrélation avec la note")
    plt.title(f"{top_n} mots les plus corrélés à Stars")
    plt.tight_layout()
    plt.show()


def print_top_words(model, feature_names, n_top_words):
    """Affiche les mots les plus importants de chaque concept."""
    for topic_idx, topic in enumerate(model.components_):
        message = "Concept #%d: " % topic_idx
        message += " ".join([feature_names[i] for i in topic.argsort()[:-n_top_words - 1:-1]])
        print(message)
    print()


def vectorize_svd(X_train, X_test, n_components=100, random_state=42):
    """Remplace les colonnes de mots par des concepts. Le calcul est appris sur l'apprentissage."""
    from sklearn.decomposition import TruncatedSVD

    n_components = min(n_components, X_train.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    return svd.fit_transform(X_train), svd.transform(X_test), svd


def compare_svd_components(X_train, y_train, n_components=(50, 100, 200, 300)):
    """Choisit le nombre de concepts sur une validation tirée de l'apprentissage.

    Même principe que compare_keyword_counts : fit 80 %, validation 20 %,
    stratifié, graine 42. Le test n'est pas utilisé. Pour chaque taille, la SVD
    est apprise sur le fit et la MAE du réseau est mesurée sur la validation.
    """
    from time import perf_counter

    from sklearn.metrics import mean_absolute_error

    X_fit, X_val, y_fit, y_val = split_train_test(X_train, y_train)
    rows = []
    for n in n_components:
        n = min(int(n), X_fit.shape[1] - 1)
        start = perf_counter()
        X_fit_svd, X_val_svd, _svd = vectorize_svd(X_fit, X_val, n_components=n)
        model = _mlp()
        model.fit(X_fit_svd, y_fit)
        mae = mean_absolute_error(y_val, round_stars(model.predict(X_val_svd)))
        rows.append({"n_components": n, "mae": mae, "secondes": round(perf_counter() - start, 1)})
    result = pd.DataFrame(rows).sort_values(["mae", "n_components"]).reset_index(drop=True)
    best_n = int(result.loc[0, "n_components"])
    return result, best_n


def plot_svd_choice(result):
    """MAE du réseau selon le nombre de concepts."""
    import matplotlib.pyplot as plt

    ordered = result.sort_values("n_components")
    best = result.loc[result["mae"].idxmin()]
    plt.figure(figsize=(8, 4))
    plt.plot(ordered["n_components"], ordered["mae"], marker="o", color="steelblue")
    plt.scatter([best["n_components"]], [best["mae"]], color="#c44e52", zorder=3)
    plt.xlabel("Nombre de concepts")
    plt.ylabel("MAE")
    plt.title("Choix du nombre de concepts")
    plt.tight_layout()
    plt.show()


def plot_svd_variance(svd):
    """Part d'information conservée quand on ajoute des concepts."""
    import matplotlib.pyplot as plt
    import numpy as np

    cumulative = np.cumsum(svd.explained_variance_ratio_)
    plt.figure(figsize=(8, 4))
    plt.plot(np.arange(1, len(cumulative) + 1), cumulative, color="steelblue")
    plt.xlabel("Nombre de concepts")
    plt.ylabel("Part d'information conservée")
    plt.title("Information gardée par la SVD")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
    return cumulative[-1]


def plot_keyword_distribution(table):
    """Répartition de la force du lien sur tous les mots gardés."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    plt.hist(table["lien"], bins=40, color="steelblue")
    plt.xlabel("Importance dans la forêt")
    plt.ylabel("Nombre de mots")
    plt.title("Répartition de l'importance des mots")
    plt.tight_layout()
    plt.show()


def round_stars(predictions):
    """Arrondit une prédiction réelle à une note entière entre 1 et 5."""
    import numpy as np

    return np.clip(np.rint(predictions), 1, 5)


def run_models(X_train, X_test, y_train, y_test):
    """Compare trois régresseurs. Le score est la MAE sur le jeu de test.

    Chaque modèle prédit un nombre réel. La note affichée s'obtient avec
    round_stars. Le k-NN est un régresseur et utilise la distance cosinus.
    """
    from time import perf_counter

    from scipy.sparse import issparse
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error
    from sklearn.neighbors import KNeighborsRegressor

    models = {
        "Forêt aléatoire": (
            RandomForestRegressor(
                n_estimators=100, max_features="sqrt", random_state=42, n_jobs=-1
            ),
            True,
        ),
        "Réseau de neurones": (
            _mlp(),
            False,
        ),
        "k plus proches voisins": (
            KNeighborsRegressor(n_neighbors=5, metric="cosine", algorithm="brute", n_jobs=-1),
            False,
        ),
    }
    rows = []
    for name, (model, needs_dense) in models.items():
        train_x, test_x = X_train, X_test
        if needs_dense and issparse(X_train):
            train_x = X_train.toarray()
            test_x = X_test.toarray()
        start = perf_counter()
        model.fit(train_x, y_train)
        predictions = model.predict(test_x)
        notes = round_stars(predictions)
        rows.append(
            {
                "modèle": name,
                "mae": mean_absolute_error(y_test, notes),
                "secondes": round(perf_counter() - start, 1),
            }
        )
    return pd.DataFrame(rows).set_index("modèle")


def tokens_minimum(text):
    """Prétraitement minimal : minuscules, ponctuation, tokens.

    Les mots outils restent. Le modèle apprend un mot grâce à ses voisins.
    """
    text = to_lowercase(text)
    text = normalize_contractions(text)
    text = remove_punctuation(text)
    return [token for token in tokenize(text) if len(token) > 1]


def load_google_word2vec():
    """Charge le Word2Vec pré-entraîné de Google News.

    Le fichier fait environ 1,6 Go au premier appel. L'objet renvoyé a le même
    attribut .wv que le modèle appris sur Yelp, pour réutiliser les fonctions.
    """
    import gensim.downloader as api

    class _Modele:
        def __init__(self, vecteurs):
            self.wv = vecteurs

    return _Modele(api.load("word2vec-google-news-300"))


def train_word2vec(sentences, vector_size=100, window=5, min_count=5, epochs=10, seed=42):
    """Apprend un Word2Vec skip-gram sur les avis d'apprentissage."""
    from gensim.models import Word2Vec

    return Word2Vec(
        sentences=list(sentences),
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        workers=1,
        epochs=epochs,
        seed=seed,
    )


def similar_words(model, words, topn=5):
    """Pour chaque mot, les voisins les plus proches et leur similarité."""
    rows = []
    vectors = model.wv
    for word in words:
        if word not in vectors:
            rows.append({"mot": word, "voisin": "(absent)", "similarite": None})
            continue
        for neighbor, score in vectors.most_similar(word, topn=topn):
            rows.append({"mot": word, "voisin": neighbor, "similarite": round(float(score), 3)})
    return pd.DataFrame(rows)


def w2v_vectorize_mean(texts, model):
    """Un avis devient la moyenne des vecteurs de ses mots connus."""
    import numpy as np

    vectors = model.wv
    dim = vectors.vector_size
    matrix = np.zeros((len(texts), dim), dtype=float)
    for row, tokens in enumerate(texts):
        found = [vectors[word] for word in tokens if word in vectors]
        if found:
            matrix[row] = np.mean(found, axis=0)
    return matrix


def w2v_vectorize_tfidf(train_texts, test_texts, model):
    """Moyenne des vecteurs, pondérée par le TF-IDF appris sur l'apprentissage."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens, token_pattern=None)
    train_weights = vectorizer.fit_transform(list(train_texts))
    test_weights = vectorizer.transform(list(test_texts))
    names = vectorizer.get_feature_names_out()
    dim = model.wv.vector_size
    embeddings = np.zeros((len(names), dim), dtype=float)
    known = np.zeros(len(names), dtype=float)
    for index, word in enumerate(names):
        if word in model.wv:
            embeddings[index] = model.wv[word]
            known[index] = 1.0
    train_weights = train_weights.multiply(known)
    test_weights = test_weights.multiply(known)

    def combine(weights):
        totals = np.asarray(weights.sum(axis=1)).ravel()
        totals[totals == 0] = 1.0
        return weights @ embeddings / totals[:, None]

    return combine(train_weights), combine(test_weights)


def plot_word2vec_scores(scores_mean, scores_weighted):
    """Compare la MAE des trois modèles pour les deux moyennes."""
    import matplotlib.pyplot as plt
    import numpy as np

    labels = list(scores_mean.index)
    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, scores_mean["mae"], width, label="Moyenne", color="steelblue")
    plt.bar(x + width / 2, scores_weighted["mae"], width, label="Moyenne TF-IDF", color="#4c72b0")
    plt.xticks(x, labels, rotation=15)
    plt.ylabel("MAE")
    plt.title("Word2Vec : les deux façons de résumer un avis")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_best_mae(steps, scores):
    """MAE du meilleur modèle à chaque étape. La plus basse est en rouge."""
    import matplotlib.pyplot as plt
    import numpy as np

    steps = list(steps)
    scores = np.asarray(scores, dtype=float)
    order = np.arange(len(steps))[::-1]
    colors = ["steelblue"] * len(steps)
    colors[int(np.argmin(scores))] = "#c44e52"
    plt.figure(figsize=(8, 4))
    plt.barh([steps[i] for i in order], scores[order], color=[colors[i] for i in order])
    plt.xlabel("Meilleure MAE")
    plt.title("Meilleur score à chaque étape")
    plt.tight_layout()
    plt.show()


def plot_word_neighbors(model, words, topn=4):
    """Place quelques mots et leurs voisins sur un plan."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    vectors = model.wv
    chosen = []
    for word in words:
        if word not in vectors:
            continue
        if word not in chosen:
            chosen.append(word)
        for neighbor, _score in vectors.most_similar(word, topn=topn):
            if neighbor not in chosen:
                chosen.append(neighbor)
    coords = PCA(n_components=2, random_state=42).fit_transform(vectors[chosen])
    plt.figure(figsize=(10, 7))
    plt.scatter(coords[:, 0], coords[:, 1], color="steelblue")
    for word, x, y in zip(chosen, coords[:, 0], coords[:, 1]):
        plt.annotate(word, (x, y), fontsize=9)
    plt.title("Mots clés et leurs voisins")
    plt.tight_layout()
    plt.show()


from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone


class TokenizerMinimum(BaseEstimator, TransformerMixin):
    """Découpe chaque texte avec le prétraitement minimal.

    fit ne retient rien : le découpage ne s'apprend pas.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Renvoie une liste de listes de tokens."""
        return [tokens_minimum(text) for text in X]


class Word2VecMoyenne(BaseEstimator, TransformerMixin):
    """Apprend un Word2Vec, puis résume chaque avis par la moyenne de ses mots."""

    def __init__(self, vector_size=100, window=5, min_count=5, epochs=10, seed=42):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y=None):
        """Apprend le Word2Vec sur les tokens reçus."""
        self.model_ = train_word2vec(
            X,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            epochs=self.epochs,
            seed=self.seed,
        )
        return self

    def transform(self, X):
        """Chaque liste de tokens devient la moyenne de ses vecteurs."""
        return w2v_vectorize_mean(X, self.model_)


class RegresseurArrondi(BaseEstimator, RegressorMixin):
    """Entraîne un régresseur et arrondit sa prédiction à une note entre 1 et 5."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        """Entraîne une copie du régresseur, pour ne pas modifier l'original."""
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict(self, X):
        """Renvoie des notes entières entre 1 et 5."""
        return round_stars(self.estimator_.predict(X))


def build_pipeline():
    """Enchaîne le meilleur traitement : tokens, moyenne Word2Vec, réseau arrondi."""
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("tokens", TokenizerMinimum()),
            ("word2vec", Word2VecMoyenne()),
            ("modele", RegresseurArrondi(_mlp())),
        ]
    )


def evaluate_pipeline(pipeline, X_test, y_test):
    """MAE du pipeline sur le test. Les notes prédites sont déjà arrondies."""
    from sklearn.metrics import mean_absolute_error

    return mean_absolute_error(y_test, pipeline.predict(X_test))


# Partie 2 — PubMed

PUBMED_LABELS = list("ABCDEFGHIJLMNZ")


def load_pubmed(path):
    """Charge les résumés PubMed et les 14 labels.

    Renvoie les textes de la colonne abstractText et la matrice y.
    """
    data = pd.read_csv(path)
    textes = data["abstractText"].astype(str).values
    y = data[PUBMED_LABELS].values
    return textes, y


def tokenize_abstracts(textes):
    """Découpe chaque résumé avec simple_preprocess."""
    from gensim.utils import simple_preprocess

    return [simple_preprocess(texte) for texte in textes]


def train_word2vec_pubmed(
    tokens,
    vector_size=100,
    window=5,
    min_count=2,
    epochs=10,
    seed=42,
):
    """Apprend un Word2Vec CBOW sur les résumés tokenisés."""
    import gensim

    return gensim.models.Word2Vec(
        tokens,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=0,
        epochs=epochs,
        workers=4,
        seed=seed,
    )


def build_sequences(tokens, word2idx, max_len, pad_value):
    """Transforme les tokens en séquences d'indices, puis les ramène à max_len."""
    from keras.preprocessing.sequence import pad_sequences

    sequences = [
        [word2idx[word] for word in liste if word in word2idx]
        for liste in tokens
    ]
    return pad_sequences(sequences, maxlen=max_len, value=pad_value)


def build_embedding_matrix(w2v):
    """Construit la matrice d'embedding. La dernière ligne, celle du padding, reste à zéro."""
    import numpy as np

    vectors = w2v.wv.vectors
    matrix = np.zeros((len(vectors) + 1, vectors.shape[1]))
    matrix[:-1, :] = vectors
    return matrix


def build_lstm_multilabel(embedding_matrix, n_labels):
    """LSTM multi-label : embedding figé, LSTM 100, une sigmoïde par label."""
    from keras.layers import LSTM, Dense, Embedding
    from keras.models import Sequential

    model = Sequential()
    model.add(
        Embedding(
            embedding_matrix.shape[0],
            embedding_matrix.shape[1],
            weights=[embedding_matrix],
            trainable=False,
        )
    )
    model.add(LSTM(100, dropout=0.2))
    model.add(Dense(n_labels, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="adam")
    return model


def f1_par_label(y_true, y_pred, labels, noms):
    """F1 de chaque label. Renvoie un tableau label / nom / F1."""
    from sklearn.metrics import f1_score

    scores = f1_score(y_true, y_pred, average=None)
    return pd.DataFrame(
        {
            "label": list(labels),
            "nom": [noms[label] for label in labels],
            "F1": scores,
        }
    )


def choose_thresholds(y_val, probas_val, grid=None):
    """Choisit, pour chaque label, le seuil qui maximise son F1 sur la validation."""
    import numpy as np
    from sklearn.metrics import f1_score

    if grid is None:
        grid = np.arange(0.05, 0.95, 0.05)

    seuils = []
    for j in range(y_val.shape[1]):
        meilleur_seuil = grid[0]
        meilleur_f1 = -1.0
        for seuil in grid:
            pred = (probas_val[:, j] >= seuil).astype(int)
            score = f1_score(y_val[:, j], pred, zero_division=0)
            if score > meilleur_f1:
                meilleur_f1 = score
                meilleur_seuil = seuil
        seuils.append(meilleur_seuil)
    return np.array(seuils)
