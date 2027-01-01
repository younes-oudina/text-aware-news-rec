"""Popularité récente des candidats : ce que l'on sait de leurs clics au moment où ils sont affichés.

Pour chaque candidat d'une impression affichée à l'instant t, trois nombres :

    popularity    log(son taux de clic récent / le taux de clic moyen du train) : 0 pour un article
                  moyen, > 0 s'il est plus cliqué que la moyenne en ce moment, < 0 s'il l'est moins
    times_shown   le nombre de fois qu'il a déjà été affiché depuis le début du train : 0 pour un article
                  tout nouveau, dont on ne connaît que le texte
    seen_today    le nombre de fois qu'il a déjà été montré à cet utilisateur, plus tôt le même jour : un article
                  déjà montré est moins cliqué (sur valid : 3,9 % jamais montré, 3,0 % montré 1 fois, 2,5 % 2 fois)

Rien ne vient du futur : au temps t, on ne connaît que les impressions affichées plus de 30 minutes avant
(DELAY_HOURS), le temps qu'un clic arrive. Et le taux récent oublie vite : une impression vieille de
3 heures (MEMORY_HOURS) compte pour exp(-1) = 0,37, une impression vieille de 9 heures pour 0,05.

Pour seen_today, ces 30 minutes évitent aussi une fuite de MIND : un article présent dans deux impressions du même
utilisateur à moins de 30 minutes d'écart n'est presque jamais cliqué (0,4 %), ni dans la 1re ni dans la 2e, puis le
taux remonte d'un coup. Les affichages qui précèdent un clic semblent avoir été retirés des données : « montré il y a
10 minutes » donnerait donc la réponse, ce qu'un vrai site ne peut pas savoir.

    data = load_mind()
    news_index = build_news_index(data.news)
    data = add_popularity(data, news_index)
    data.valid["popularity"][0]    # un nombre par candidat, dans le même ordre que data.valid["candidates"][0]
    data.valid["times_shown"][0]
    data.valid["seen_today"][0]

C'est ce qu'il faut en plus au modèle hybride (models/hybrid.py), et à un modèle de texte entraîné avec la popularité
en renfort (--with-popularity) ; uv run train et uv run test l'ajoutent eux-mêmes.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from newsrec.data.mind import MindData

POPULARITY_COLUMNS = ["popularity", "times_shown", "seen_today"]    # les colonnes ajoutées : un nombre par candidat
SIGNAL_COLUMNS = POPULARITY_COLUMNS + ["similar_readers"]           # et celle de data/similar_readers.py
MEMORY_HOURS = 3.0    # mémoire du taux récent : plus elle est courte, plus vite les vieux clics sont oubliés
DELAY_HOURS = 0.5     # un clic n'est connu que 30 minutes après l'affichage
SMOOTHING = 20        # affichages fictifs au taux moyen : un article peu affiché reste près de la moyenne


def count_seen_today(users: np.ndarray, days: np.ndarray, seconds: np.ndarray, candidates: list[np.ndarray],
                     delay: float) -> list[np.ndarray]:
    """Combien de fois chaque candidat a été montré à cet utilisateur le même jour, plus de delay secondes avant."""
    groups = defaultdict(list)                    # (utilisateur, jour) -> les numéros de ses impressions
    for i, key in enumerate(zip(users, days)):
        groups[key].append(i)

    seen_today = [None] * len(users)
    for rows in groups.values():
        for i in rows:
            count = {}                            # article -> nombre de fois montré avant l'impression i
            for j in rows:
                if seconds[j] < seconds[i] - delay:
                    for n in candidates[j]:
                        count[n] = count.get(n, 0) + 1
            seen_today[i] = np.array([count.get(n, 0) for n in candidates[i]], dtype=np.float32)
    return seen_today


def add_popularity(data: MindData, news_index: dict[str, int], memory_hours: float = MEMORY_HOURS,
                   delay_hours: float = DELAY_HOURS, smoothing: float = SMOOTHING) -> MindData:
    """Les mêmes données, avec les colonnes popularity, times_shown et seen_today dans train, valid et test."""
    memory = memory_hours * 3600    # en secondes, comme les instants
    delay = delay_hours * 3600

    # 1. toutes les impressions à la suite : train, puis valid, puis test
    frames = {name: getattr(data, name) for name in ("train", "valid", "test")
              if getattr(data, name) is not None}
    times = np.concatenate([df["time"].to_numpy() for df in frames.values()])
    seconds = (times - times.min()) / np.timedelta64(1, "s")
    candidates = []
    labels = []
    for df in frames.values():
        candidates += [np.array([news_index[n] for n in ids]) for ids in df["candidates"]]
        labels += [np.array(y) for y in df["labels"]]
    mean_rate = np.concatenate(labels[:len(data.train)]).mean()   # clics / affichages dans le train (4 % dans MIND)

    # 2. on parcourt les impressions dans l'ordre du temps, avec un compteur par article
    n = len(news_index) + 1
    shown = np.zeros(n)      # affichages récents (les vieux comptent de moins en moins)
    clicked = np.zeros(n)    # clics récents, comptés de la même façon
    total = np.zeros(n)      # tous les affichages depuis le début, sans oubli
    last = np.zeros(n)       # instant de la dernière mise à jour de shown et clicked

    order = np.argsort(seconds, kind="stable")
    popularity = [None] * len(order)
    times_shown = [None] * len(order)
    known = 0                # les `known` premières impressions sont déjà dans les compteurs
    for i in order:
        # a. on ajoute aux compteurs les impressions devenues assez vieilles pour que leurs clics soient connus
        while seconds[order[known]] < seconds[i] - delay:
            j = order[known]
            ids = candidates[j]
            decay = np.exp(-(seconds[j] - last[ids]) / memory)
            shown[ids] = shown[ids] * decay + 1
            clicked[ids] = clicked[ids] * decay + labels[j]
            total[ids] += 1
            last[ids] = seconds[j]
            known += 1

        # b. on lit les compteurs des candidats de cette impression, à son instant
        ids = candidates[i]
        decay = np.exp(-(seconds[i] - last[ids]) / memory)
        rate = (clicked[ids] * decay + smoothing * mean_rate) / (shown[ids] * decay + smoothing)
        popularity[i] = np.log(rate / mean_rate).astype(np.float32)
        times_shown[i] = total[ids].astype(np.float32)

    # 3. ce que chaque utilisateur a déjà vu aujourd'hui, avec le même délai
    users = np.concatenate([df["user_id"].to_numpy() for df in frames.values()])
    days = times.astype("datetime64[D]").astype(int)
    seen_today = count_seen_today(users, days, seconds, candidates, delay)

    # 4. les trois colonnes, rangées dans leur ensemble
    start = 0
    for name, df in frames.items():
        end = start + len(df)
        frames[name] = df.assign(popularity=popularity[start:end], times_shown=times_shown[start:end],
                                 seen_today=seen_today[start:end])
        start = end
    return data._replace(**frames)
