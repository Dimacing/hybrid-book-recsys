import os
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.neighbors import NearestNeighbors


def load_data(base_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(
        os.path.join(base_path, "ratings.csv"),
        dtype={"user_id": np.int32, "book_id": np.int32, "rating": np.float32},
    )
    books = pd.read_csv(
        os.path.join(base_path, "books.csv"),
        dtype={
            "id": np.int32,
            "book_id": np.int32,
            "best_book_id": np.int32,
            "work_id": np.int32,
            "books_count": np.int32,
            "original_publication_year": "float32",
            "average_rating": "float32",
            "ratings_count": np.int32,
            "work_ratings_count": np.int32,
            "work_text_reviews_count": np.int32,
        },
    )
    tags = pd.read_csv(
        os.path.join(base_path, "tags.csv"),
        dtype={"tag_id": np.int32, "tag_name": "string"},
    )
    book_tags = pd.read_csv(
        os.path.join(base_path, "book_tags.csv"),
        dtype={"goodreads_book_id": np.int32, "tag_id": np.int32, "count": np.int32},
    )
    return ratings, books, tags, book_tags


def build_book_profiles(
    books: pd.DataFrame,
    tags: pd.DataFrame,
    book_tags: pd.DataFrame,
    top_n_tags: int = 10,
) -> pd.DataFrame:
    merged = (
        book_tags.merge(tags, on="tag_id", how="left")
        .merge(books[["id", "book_id"]], left_on="goodreads_book_id", right_on="book_id", how="inner")
        .sort_values(["id", "count"], ascending=[True, False])
    )
    top_tags = merged.groupby("id", group_keys=False).head(top_n_tags)
    tags_per_book = top_tags.groupby("id")["tag_name"].apply(lambda x: " ".join(x.dropna()))

    profiles = books[["id", "original_title", "title"]].copy()
    profiles["tag_text"] = profiles["id"].map(tags_per_book).fillna("")
    profiles["profile"] = (
        profiles["original_title"].fillna("") + " " + profiles["tag_text"]
    ).str.strip()
    return profiles


def build_tfidf_matrix(
    profiles: pd.DataFrame,
    max_features: int = 5000,
    min_df: int = 2,
) -> Tuple[TfidfVectorizer, csr_matrix]:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features,
        min_df=min_df,
    )
    tfidf = vectorizer.fit_transform(profiles["profile"].fillna(""))
    return vectorizer, tfidf


def build_id_mappings(ids: Iterable[int]) -> Tuple[Dict[int, int], Dict[int, int]]:
    ids = np.array(list(ids))
    id_to_idx = {int(i): idx for idx, i in enumerate(ids)}
    idx_to_id = {idx: int(i) for idx, i in enumerate(ids)}
    return id_to_idx, idx_to_id


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or scores.size == 0:
        return np.array([], dtype=np.int32)
    k = min(k, scores.size)
    top_idx = np.argpartition(scores, -k)[-k:]
    return top_idx[np.argsort(scores[top_idx])[::-1]]


def _topk_from_sparse_row(
    row: csr_matrix,
    k: int,
    exclude_idx: Optional[Iterable[int]] = None,
) -> np.ndarray:
    if k <= 0 or row.nnz == 0:
        return np.array([], dtype=np.int32)
    coo = row.tocoo()
    idxs = coo.col
    scores = coo.data
    if exclude_idx:
        exclude_arr = np.array(list(exclude_idx), dtype=np.int32)
        if exclude_arr.size > 0:
            mask = ~np.isin(idxs, exclude_arr)
            idxs = idxs[mask]
            scores = scores[mask]
            if scores.size == 0:
                return np.array([], dtype=np.int32)
    top_local = _topk_indices(scores, k)
    return idxs[top_local]


def build_ann_index(
    item_factors: np.ndarray,
    n_trees: int = 50,
    metric: str = "angular",
    normalize: bool = True,
):
    try:
        from annoy import AnnoyIndex  # type: ignore
    except Exception:
        return None
    vectors = _l2_normalize(item_factors) if normalize else item_factors
    index = AnnoyIndex(vectors.shape[1], metric)
    for i, vec in enumerate(vectors):
        index.add_item(i, vec.tolist())
    index.build(n_trees)
    return (index, normalize)


def query_ann_index(ann_index, vector: np.ndarray, n: int) -> Optional[List[int]]:
    if ann_index is None or n <= 0:
        return None
    index, normalize = ann_index
    if normalize:
        vector = _l2_normalize(vector.reshape(1, -1))[0]
    if hasattr(index, "get_nns_by_vector"):
        return index.get_nns_by_vector(vector.tolist(), n)
    if hasattr(index, "kneighbors"):
        _, idxs = index.kneighbors([vector], n_neighbors=n, return_distance=True)
        return idxs[0].tolist()
    return None


def get_similar_books(
    book_id: int,
    profiles: pd.DataFrame,
    tfidf_matrix: csr_matrix,
    id_to_idx: Dict[int, int],
    top_n: int = 5,
) -> pd.DataFrame:
    idx = id_to_idx.get(int(book_id))
    if idx is None:
        return pd.DataFrame(columns=["id", "title", "original_title", "score"])
    sim = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    top_idx = np.argpartition(sim, -(top_n + 1))[-(top_n + 1) :]
    top_idx = top_idx[np.argsort(sim[top_idx])[::-1]]
    top_idx = [i for i in top_idx if i != idx][:top_n]
    result = profiles.loc[top_idx, ["id", "title", "original_title"]].copy()
    result["score"] = sim[top_idx]
    return result


def train_test_split_per_user(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    min_ratings: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    test_indices: List[int] = []
    for _, group in ratings.groupby("user_id"):
        if len(group) < min_ratings:
            continue
        n_test = max(1, int(len(group) * test_size))
        test_indices.extend(rng.choice(group.index.values, size=n_test, replace=False))
    test = ratings.loc[test_indices]
    train = ratings.drop(test_indices)
    return train, test


def precision_recall_ndcg_at_k(
    recommended: List[int],
    relevant: Iterable[int],
    k: int,
) -> Tuple[float, float, float]:
    if k == 0:
        return 0.0, 0.0, 0.0
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0, 0.0, 0.0
    recs = recommended[:k]
    hits = [1 if r in relevant_set else 0 for r in recs]
    precision = float(np.sum(hits)) / k
    recall = float(np.sum(hits)) / len(relevant_set)
    dcg = np.sum([hit / np.log2(idx + 2) for idx, hit in enumerate(hits)])
    idcg = np.sum([1 / np.log2(idx + 2) for idx in range(min(len(relevant_set), k))])
    ndcg = float(dcg / idcg) if idcg > 0 else 0.0
    return precision, recall, ndcg


def evaluate_topk(
    model,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    threshold: float = 4.0,
    sample_users: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    relevant = (
        test_df[test_df["rating"] >= threshold]
        .groupby("user_id")["book_id"]
        .apply(set)
    )
    train_seen = train_df.groupby("user_id")["book_id"].apply(set)
    users = relevant.index.to_numpy()
    if sample_users is not None and sample_users < len(users):
        rng = np.random.default_rng(seed)
        users = rng.choice(users, size=sample_users, replace=False)

    rows = []
    for user_id in users:
        seen = train_seen.get(user_id, set())
        recs = model.recommend(user_id=user_id, n=k, seen=seen)
        p, r, nd = precision_recall_ndcg_at_k(recs, relevant.get(user_id, set()), k)
        rows.append({"user_id": user_id, "precision": p, "recall": r, "ndcg": nd})
    return pd.DataFrame(rows)


class PopularityRecommender:
    def __init__(self, pop_df: pd.DataFrame):
        self.pop_df = pop_df

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        min_ratings: int = 50,
        use_weighted: bool = True,
    ) -> "PopularityRecommender":
        stats = train_df.groupby("book_id")["rating"].agg(["mean", "count"])
        stats = stats[stats["count"] >= min_ratings].copy()
        if use_weighted:
            c = train_df["rating"].mean()
            m = float(min_ratings)
            stats["score"] = (stats["count"] / (stats["count"] + m)) * stats["mean"] + (
                m / (stats["count"] + m)
            ) * c
        else:
            stats["score"] = stats["mean"]
        pop_df = stats.sort_values("score", ascending=False)
        return cls(pop_df)

    def recommend(self, user_id: Optional[int] = None, n: int = 10, seen: Optional[set] = None) -> List[int]:
        seen = seen or set()
        recs = [int(bid) for bid in self.pop_df.index if bid not in seen]
        return recs[:n]


class ItemKNNRecommender:
    def __init__(
        self,
        item_sim: csr_matrix,
        book_to_idx: Dict[int, int],
        idx_to_book: Dict[int, int],
        user_items: Dict[int, List[int]],
        user_ratings: Dict[int, Dict[int, float]],
        implicit_threshold: float,
    ):
        self.item_sim = item_sim
        self.book_to_idx = book_to_idx
        self.idx_to_book = idx_to_book
        self.user_items = user_items
        self.user_ratings = user_ratings
        self.implicit_threshold = implicit_threshold

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        n_neighbors: int = 50,
        implicit_threshold: float = 4.0,
        all_book_ids: Optional[Iterable[int]] = None,
    ) -> "ItemKNNRecommender":
        book_ids = np.array(sorted(all_book_ids)) if all_book_ids is not None else np.array(sorted(train_df["book_id"].unique()))
        user_ids = np.array(sorted(train_df["user_id"].unique()))
        book_to_idx, idx_to_book = build_id_mappings(book_ids)
        user_to_idx, _ = build_id_mappings(user_ids)

        pos = train_df[train_df["rating"] >= implicit_threshold]
        rows = pos["user_id"].map(user_to_idx).to_numpy()
        cols = pos["book_id"].map(book_to_idx).to_numpy()
        data = np.ones(len(pos), dtype=np.float32)
        ui = coo_matrix((data, (rows, cols)), shape=(len(user_ids), len(book_ids))).tocsr()

        item_vectors = ui.T
        k = min(n_neighbors + 1, item_vectors.shape[0])
        nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1)
        nn.fit(item_vectors)
        distances, indices = nn.kneighbors(item_vectors, return_distance=True)
        sims = 1 - distances

        rows = np.repeat(np.arange(item_vectors.shape[0]), k - 1)
        cols = indices[:, 1:].reshape(-1)
        data = sims[:, 1:].reshape(-1)
        item_sim = coo_matrix((data, (rows, cols)), shape=(len(book_ids), len(book_ids))).tocsr()

        user_items = train_df.groupby("user_id")["book_id"].apply(list).to_dict()
        user_ratings = (
            train_df.groupby("user_id")
            .apply(
                lambda x: dict(zip(x["book_id"].astype(int), x["rating"].astype(float))),
                include_groups=False,
            )
            .to_dict()
        )
        return cls(item_sim, book_to_idx, idx_to_book, user_items, user_ratings, implicit_threshold)

    def predict_rating(self, user_id: int, book_id: int, k: int = 20) -> float:
        if user_id not in self.user_ratings or book_id not in self.book_to_idx:
            return float("nan")
        user_ratings = self.user_ratings[user_id]
        target_idx = self.book_to_idx[book_id]
        sim_row = self.item_sim.getrow(target_idx)
        if sim_row.nnz == 0:
            return float("nan")
        rated_items = [self.book_to_idx[b] for b in user_ratings.keys() if b in self.book_to_idx]
        if not rated_items:
            return float("nan")
        sim_indices = sim_row.indices
        sim_scores = sim_row.data
        if sim_indices.size == 0:
            return float("nan")
        mask = np.isin(sim_indices, rated_items)
        if not np.any(mask):
            return float("nan")
        rated_sims = sim_scores[mask]
        rated_items_filtered = sim_indices[mask]
        top_local = _topk_indices(rated_sims, min(k, rated_sims.size))
        top_items = rated_items_filtered[top_local]
        weights = rated_sims[top_local]
        if np.sum(np.abs(weights)) == 0:
            return float("nan")
        ratings = np.array([user_ratings[self.idx_to_book[i]] for i in top_items], dtype=np.float32)
        return float(np.dot(weights, ratings) / np.sum(np.abs(weights)))

    def score_candidates(self, user_id: int, candidates: Iterable[int]) -> Dict[int, float]:
        liked = [b for b, r in self.user_ratings.get(user_id, {}).items() if r >= self.implicit_threshold]
        if not liked:
            return {}
        idxs = [self.book_to_idx[b] for b in liked if b in self.book_to_idx]
        if not idxs:
            return {}
        user_vec = csr_matrix((np.ones(len(idxs)), ([0] * len(idxs), idxs)), shape=(1, self.item_sim.shape[0]))
        scores_row = user_vec.dot(self.item_sim).tocsr()
        candidate_idx = [self.book_to_idx[b] for b in candidates if b in self.book_to_idx]
        if not candidate_idx:
            return {}
        scores = scores_row[:, candidate_idx].toarray().ravel()
        return {
            self.idx_to_book[idx]: float(score)
            for idx, score in zip(candidate_idx, scores)
        }

    def recommend(self, user_id: int, n: int = 10, seen: Optional[set] = None) -> List[int]:
        seen = seen or set(self.user_items.get(user_id, []))
        liked = [b for b, r in self.user_ratings.get(user_id, {}).items() if r >= self.implicit_threshold]
        if not liked:
            return []
        idxs = [self.book_to_idx[b] for b in liked if b in self.book_to_idx]
        if not idxs:
            return []
        user_vec = csr_matrix((np.ones(len(idxs)), ([0] * len(idxs), idxs)), shape=(1, self.item_sim.shape[0]))
        scores_row = user_vec.dot(self.item_sim).tocsr()
        exclude_idx = [self.book_to_idx[b] for b in seen if b in self.book_to_idx]
        top_idx = _topk_from_sparse_row(scores_row, n, exclude_idx=exclude_idx)
        return [self.idx_to_book[i] for i in top_idx]


class SVDRecommender:
    def __init__(
        self,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
        user_to_idx: Dict[int, int],
        idx_to_user: Dict[int, int],
        book_to_idx: Dict[int, int],
        idx_to_book: Dict[int, int],
        global_mean: float,
        reg: float = 0.0,
        popular_idx: Optional[np.ndarray] = None,
    ):
        self.user_factors = user_factors
        self.item_factors = item_factors
        self.user_to_idx = user_to_idx
        self.idx_to_user = idx_to_user
        self.book_to_idx = book_to_idx
        self.idx_to_book = idx_to_book
        self.global_mean = float(global_mean)
        self.reg = float(reg)
        self.popular_idx = popular_idx

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        n_components: int = 50,
        random_state: int = 42,
        all_book_ids: Optional[Iterable[int]] = None,
        reg: float = 0.0,
    ) -> "SVDRecommender":
        user_ids = np.array(sorted(train_df["user_id"].unique()))
        book_ids = np.array(sorted(all_book_ids)) if all_book_ids is not None else np.array(sorted(train_df["book_id"].unique()))
        user_to_idx, idx_to_user = build_id_mappings(user_ids)
        book_to_idx, idx_to_book = build_id_mappings(book_ids)

        global_mean = train_df["rating"].mean()
        rows = train_df["user_id"].map(user_to_idx).to_numpy()
        cols = train_df["book_id"].map(book_to_idx).to_numpy()
        data = (train_df["rating"].to_numpy() - global_mean).astype(np.float32)
        r_mat = coo_matrix((data, (rows, cols)), shape=(len(user_ids), len(book_ids))).tocsr()

        svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        user_factors = svd.fit_transform(r_mat)
        item_factors = svd.components_.T
        pop_counts = train_df["book_id"].value_counts()
        popular_idx = np.array(
            [book_to_idx[int(bid)] for bid in pop_counts.index if int(bid) in book_to_idx],
            dtype=np.int32,
        )
        return cls(
            user_factors,
            item_factors,
            user_to_idx,
            idx_to_user,
            book_to_idx,
            idx_to_book,
            global_mean,
            reg=reg,
            popular_idx=popular_idx,
        )

    def with_reg(self, reg: float) -> "SVDRecommender":
        return SVDRecommender(
            self.user_factors,
            self.item_factors,
            self.user_to_idx,
            self.idx_to_user,
            self.book_to_idx,
            self.idx_to_book,
            self.global_mean,
            reg=reg,
            popular_idx=self.popular_idx,
        )

    def _predict_scores(self, user_vec: np.ndarray, item_mat: np.ndarray) -> np.ndarray:
        scores = user_vec @ item_mat.T
        if self.reg > 0:
            scores = scores / (1.0 + self.reg)
        return self.global_mean + scores

    def predict(self, user_id: int, book_id: int) -> float:
        u = self.user_to_idx.get(user_id)
        i = self.book_to_idx.get(book_id)
        if u is None or i is None:
            return self.global_mean
        return float(self._predict_scores(self.user_factors[u], self.item_factors[i].reshape(1, -1))[0])

    def score_candidates(self, user_id: int, candidates: Iterable[int]) -> Dict[int, float]:
        u = self.user_to_idx.get(user_id)
        if u is None:
            return {}
        candidate_idx = [self.book_to_idx[b] for b in candidates if b in self.book_to_idx]
        if not candidate_idx:
            return {}
        scores = self._predict_scores(self.user_factors[u], self.item_factors[candidate_idx])
        return {
            self.idx_to_book[idx]: float(score)
            for idx, score in zip(candidate_idx, scores)
        }

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        seen: Optional[set] = None,
        candidate_size: Optional[int] = None,
        ann_index=None,
    ) -> List[int]:
        u = self.user_to_idx.get(user_id)
        if u is None:
            return []
        seen = seen or set()
        if candidate_size and ann_index is not None:
            candidate_idx = query_ann_index(ann_index, self.user_factors[u], candidate_size)
            if candidate_idx:
                candidate_idx = [idx for idx in candidate_idx if self.idx_to_book[idx] not in seen]
                if candidate_idx:
                    scores = self._predict_scores(self.user_factors[u], self.item_factors[candidate_idx])
                    top_local = _topk_indices(scores, min(n, scores.size))
                    return [self.idx_to_book[candidate_idx[i]] for i in top_local]
        if candidate_size and ann_index is None and self.popular_idx is not None:
            candidate_idx = [idx for idx in self.popular_idx if self.idx_to_book[idx] not in seen][:candidate_size]
            if candidate_idx:
                scores = self._predict_scores(self.user_factors[u], self.item_factors[candidate_idx])
                top_local = _topk_indices(scores, min(n, scores.size))
                return [self.idx_to_book[candidate_idx[i]] for i in top_local]
        scores = self._predict_scores(self.user_factors[u], self.item_factors)
        exclude_idx = [self.book_to_idx[b] for b in seen if b in self.book_to_idx]
        if exclude_idx:
            scores[np.array(exclude_idx, dtype=np.int32)] = -np.inf
        top_idx = _topk_indices(scores, min(n, scores.size))
        return [self.idx_to_book[i] for i in top_idx if np.isfinite(scores[i])][:n]

    def rmse(self, test_df: pd.DataFrame) -> float:
        user_idx = test_df["user_id"].map(self.user_to_idx)
        book_idx = test_df["book_id"].map(self.book_to_idx)
        mask = user_idx.notna() & book_idx.notna()
        preds = np.full(len(test_df), self.global_mean, dtype=np.float32)
        if mask.any():
            u_idx = user_idx[mask].astype(int).to_numpy()
            b_idx = book_idx[mask].astype(int).to_numpy()
            dots = np.sum(self.user_factors[u_idx] * self.item_factors[b_idx], axis=1)
            if self.reg > 0:
                dots = dots / (1.0 + self.reg)
            preds[mask.to_numpy()] = self.global_mean + dots
        rmse = np.sqrt(np.mean((preds - test_df["rating"].to_numpy()) ** 2))
        return float(rmse)


def build_user_profiles_tfidf(
    train_df: pd.DataFrame,
    tfidf_matrix: csr_matrix,
    book_to_idx: Dict[int, int],
    threshold: float = 4.0,
) -> Dict[int, np.ndarray]:
    user_profiles = {}
    liked = train_df[train_df["rating"] >= threshold]
    for user_id, group in liked.groupby("user_id"):
        idxs = [book_to_idx[b] for b in group["book_id"].values if b in book_to_idx]
        if not idxs:
            continue
        profile = tfidf_matrix[idxs].mean(axis=0)
        profile = np.asarray(profile)
        if profile.ndim == 1:
            profile = profile.reshape(1, -1)
        user_profiles[int(user_id)] = profile
    return user_profiles


def recommend_content_for_user(
    user_id: int,
    user_profiles: Dict[int, np.ndarray],
    tfidf_matrix: csr_matrix,
    idx_to_book: Dict[int, int],
    book_to_idx: Dict[int, int],
    n: int = 10,
    seen: Optional[set] = None,
) -> List[int]:
    profile = user_profiles.get(user_id)
    if profile is None:
        return []
    if isinstance(profile, np.matrix):
        profile = np.asarray(profile)
    if getattr(profile, "ndim", 0) == 1:
        profile = np.asarray(profile).reshape(1, -1)
    sims = linear_kernel(profile, tfidf_matrix).flatten()
    seen = seen or set()
    for b in seen:
        idx = book_to_idx.get(b)
        if idx is not None:
            sims[idx] = -np.inf
    top_idx = np.argpartition(sims, -min(n, len(sims)))[-min(n, len(sims)) :]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    return [idx_to_book[i] for i in top_idx if np.isfinite(sims[i])][:n]


def tune_svd(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_components_list: Iterable[int],
    reg_list: Iterable[float],
    all_book_ids: Optional[Iterable[int]] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, SVDRecommender]:
    n_components_list = list(n_components_list)
    reg_list = list(reg_list)
    rows = []
    best_model = None
    best_rmse = float("inf")
    for n_components in n_components_list:
        base_model = SVDRecommender.fit(
            train_df,
            n_components=n_components,
            random_state=random_state,
            all_book_ids=all_book_ids,
            reg=0.0,
        )
        for reg in reg_list:
            model = base_model.with_reg(reg)
            rmse = model.rmse(val_df)
            rows.append({"n_components": n_components, "reg": reg, "rmse": rmse})
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
    results = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    if best_model is None:
        best_model = SVDRecommender.fit(
            train_df,
            n_components=min(n_components_list),
            random_state=random_state,
            all_book_ids=all_book_ids,
            reg=0.0,
        )
    return results, best_model
