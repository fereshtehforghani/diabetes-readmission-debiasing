"""Notebook 02's random forest, XGBoost and MLP with per-example training weights, for JTT (notebook 04).

src/common.py stays unchanged; the logistic regression keeps using src.common.fit_logreg. The hyperparameters are
copied from the model-definition cell of notebooks/02_baselines_eo_gap_race_and_age.ipynb. Every function takes
`sample_weight=None` (one weight per training encounter) and returns (scores, model), where scores holds the
predicted probability of readmission for "train", "val" and "test". Validation data are only used unweighted: for
XGBoost's and the MLP's early stopping, the validation loss counts every encounter once.

    from src.common import load_data
    from src.jtt_models import fit_rf, fit_xgb, fit_mlp_weighted
    data = load_data()
    scores, forest = fit_rf(data, seed=0)          # scores["train_oob"]: out-of-bag training scores
"""
from __future__ import annotations

import copy

import numpy as np

RF_PARAMS = dict(n_estimators=500, min_samples_leaf=25, max_features="sqrt", n_jobs=-1)
XGB_PARAMS = dict(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  tree_method="hist", eval_metric="logloss", early_stopping_rounds=100, n_jobs=4)
SPLITS = ("train", "val", "test")


def _forest_proba(forest, X, n_chunks: int = 16) -> np.ndarray:
    """Mean of the trees' class-1 probabilities, added up in a fixed order.
    sklearn's predict_proba adds the trees in the order its threads finish, so the last bits of its scores change
    from call to call (up to ~2e-16). Here chunks of trees run in parallel and the chunk sums are added in order,
    so repeated calls give identical scores. The value is the same mean up to rounding."""
    from joblib import Parallel, delayed
    trees = forest.estimators_
    def part(idx):
        out = np.zeros(X.shape[0])
        for i in idx:
            out += trees[i].predict_proba(X, check_input=False)[:, 1]
        return out
    parts = Parallel(n_jobs=forest.n_jobs, prefer="threads")(delayed(part)(c) for c in np.array_split(np.arange(len(trees)), n_chunks))
    total = np.zeros(X.shape[0])
    for p in parts:
        total += p
    return total / len(trees)


def fit_rf(data, seed: int, sample_weight=None, oob_score: bool = True):
    """Notebook 02's random forest (500 trees, min_samples_leaf = 25, max_features = "sqrt"), random_state = seed.
    With oob_score=True (the default) scores also holds "train_oob": each training encounter scored by the trees
    whose bootstrap sample left it out. oob_score changes neither the trees nor the train/val/test scores."""
    from sklearn.ensemble import RandomForestClassifier
    X = {s: np.ascontiguousarray(data.X[s], dtype=np.float32) for s in SPLITS}
    m = RandomForestClassifier(**RF_PARAMS, oob_score=oob_score, random_state=seed)
    m.fit(X["train"], data.y["train"], sample_weight=sample_weight)
    scores = {s: _forest_proba(m, X[s]) for s in SPLITS}
    if oob_score:
        scores["train_oob"] = m.oob_decision_function_[:, 1].copy()
    return scores, m


def fit_xgb(data, seed: int, sample_weight=None):
    """Notebook 02's XGBoost (depth 4, learning rate 0.03, up to 3000 rounds), random_state = seed. Early stopping
    after 100 rounds without improvement of the validation log loss, which is unweighted: sample_weight applies to
    the training set only. Scores come from the best iteration (model.best_iteration)."""
    from xgboost import XGBClassifier
    m = XGBClassifier(**XGB_PARAMS, random_state=seed)
    m.fit(data.X["train"], data.y["train"], sample_weight=sample_weight, eval_set=[(data.X["val"], data.y["val"])], verbose=False)
    scores = {s: m.predict_proba(data.X[s])[:, 1] for s in SPLITS}
    return scores, m


def fit_mlp_weighted(data, seed: int, sample_weight=None, max_epochs: int = 40, patience: int = 6, batch: int = 256):
    """src.common.fit_mlp with a weighted training loss: per batch, the mean over its encounters of w_i times the
    binary cross-entropy, i.e. (w * loss).mean(). It is computed by BCEWithLogitsLoss(weight=w), which multiplies the
    per-encounter losses by w before the mean, so all weights equal to 1 reproduce fit_mlp exactly. Early stopping on
    the unweighted validation loss, as in fit_mlp. Returns (scores, model) from the best validation epoch
    (model.best_epoch)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    Xtr, ytr = torch.tensor(data.X["train"]), torch.tensor(data.y["train"], dtype=torch.float32).unsqueeze(1)
    Xva, yva = torch.tensor(data.X["val"]), torch.tensor(data.y["val"], dtype=torch.float32).unsqueeze(1)
    w = None if sample_weight is None else torch.tensor(np.asarray(sample_weight, dtype=np.float32)).unsqueeze(1)
    if w is not None and w.shape[0] != Xtr.shape[0]:
        raise ValueError(f"sample_weight has {w.shape[0]} entries for {Xtr.shape[0]} training encounters")
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    criterion = nn.BCEWithLogitsLoss(); optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = dict(loss=np.inf)
    for epoch in range(1, max_epochs + 1):
        model.train(); perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), batch):
            b = perm[i:i + batch]
            optimizer.zero_grad()
            out = model(Xtr[b])
            loss = criterion(out, ytr[b]) if w is None else F.binary_cross_entropy_with_logits(out, ytr[b], weight=w[b])
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xva), yva).item()               # unweighted
        if val_loss < best["loss"] - 1e-5:
            best = dict(loss=val_loss, epoch=epoch, state=copy.deepcopy(model.state_dict()))
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"]); model.eval(); model.best_epoch = best["epoch"]
    with torch.no_grad():
        scores = {s: torch.sigmoid(model(torch.tensor(data.X[s]))).squeeze(1).numpy() for s in SPLITS}
    return scores, model
