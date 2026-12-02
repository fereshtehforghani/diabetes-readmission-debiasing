"""Adversarial debiasing on the max-F1 baselines: the training code of notebook 07 in notebooks_final and notebooks_final_SMOTE.

The two notebooks take the data, split, baselines and metrics from `eo_postprocessing` (imported as `eo`) and the
adversarial training from this module, so that both run the same code:

  fit_mlp_adversarial   `eo.fit_mlp`'s training loop with an adversary (Zhang, Lemoine and Mitchell 2018) added.
                        With lam = 0 the adversary never reaches the predictor, and the scores equal eo.fit_mlp's.
  mlp_logits            the logit of a saved predictor on every split (the input of the leakage audit)
  fresh_audit           notebook 05's leakage audit: a new adversary learns the group from a frozen model's
                        (logit, label); its balanced accuracy shows how much group information the score still holds
  fit_logreg_adversarial, fit_xgb_adversarial
                        notebook 05b's design: start from the eo baseline (logreg_start, xgb_start), train the adversary
                        alone on it, then train both together. Their lam = 0 control is extra training, not the baseline.
"""
import copy

import numpy as np
import pandas as pd
import torch                      # import torch before xgboost (both use OpenMP)
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb             # after torch
from sklearn.linear_model import LogisticRegression

ADV_HIDDEN = 16                   # adversary: [s, y, s*y] -> 16 -> K, ReLU (notebook 05's default adversary)
ADV_LR = 1e-3                     # adversary learning rate (Adam)
CLASS_WEIGHT_CAP = 10.0           # class weights N / (K * N_k) from the training rows, capped at this value
ADV_SEED = 1_000                  # the adversary of model seed s is initialised from seed ADV_SEED + s (notebook 05's stage-B seed)
AUDIT_EPOCHS, AUDIT_BATCH, AUDIT_SEED = 20, 1024, 10_000   # fresh-adversary audit, as in notebook 05


def codes(groups, order):
    """Group labels -> integer codes 0..K-1 in the order of `order`."""
    c = pd.Categorical(groups, categories=order).codes.astype(np.int64)
    assert (c >= 0).all(), "a row has a group that is not in `order`"
    return c


def class_weights(a_train, K, cap=CLASS_WEIGHT_CAP):
    """N / (K * N_k) from the training rows, capped at `cap`. Every group then has the same total weight in the
    adversary's loss, except a group so small that its weight reaches the cap."""
    n = np.bincount(a_train, minlength=K).astype(float)
    return torch.tensor(np.minimum(n.sum() / (K * np.maximum(n, 1)), cap), dtype=torch.float32)


def adversary(K, seed, hidden=ADV_HIDDEN):
    """[s, y, s*y] -> hidden -> K. Initialised from its own seed inside a forked random state, so building it leaves
    the global random state, and every generator of the caller, as it was."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, K))


def adv_input(s, y):
    return torch.stack([s, y, s * y], dim=1)


def balanced_accuracy(adv, s, y, a, K):
    """Mean, over the groups present, of the adversary's recall for that group (chance = 1/K)."""
    with torch.no_grad():
        pred = adv(adv_input(s, y)).argmax(1)
    return float(np.mean([(pred[a == k] == k).float().mean().item() for k in range(K) if bool((a == k).any())]))


def fit_mlp_adversarial(X, y, a, K, weight, seed, lam, max_epochs=40, patience=6, batch=256):
    """`eo.fit_mlp(X, y, seed)` with an adversary. Lines ending in `# +` are additions; every other line is eo.fit_mlp's.

    Each minibatch: (1) one adversary step on the detached logit; (2) one predictor step on L_P - lam * L_A with the
    adversary held fixed (notebook 05's order). The adversary sees [s, y, s*y], where s is the predictor's logit, and
    learns the group with class-weighted cross-entropy (`weight`). Early stopping is eo.fit_mlp's: on the validation
    readmission loss, keeping the best epoch, so the stopping rule uses no group information.

    a: {"train": codes, "val": codes} of the target attribute; K: its number of groups.
    Returns the best epoch's validation and test scores (pv, pt), predictor weights and co-trained adversary accuracy
    on validation; the best and the last epoch; `diverged` (no epoch had a finite validation loss: eo.fit_mlp raises
    KeyError then, here the run is kept with NaN scores); and a per-epoch log.
    """
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    Xtr, ytr = torch.tensor(X["train"]), torch.tensor(y["train"], dtype=torch.float32).unsqueeze(1)
    Xva, yva, Xte = torch.tensor(X["val"]), torch.tensor(y["val"], dtype=torch.float32).unsqueeze(1), torch.tensor(X["test"])
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    criterion = nn.BCEWithLogitsLoss(); optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    adv = adversary(K, ADV_SEED + seed); opt_a = torch.optim.Adam(adv.parameters(), lr=ADV_LR)                   # +
    a_tr, a_va = torch.as_tensor(a["train"]), torch.as_tensor(a["val"])                                         # +
    best, log = dict(loss=np.inf), []
    for epoch in range(1, max_epochs + 1):
        model.train(); perm = torch.randperm(len(Xtr), generator=gen)
        sum_p = sum_a = 0.0                                                                                       # +
        for i in range(0, len(Xtr), batch):
            b = perm[i:i + batch]
            optimizer.zero_grad(); out = model(Xtr[b]); loss = criterion(out, ytr[b])
            s, yb, ab = out.squeeze(1), ytr[b].squeeze(1), a_tr[b]                                                 # +
            loss_a = F.cross_entropy(adv(adv_input(s.detach(), yb)), ab, weight=weight)    # + (1) adversary step, detached logit
            opt_a.zero_grad(); loss_a.backward(); opt_a.step()                                                   # +
            sum_p += loss.item() * len(b); sum_a += loss_a.item() * len(b)                                        # +
            if lam != 0:                                                                     # + (2) predictor step on L_P - lam * L_A
                loss = loss - lam * F.cross_entropy(adv(adv_input(s, yb)), ab, weight=weight)                     # +
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            lv = model(Xva); val_loss = criterion(lv, yva).item()
            log.append(dict(epoch=epoch, L_P=sum_p / len(Xtr), L_A=sum_a / len(Xtr), val_loss=val_loss,                   # +
                            adv_bal_acc=balanced_accuracy(adv, lv.squeeze(1), yva.squeeze(1), a_va, K)))                # +
            if val_loss < best["loss"] - 1e-5:
                best = dict(loss=val_loss, epoch=epoch, pv=torch.sigmoid(lv).squeeze(1).numpy(), pt=torch.sigmoid(model(Xte)).squeeze(1).numpy(),
                            state=copy.deepcopy(model.state_dict()), adv_bal_acc=log[-1]["adv_bal_acc"])         # + (state, adv_bal_acc)
            elif "epoch" not in best:                        # + no finite validation loss yet: diverged (NaN weights do not recover)
                break                                                                                             # +
            elif epoch - best["epoch"] >= patience:
                break
    if "epoch" not in best:                                                                                       # +
        return dict(pv=np.full(len(Xva), np.nan, np.float32), pt=np.full(len(Xte), np.nan, np.float32), state=None,
                    best_epoch=0, stop_epoch=epoch, diverged=True, adv_bal_acc=np.nan, log=pd.DataFrame(log))
    return dict(pv=best["pv"], pt=best["pt"], state=best["state"], best_epoch=best["epoch"], stop_epoch=epoch,
                diverged=False, adv_bal_acc=best["adv_bal_acc"], log=pd.DataFrame(log))


def mlp_logits(state, X, splits=("train", "val", "test")):
    """Logit of a saved predictor (eo.fit_mlp's architecture) on each split, as float32 tensors."""
    with torch.random.fork_rng(devices=[]):                 # building the layers draws random numbers; keep the caller's state
        model = nn.Sequential(nn.Linear(X["train"].shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return {s: model(torch.tensor(X[s])).squeeze(1) for s in splits}


def fresh_audit(s, y, a, K, weight, seed, split="val", use_score=True, epochs=AUDIT_EPOCHS, batch=AUDIT_BATCH):
    """Notebook 05's leakage audit. A new adversary (the training adversary's architecture, seed AUDIT_SEED + seed)
    is trained for `epochs` epochs on the training rows' (logit, label) of a frozen model, with the same class
    weights, and scored on `split`: its balanced accuracy over the groups (chance 1/K) and its recall for each group.
    use_score=False sets the logit to 0, which measures what the label alone reveals.
    s: {split: logits (tensor)}; y: {split: labels}; a: {split: group codes}."""
    s_tr, s_ev = s["train"], s[split]
    if not use_score:
        s_tr, s_ev = torch.zeros_like(s_tr), torch.zeros_like(s_ev)
    if not (bool(torch.isfinite(s_tr).all()) and bool(torch.isfinite(s_ev).all())):
        return dict(fresh_adversary=np.nan)
    y_tr, y_ev = torch.as_tensor(y["train"], dtype=torch.float32), torch.as_tensor(y[split], dtype=torch.float32)
    a_tr, a_ev = torch.as_tensor(a["train"]), torch.as_tensor(a[split])
    adv = adversary(K, AUDIT_SEED + seed); opt = torch.optim.Adam(adv.parameters(), lr=ADV_LR)
    gen = torch.Generator().manual_seed(AUDIT_SEED + seed)
    for _ in range(epochs):
        perm = torch.randperm(len(s_tr), generator=gen)
        for i in range(0, len(s_tr), batch):
            b = perm[i:i + batch]
            loss = F.cross_entropy(adv(adv_input(s_tr[b], y_tr[b])), a_tr[b], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = adv(adv_input(s_ev, y_ev)).argmax(1)
    rec = [(pred[a_ev == k] == k).float().mean().item() if bool((a_ev == k).any()) else np.nan for k in range(K)]
    return dict(fresh_adversary=float(np.nanmean(rec)), **{f"recall_{k}": r for k, r in enumerate(rec)})


# --------------------------------------------------------------------------- logistic regression and XGBoost (notebook 05b's design)
# Each starts from its eo baseline (refitted with eo's settings), trains the adversary alone on the frozen baseline (stage B),
# then trains both together (stage C). The lam = 0 control is therefore extra training and differs from the baseline.
WARMUP_EPOCHS, JOINT_BATCH = 5, 1024              # notebook 05b: stage B length and the minibatch of stages B and C
LOGREG_STAGE_C = dict(lr=1e-3, epochs=15)         # notebook 05b's stage C for logistic regression (Adam)
XGB_STAGE_C = dict(eta=0.03, rounds=300)          # notebook 05b's stage C for XGBoost: 300 extra rounds at eo.fit_xgb's learning rate
XGB_TREES = dict(max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, tree_method="hist", nthread=4)   # eo.fit_xgb's trees
MAX_DELTA_STEP, HESS_FLOOR = 1.0, 1e-6            # notebook 05b: stage-C leaf values limited to +-1 before the learning rate; Hessian floor


def train_adversary(adv, s, y, a, weight, epochs, gen, batch=JOINT_BATCH):
    """The adversary alone on fixed logits (notebook 05b's stage B)."""
    opt = torch.optim.Adam(adv.parameters(), lr=ADV_LR)
    for _ in range(epochs):
        perm = torch.randperm(len(s), generator=gen)
        for i in range(0, len(s), batch):
            b = perm[i:i + batch]
            loss = F.cross_entropy(adv(adv_input(s[b], y[b])), a[b], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
    return adv


def _result(logits, log, steps):
    pv, pt = torch.sigmoid(logits["val"]).numpy(), torch.sigmoid(logits["test"]).numpy()
    return dict(pv=pv, pt=pt, logits=logits, state=None, best_epoch=steps, stop_epoch=steps,
                diverged=not bool(np.isfinite(pv).all() and np.isfinite(pt).all()),
                adv_bal_acc=log[-1]["adv_bal_acc"] if log else np.nan, log=pd.DataFrame(log))


def logreg_start(X, y, C=1.0):
    """eo.fit_logreg's model, refitted with its settings (deterministic on one machine)."""
    return LogisticRegression(C=C, max_iter=3000).fit(X["train"], y["train"])


def linear_from(m):
    """A torch linear layer holding a fitted LogisticRegression's coefficients and intercept."""
    with torch.random.fork_rng(devices=[]):
        P = nn.Linear(m.coef_.shape[1], 1)
    with torch.no_grad():
        P.weight.copy_(torch.tensor(m.coef_, dtype=torch.float32)); P.bias.copy_(torch.tensor(m.intercept_, dtype=torch.float32))
    return P


def linear_logits(m, X):
    with torch.no_grad():
        P = linear_from(m)
        return {s: P(torch.tensor(X[s])).squeeze(1) for s in ("train", "val", "test")}


def fit_logreg_adversarial(X, y, a, K, weight, seed, lam, start, C=1.0, lr=LOGREG_STAGE_C["lr"], epochs=LOGREG_STAGE_C["epochs"], batch=JOINT_BATCH):
    """Notebook 05b's logistic regression: the coefficients of `start` (eo.fit_logreg's model) in a linear layer; stage B, the adversary
    alone for WARMUP_EPOCHS epochs on the frozen logits; stage C, `epochs` epochs of Adam on minibatches, each with one adversary step on
    the detached logit and one predictor step on sklearn's per-row objective (log-loss + ||w||^2 / (2 C N)) - lam * L_A."""
    Xs = {s: torch.tensor(X[s]) for s in ("train", "val", "test")}
    ytr, yva = torch.tensor(y["train"], dtype=torch.float32), torch.tensor(y["val"], dtype=torch.float32)
    a_tr, a_va = torch.as_tensor(a["train"]), torch.as_tensor(a["val"]); n = len(ytr)
    P = linear_from(start)
    with torch.no_grad():
        s0 = P(Xs["train"]).squeeze(1)
    adv = adversary(K, ADV_SEED + seed)
    train_adversary(adv, s0, ytr, a_tr, weight, WARMUP_EPOCHS, torch.Generator().manual_seed(2_000 + seed))       # stage B
    g = torch.Generator().manual_seed(3_000 + seed)                                                               # stage-C batch order
    opt_p, opt_a = torch.optim.Adam(P.parameters(), lr=lr), torch.optim.Adam(adv.parameters(), lr=ADV_LR)
    log = []
    for epoch in range(1, epochs + 1):                                                                           # stage C
        perm = torch.randperm(n, generator=g); sum_p = sum_a = 0.0
        for i in range(0, n, batch):
            b = perm[i:i + batch]; yb, ab = ytr[b], a_tr[b]
            s = P(Xs["train"][b]).squeeze(1)
            loss_a = F.cross_entropy(adv(adv_input(s.detach(), yb)), ab, weight=weight)                         # 1) adversary step
            opt_a.zero_grad(); loss_a.backward(); opt_a.step()
            bce = F.binary_cross_entropy_with_logits(s, yb)                                                      # 2) predictor step
            loss_p = bce + P.weight.pow(2).sum() / (2 * C * n)
            if lam != 0:
                loss_p = loss_p - lam * F.cross_entropy(adv(adv_input(s, yb)), ab, weight=weight)
            opt_p.zero_grad(); loss_p.backward(); opt_p.step()
            sum_p += bce.item() * len(b); sum_a += loss_a.item() * len(b)
        with torch.no_grad():
            s_va = P(Xs["val"]).squeeze(1)
            log.append(dict(epoch=epoch, L_P=sum_p / n, L_A=sum_a / n, val_loss=F.binary_cross_entropy_with_logits(s_va, yva).item(),
                            adv_bal_acc=balanced_accuracy(adv, s_va, yva, a_va, K)))
    with torch.no_grad():
        logits = {s: P(Xs[s]).squeeze(1) for s in ("train", "val", "test")}
    return _result(logits, log, epochs)


def xgb_start(X, y, seed):
    """eo.fit_xgb's model, refitted with its settings and seed."""
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                          tree_method="hist", eval_metric="logloss", early_stopping_rounds=100, random_state=seed, n_jobs=4)
    m.fit(X["train"], y["train"], eval_set=[(X["val"], y["val"])], verbose=False)
    return m


def xgb_margins(m, X):
    """The baseline's logit (margin) on each split, from its trees up to the best iteration (what predict_proba uses)."""
    b, it = m.get_booster(), (0, m.best_iteration + 1)
    return {s: torch.from_numpy(b.predict(xgb.DMatrix(X[s]), output_margin=True, iteration_range=it)) for s in ("train", "val", "test")}


def xgb_params(seed, eta):
    return XGB_TREES | dict(eta=eta, seed=seed, objective="binary:logistic", base_score=0.5, max_delta_step=MAX_DELTA_STEP)


def xgb_dmatrices(X, y, margins0):
    return {s: xgb.DMatrix(X[s], label=y[s], base_margin=margins0[s].numpy()) for s in ("train", "val", "test")}


def minibatches(n, gen, batch=JOINT_BATCH):
    while True:
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            yield perm[i:i + batch]


def fit_xgb_adversarial(X, y, a, K, weight, seed, lam, margins0, eta=XGB_STAGE_C["eta"], rounds=XGB_STAGE_C["rounds"], log_every=20):
    """Notebook 05b's XGBoost (fair adversarial gradient tree boosting, Grari et al. 2019): `rounds` trees added on top of the
    baseline's margin (`margins0`, passed as base_margin). Stage B as for logistic regression. Before each round the adversary takes
    one pass over the training rows on the current margins; the round's tree then fits the gradient (p - y) - lam * N * dL_A/ds with
    the adversary held fixed, with the log-loss Hessian p(1 - p) (floored) and max_delta_step = 1."""
    ytr, yva = torch.tensor(y["train"], dtype=torch.float32), torch.tensor(y["val"], dtype=torch.float32)
    a_tr, a_va = torch.as_tensor(a["train"]), torch.as_tensor(a["val"]); n = len(ytr)
    adv = adversary(K, ADV_SEED + seed)
    train_adversary(adv, margins0["train"], ytr, a_tr, weight, WARMUP_EPOCHS, torch.Generator().manual_seed(2_000 + seed))   # stage B
    D = xgb_dmatrices(X, y, margins0)
    bst = xgb.Booster(xgb_params(seed, eta), [D["train"], D["val"]])
    batches = minibatches(n, torch.Generator().manual_seed(3_000 + seed))
    opt_a = torch.optim.Adam(adv.parameters(), lr=ADV_LR)
    per_round = -(-n // JOINT_BATCH)                                                                   # one pass over the training rows
    log, sum_a, n_a = [], 0.0, 0
    for r in range(rounds):
        s = torch.from_numpy(bst.predict(D["train"], output_margin=True))
        for _ in range(per_round):                                                                     # 1) adversary steps on the current margins
            b = next(batches)
            loss_a = F.cross_entropy(adv(adv_input(s[b], ytr[b])), a_tr[b], weight=weight)
            opt_a.zero_grad(); loss_a.backward(); opt_a.step(); sum_a += loss_a.item(); n_a += 1
        p = torch.sigmoid(s); grad = p - ytr                                                           # 2) one tree on the predictor's gradient
        if lam != 0:
            s_req = s.clone().requires_grad_(True)
            g_adv, = torch.autograd.grad(n * F.cross_entropy(adv(adv_input(s_req, ytr)), a_tr, weight=weight), s_req)
            grad = grad - lam * g_adv
        bst.boost(D["train"], r, grad=grad.numpy(), hess=torch.clamp(p * (1 - p), min=HESS_FLOOR).numpy())
        if (r + 1) % log_every == 0 or r + 1 == rounds:
            s_va = torch.from_numpy(bst.predict(D["val"], output_margin=True))
            log.append(dict(epoch=r + 1, L_P=F.binary_cross_entropy_with_logits(s, ytr).item(), L_A=sum_a / max(n_a, 1),
                            val_loss=F.binary_cross_entropy_with_logits(s_va, yva).item(), adv_bal_acc=balanced_accuracy(adv, s_va, yva, a_va, K)))
            sum_a, n_a = 0.0, 0
    logits = {sp: torch.from_numpy(bst.predict(D[sp], output_margin=True)) for sp in ("train", "val", "test")}
    return _result(logits, log, rounds)
