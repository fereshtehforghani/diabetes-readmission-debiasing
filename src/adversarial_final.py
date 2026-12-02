"""Adversarial debiasing on the max-F1 baselines: the training code of notebook 07 in notebooks_final and notebooks_final_SMOTE.

The two notebooks take the data, split, baselines and metrics from `eo_postprocessing` (imported as `eo`) and the
adversarial training from this module, so that both run the same code:

  fit_mlp_adversarial   `eo.fit_mlp`'s training loop with an adversary (Zhang, Lemoine and Mitchell 2018) added.
                        With lam = 0 the adversary never reaches the predictor, and the scores equal eo.fit_mlp's.
  mlp_logits            the logit of a saved predictor on every split (the input of the leakage audit)
  fresh_audit           notebook 05's leakage audit: a new adversary learns the group from a frozen model's
                        (logit, label); its balanced accuracy shows how much group information the score still holds
"""
import copy

import numpy as np
import pandas as pd
import torch                      # import torch before xgboost (both use OpenMP)
import torch.nn as nn
import torch.nn.functional as F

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
