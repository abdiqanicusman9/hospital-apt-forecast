"""Which stage will the attack be in a week from now?

Two models answer the same question from the same logs:

* chain   guesses today's stage from today's numbers (logistic regression), keeps a
          running belief about the attack, and moves it seven days ahead with the
          stage-to-stage odds it learned
* forest  a random forest that goes straight from the numbers to the stage in a week

Hospitals are split, not days: no day of a test hospital is ever used for training.
"""
import concurrent.futures as cf

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import WARM_UP, cross_department, daily, fan_out_ratio, with_history
from .simulate import DEPT_OF, HOSTS, N_PC, STAGES, simulate

AHEAD, K = 7, len(STAGES)


def prepare(job):
    seed, attack, days = job
    w = simulate(seed, days, attack)
    x = daily(w)
    return dict(seed=seed, attack=attack, today=x.to_numpy(), x=with_history(x).to_numpy(), names=list(with_history(x).columns),
                stage=w.truth.stage.to_numpy())


def make_worlds(n, days=120, first_seed=2000, workers=6):
    jobs = [(first_seed + i, i % 4 != 3, days) for i in range(n)]       # one in four stays quiet
    with cf.ProcessPoolExecutor(workers) as pool:
        return list(pool.map(prepare, jobs, chunksize=4))


def pairs(worlds):
    """Days with enough past to compare with and enough future to check."""
    xs, ys = [], []
    for w in worlds:
        use = np.arange(WARM_UP, len(w["stage"]) - AHEAD)
        xs.append(w["x"][use])
        ys.append(w["stage"][use + AHEAD])
    return np.vstack(xs), np.concatenate(ys)


class Chain:
    def __init__(self, trust=0.5, alpha=20):
        self.trust, self.alpha = trust, alpha

    def fit(self, worlds):
        x = np.vstack([w["x"][WARM_UP:] for w in worlds])
        y = np.concatenate([w["stage"][WARM_UP:] for w in worlds])
        self.model = make_pipeline(StandardScaler(), LogisticRegression(alpha=self.alpha, max_iter=300)).fit(x, y)
        self.prior = np.bincount(y, minlength=K) / len(y)
        move = np.full((K, K), 0.05)
        for w in worlds:
            np.add.at(move, (w["stage"][:-1], w["stage"][1:]), 1)
        self.move = move / move.sum(1, keepdims=True)
        self.jump = np.linalg.matrix_power(self.move, AHEAD)
        return self

    def belief(self, w):
        seen = (self.model.predict_proba(w["x"]) / self.prior) ** self.trust
        b, out = np.eye(K)[0], []
        for day in range(len(seen)):
            b = b @ self.move
            if day >= WARM_UP:
                b = b * seen[day]
            b = b / b.sum()
            out.append(b)
        return np.array(out)

    def predict(self, w):
        return self.belief(w) @ self.jump


class Forest:
    def __init__(self, leaf=10):
        self.leaf = leaf

    def fit(self, worlds):
        x, y = pairs(worlds)
        self.model = RandomForestClassifier(200, min_samples_leaf=self.leaf, max_features=0.15, class_weight="balanced_subsample",
                                            n_jobs=6, random_state=0).fit(x, y)
        return self

    def predict(self, w):
        return self.model.predict_proba(w["x"])


def collect(model, worlds):
    p, y = [], []
    for w in worlds:
        use = np.arange(WARM_UP, len(w["stage"]) - AHEAD)
        p.append(model.predict(w)[use])
        y.append(w["stage"][use + AHEAD])
    return np.vstack(p), np.concatenate(y)


def score(p, y):
    guess = p.argmax(1)
    p = np.clip(p, 1e-6, 1)
    return dict(macro_f1=f1_score(y, guess, average="macro"), balanced_accuracy=balanced_accuracy_score(y, guess),
                log_loss=log_loss(y, p / p.sum(1, keepdims=True), labels=range(K)), accuracy=float((guess == y).mean()))


def warnings(model, worlds, limit):
    """Alarm on the first two days in a row on which theft within reach (collection or
    exfiltration in a week) is likelier than the limit. Counts how early that is."""
    lead, missed, late, false_days, quiet_days = [], 0, 0, 0, 0
    for w in worlds:
        risk = model.predict(w)[:, 4:].sum(1)
        risk[:WARM_UP] = 0
        on = (risk > limit) & (np.roll(risk, 1) > limit)
        start = np.flatnonzero(w["stage"])
        before = np.arange(len(risk)) < (start[0] if len(start) else len(risk))
        false_days += int((on & before).sum())
        quiet_days += int(before[WARM_UP:].sum())
        theft = np.flatnonzero(w["stage"] == 5)
        if len(theft):
            alarm = np.flatnonzero(on & ~before)
            if not len(alarm):
                missed += 1
            elif alarm[0] >= theft[0]:
                late += 1
                lead.append(int(theft[0] - alarm[0]))
            else:
                lead.append(int(theft[0] - alarm[0]))
    n = len(lead) + missed
    return dict(limit=limit, thefts=n, warned_before=n - missed - late, warned_late=late, never=missed,
                median_days_ahead=float(np.median(lead)) if lead else None,
                false_alarm_days_per_30=round(30 * false_days / quiet_days, 2))


def pick_limit(model, worlds, allowed=1.0):
    """The lowest limit that gives at most this many false alarm days a month."""
    for limit in np.arange(0.05, 0.96, 0.05):
        if warnings(model, worlds, limit)["false_alarm_days_per_30"] <= allowed:
            return round(float(limit), 2)
    return 0.95


def feature_power(seeds, days=120):
    """How well each of the two hand-made features separates days, on its own."""
    fan, cross, stage = [], [], []
    rest = [h for h in range(len(HOSTS)) if DEPT_OF[h] != 6 or h >= N_PC]
    for s in seeds:
        w = simulate(s, days)
        ratio, count = fan_out_ratio(w)
        fan.append(np.stack([ratio[:, rest].max(1), count[:, rest].max(1)], 1)[WARM_UP:])
        cross.append(cross_department(w)[:, (w.users.department != "IT").to_numpy()].max(1)[WARM_UP:])
        stage.append(w.truth.stage.to_numpy()[WARM_UP:])
    fan, cross, stage = np.vstack(fan), np.concatenate(cross), np.concatenate(stage)
    lateral, quiet = stage == 3, stage == 0
    use = lateral | quiet
    return dict(fan_out_ratio=roc_auc_score(lateral[use], fan[use, 0]), fan_out_plain_count=roc_auc_score(lateral[use], fan[use, 1]),
                cross_department=roc_auc_score(lateral[use], cross[use]))


def run(n=120):
    worlds = make_worlds(n)
    train, check, test = worlds[: n * 3 // 5], worlds[n * 3 // 5: n * 3 // 4], worlds[n * 3 // 4:]
    # settings are chosen on the check hospitals, the test hospitals are used once
    tried = []
    for trust in (0.15, 0.3, 0.5, 0.8):
        m = Chain(trust).fit(train)
        tried.append((score(*collect(m, check))["log_loss"], "chain", trust, m))
    for leaf in (5, 15, 40):
        m = Forest(leaf).fit(train)
        tried.append((score(*collect(m, check))["log_loss"], "forest", leaf, m))
    chosen = {k: min((t for t in tried if t[1] == k), key=lambda t: t[0]) for k in ("chain", "forest")}

    _, y = collect(chosen["forest"][3], test)
    _, y_train = pairs(train)
    odds = np.bincount(y_train, minlength=K) / len(y_train)
    today = np.concatenate([w["stage"][WARM_UP:len(w["stage"]) - AHEAD] for w in test])
    chain = chosen["chain"][3]
    out = dict(hospitals=dict(train=len(train), check=len(check), test=len(test)), test_days=len(y), days_ahead=AHEAD,
               stages=STAGES, test_days_per_stage=np.bincount(y, minlength=K).tolist(),
               settings=[dict(model=k, setting=s, log_loss=round(l, 3)) for l, k, s, _ in tried], models={})
    out["models"]["always the usual odds"] = score(np.tile(odds, (len(y), 1)), y)
    predictions = {}
    for name, (_, _, setting, m) in chosen.items():
        p, _ = collect(m, test)
        predictions[name] = p
        limit = pick_limit(m, check)
        out["models"][name] = dict(score(p, y), setting=setting, warning=warnings(m, test, limit),
                                   confusion=confusion_matrix(y, p.argmax(1), labels=range(K)).tolist())
    out["models"]["knows today's true stage"] = score(chain.jump[today], y)

    # is the difference between the two models more than luck? Draw the test hospitals again and again
    rng, size = np.random.default_rng(0), len(y) // len(test)
    diffs = []
    for _ in range(500):
        rows = (rng.integers(0, len(test), len(test))[:, None] * size + np.arange(size)).ravel()
        f1 = [f1_score(y[rows], predictions[k][rows].argmax(1), average="macro") for k in ("forest", "chain")]
        diffs.append(f1[0] - f1[1])
    out["forest_minus_chain_f1"] = dict(mean=float(np.mean(diffs)), low=float(np.quantile(diffs, .025)), high=float(np.quantile(diffs, .975)))
    importance = sorted(zip(chosen["forest"][3].model.feature_importances_, worlds[0]["names"]), reverse=True)[:12]
    out["most_used"] = [dict(name=n, share=round(float(v), 3)) for v, n in importance]
    return out, chosen, test
