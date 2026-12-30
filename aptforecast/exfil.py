"""Finds data leaving slowly: time series first, then learning from very few labels.

Step 1, time series. Each machine is compared with its own past: the same kind of day
(workday or weekend) over the last four weeks. What remains is a surprise score. A
running sum of surprises catches theft that stays small every single day.

Step 2, semi-supervised. An analyst has confirmed a few cases, everything else is
unlabelled. Two ways to use the unlabelled days are compared:

* self-training     the model labels the days it is very sure about and learns again
* reliable normals  theft is rare, so unlabelled days count as normal, except the most
                    suspicious ones, which are left out
"""
import concurrent.futures as cf

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from .features import grid, outgoing
from .simulate import HOSTS, OUTSIDE, simulate

WARM_UP = 21
NAMES = ["surprise", "running_sum", "surprise_night", "new_place", "size", "days_sending"]


def surprise(series, days=28):
    """Distance from the usual value of the same kind of day, in robust standard
    deviations. series: days x machines."""
    D = len(series)
    weekend = np.arange(D) % 7 >= 5
    out = np.zeros_like(series)
    for d in range(7, D):
        past = np.arange(max(0, d - days), d)
        past = past[weekend[past] == weekend[d]]
        middle = np.median(series[past], 0)
        spread = 1.4826 * np.median(np.abs(series[past] - middle), 0)
        out[d] = (series[d] - middle) / np.maximum(spread, 0.35)
    return np.clip(out, -10, 10)


def running_sum(z, forget=0.85, slack=0.7):
    out, c = np.zeros_like(z), np.zeros(z.shape[1])
    for d in range(len(z)):
        c = np.maximum(0, forget * c + z[d] - slack)
        out[d] = c
    return out


def machine_days(job):
    seed, days = job
    w = simulate(seed, days)
    H = len(HOSTS)
    hourly = outgoing(w).reshape(days, 24, H)
    day, night = np.log1p(hourly.sum(1)), np.log1p(hourly[:, [20, 21, 22, 23, 0, 1, 2, 3]].sum(1))
    z = surprise(day)
    f = w.flows[w.flows.dst >= OUTSIDE]
    born = f.groupby(["src", "dst"]).day.transform("min")
    fresh = f[(f.day - born) < 21]
    new_place = np.log1p(grid(fresh.day, fresh.src, fresh.bytes, (days, H)))
    big = grid(f.day, f.src, f.bytes, (days, H)) > 2e7
    sending = np.array([big[max(0, d - 13): d + 1].sum(0) for d in range(days)])
    x = np.stack([z, running_sum(z), surprise(night), new_place, day, sending], -1)
    theft = w.flows[w.bad_flows & (w.flows.dst == w.notes["drop"]).to_numpy()]
    y = grid(theft.day, theft.src, theft.bytes, (days, H))
    return x[WARM_UP:], y[WARM_UP:]


def self_training(x, y, pool, rounds=4, sure=0.9, seed=0):
    """Plain self-training: add the unlabelled days the model is sure about."""
    x_now, y_now, left = x, y, pool
    share = y.mean()
    for _ in range(rounds):
        m = forest(seed).fit(x_now, y_now)
        p = m.predict_proba(left)[:, 1]
        yes, no = np.flatnonzero(p > sure), np.flatnonzero(p < 0.02)
        if not len(yes):
            break
        # keep the mix of the first labels, or the many normal days drown everything
        no = np.random.default_rng(seed).choice(no, min(len(no), int(len(yes) * (1 - share) / share)), replace=False)
        x_now, y_now = np.vstack([x_now, left[yes], left[no]]), np.concatenate([y_now, np.ones(len(yes)), np.zeros(len(no))])
        left = np.delete(left, np.concatenate([yes, no]), 0)
    return forest(seed).fit(x_now, y_now)


def reliable_normals(x, y, pool, leave_out=0.02, seed=0):
    first = forest(seed).fit(x, y)
    p = first.predict_proba(pool)[:, 1]
    normal = pool[p <= np.quantile(p, 1 - leave_out)]
    return forest(seed).fit(np.vstack([x, normal]), np.concatenate([y, np.zeros(len(normal))]))


def forest(seed):
    return RandomForestClassifier(120, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1)


def judge(value, tests, per_week=1.0):
    """value: one array (days x machines) per test hospital, higher is more suspicious.
    The alarm limit is set so that a hospital gets this many false alarms a week."""
    flat, truth = np.concatenate([v.ravel() for v in value]), np.concatenate([y.ravel() > 0 for _, y in tests])
    weeks = sum(len(y) for _, y in tests) / 7
    normal = np.sort(flat[~truth])[::-1]
    limit = normal[int(per_week * weeks)]
    caught, days_until, lost = 0, [], []
    for v, (_, y) in zip(value, tests):
        d, h = np.nonzero(y)
        if not len(d):
            continue
        hit = np.flatnonzero(v[d, h] > limit)
        total = y.sum()
        if len(hit):
            caught += 1
            first = d[hit[0]]
            days_until.append(int(first - d[0]))
            lost.append(float(y[: first + 1].sum() / total))
        else:
            lost.append(1.0)
    return dict(average_precision=float(average_precision_score(truth, flat)), theft_days_found=float((flat[truth] > limit).mean()),
                thefts=len(lost), thefts_found=caught, median_days_until_alarm=float(np.median(days_until)) if days_until else None,
                data_gone_before_alarm=float(np.mean(lost)))


def one_draw(args):
    seed, n_theft, n_normal, x, y, tests = args
    rng = np.random.default_rng(seed)
    bad, good = np.flatnonzero(y), np.flatnonzero(~y)
    pick = np.concatenate([rng.choice(bad, n_theft, replace=False), rng.choice(good, n_normal, replace=False)])
    rest = np.setdiff1d(rng.choice(len(x), 20_000, replace=False), pick)
    known, label, pool = x[pick], y[pick].astype(float), x[rest]
    use = lambda m, c: judge([m.predict_proba(t.reshape(-1, t.shape[-1])[:, c])[:, 1].reshape(t.shape[:2]) for t, _ in tests], tests)
    every, plain = list(range(len(NAMES))), [NAMES.index("new_place"), NAMES.index("size")]
    return {"few labels only": use(forest(seed).fit(known, label), every),
            "few labels + self-training": use(self_training(known, label, pool, seed=seed), every),
            "few labels + reliable normals": use(reliable_normals(known, label, pool, seed=seed), every),
            "few labels, no time series": use(forest(seed).fit(known[:, plain], label), plain)}


def run(n=48, draws=10, first_seed=6000, days=120, n_theft=12, n_normal=150):
    with cf.ProcessPoolExecutor(6) as pool:
        worlds = list(pool.map(machine_days, [(first_seed + i, days) for i in range(n)], chunksize=2))
        train, tests = worlds[: n // 2], worlds[n // 2:]
        x, y = np.concatenate([t.reshape(-1, t.shape[-1]) for t, _ in train]), np.concatenate([v.ravel() > 0 for _, v in train])
        results = list(pool.map(one_draw, [(s, n_theft, n_normal, x, y, tests) for s in range(draws)]))
        fewer = list(pool.map(one_draw, [(s, n_theft // 3, n_normal // 3, x, y, tests) for s in range(draws)]))
    mean = lambda rows: {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in rows[0]}
    spread = lambda rows: [float(np.quantile([r["average_precision"] for r in rows], q)) for q in (0.1, 0.9)]
    everything = RandomForestClassifier(120, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=6).fit(x, y)
    full = [everything.predict_proba(t.reshape(-1, t.shape[-1]))[:, 1].reshape(t.shape[:2]) for t, _ in tests]
    pickcol = lambda i: [t[:, :, i] for t, _ in tests]
    names = ["few labels only", "few labels + self-training", "few labels + reliable normals"]
    return dict(hospitals=dict(train=len(train), test=len(tests)), labels=dict(theft=n_theft, normal=n_normal), draws=draws,
                theft_days=int(sum((v > 0).sum() for _, v in tests)), machine_days=int(sum(v.size for _, v in tests)),
                methods={"bytes sent, fixed limit": judge(pickcol(4), tests),
                         "time series only": judge(pickcol(1), tests),
                         **{k: dict(mean([r[k] for r in results]), range=spread([r[k] for r in results])) for k in results[0]},
                         "every day labelled (not realistic)": judge(full, tests)},
                with_a_third_of_the_labels={k: mean([r[k] for r in fewer])["average_precision"] for k in names},
                better_than_few_labels_in={k: int(sum(r[k]["average_precision"] > r["few labels only"]["average_precision"] for r in results))
                                           for k in results[0] if "+" in k})
