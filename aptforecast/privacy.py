"""Two promises to the staff, checked with numbers.

1. The analyst sees made-up names. Who is behind one can only be found with a key that
   somebody else keeps, for example the data protection officer.
2. People on night shift are not suspicious because they work at night.
"""
import concurrent.futures as cf
import hashlib
import hmac

import numpy as np

from .features import cross_department
from .simulate import simulate


def pseudonym(name, key):
    return "p-" + hmac.new(key, str(name).encode(), hashlib.sha256).hexdigest()[:12]


def hide(table, key, columns=("user",)):
    out = table.copy()
    for c in columns:
        out[c] = out[c].map({v: pseudonym(v, key) for v in out[c].unique()})
    return out


def night_flags(world, warm_up=28, limit=3):
    """People flagged after the warm-up by two rules: a fixed one (three logins between
    22:00 and 05:00 in a day) and one that knows the person's own habits."""
    l, n = world.logins, len(world.users)
    hour = (l.t // 3600 % 24).to_numpy().astype(int)
    late = (hour >= 22) | (hour < 5)
    past = (l.day < warm_up).to_numpy()
    habit = np.bincount(l.user[past], late[past], n) / np.maximum(np.bincount(l.user[past], minlength=n), 1)
    count = np.zeros((world.days, n))
    np.add.at(count, (l.day[late], l.user[late]), 1)
    logins = np.zeros((world.days, n))
    np.add.at(logins, (l.day, l.user), 1)
    fixed = count[warm_up:] >= limit
    expected = habit * logins[warm_up:]
    own = (count[warm_up:] >= limit) & (count[warm_up:] > expected + 2.5 * np.sqrt(expected + 0.5))
    return fixed.any(0), own.any(0)


def stray_flags(world, warm_up=28, limit=1.8):
    """People who used about two or more systems foreign to their department within two
    weeks. Doesn't look at the clock at all."""
    return (cross_department(world)[warm_up:] > limit).any(0)


def stolen(seed):
    """One attacked hospital: was the stolen account flagged, by each rule?"""
    w = simulate(seed, 120)
    fixed, own = night_flags(w)
    v = w.notes["victim"]
    return bool(w.users.night[v]), bool(fixed[v]), bool(own[v]), bool(stray_flags(w)[v])


def run(seeds=range(9000, 9010), days=90, attacked=range(9100, 9220)):
    night, fixed, own, stray = [], [], [], []
    for s in seeds:
        w = simulate(s, days, attack=False)
        a, b = night_flags(w)
        night.append(w.users.night.to_numpy())
        fixed.append(a)
        own.append(b)
        stray.append(stray_flags(w))
    night, fixed, own, stray = map(np.concatenate, (night, fixed, own, stray))
    # people in IT use every system, that is their job
    office = np.tile((w.users.department != "IT").to_numpy(), len(seeds))
    share = lambda flags, who: round(float(flags[who].mean()), 3)
    with cf.ProcessPoolExecutor(6) as pool:
        s_night, s_fixed, s_own, s_stray = map(np.array, zip(*pool.map(stolen, attacked, chunksize=5)))
    # the same work can be done on made-up names
    w = simulate(9000, 60)
    key = b"a key for this test only"
    hidden = hide(w.logins, key)
    novelty = lambda t: t[t.ok].groupby("user").resource.nunique().sort_values().to_list()
    return dict(people=len(night), night_shift=int(night.sum()),
                flagged_in_two_months={"fixed rule": dict(night=share(fixed, night), day=share(fixed, ~night)),
                                       "own habits": dict(night=share(own, night), day=share(own, ~night)),
                                       "foreign systems": dict(night=share(stray, night & office), day=share(stray, ~night & office))},
                stolen_accounts=dict(night=int(s_night.sum()), day=int((~s_night).sum())),
                stolen_accounts_flagged={"fixed rule": dict(night=share(s_fixed, s_night), day=share(s_fixed, ~s_night)),
                                         "own habits": dict(night=share(s_own, s_night), day=share(s_own, ~s_night)),
                                         "foreign systems": dict(night=share(s_stray, s_night), day=share(s_stray, ~s_night))},
                same_result_on_hidden_names=novelty(w.logins) == novelty(hidden),
                names_left_in_table=bool(set(hidden.user) & set(map(str, w.logins.user))))
