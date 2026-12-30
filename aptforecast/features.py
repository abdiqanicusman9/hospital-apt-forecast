"""Turns the logs into numbers per day that a model can learn from.

Everything for a day uses only that day and earlier ones.
"""
import numpy as np
import pandas as pd

from .simulate import ADMIN_PORTS, DEPARTMENTS, DEPT_OF, HOSTS, ID, N_PC, OUTSIDE

WARM_UP = 14            # days needed before "usual" means anything


def grid(rows, cols, values, shape):
    out = np.zeros(shape)
    np.add.at(out, (rows, cols), values)
    return out


def usual(table, days=14):
    """Mean of the days before, not counting today."""
    total = np.vstack([np.zeros((1, table.shape[1])), np.cumsum(table, 0)])
    at = np.arange(len(table))
    start = np.maximum(at - days, 0)
    return (total[at] - total[start]) / np.maximum(at - start, 1)[:, None]


def fan_out_ratio(world):
    """How many different computers a machine reached through administration
    ports today, compared with its own usual number. One value per day and machine."""
    f = world.flows
    f = f[f.port.isin(ADMIN_PORTS) & (f.dst < OUTSIDE)]
    pairs = f[["day", "src", "dst"]].drop_duplicates()
    count = grid(pairs.day, pairs.src, 1, (world.days, len(HOSTS)))
    return (count + 1) / (usual(count) + 1), count


def cross_department(world, days=14):
    """How far a person has strayed from their own work: for each system they used for
    the first time, the share of their department that doesn't use it either, added up
    over two weeks. One value per day and person.

    The first version looked at one day only and was no better than a coin (AUC 0.51).
    A nurse helping out elsewhere opens one new system. A stolen account opens several,
    but not on the same day.
    """
    l = world.logins[world.logins.ok]
    dept = pd.Categorical(world.users.department, DEPARTMENTS).codes
    size = np.bincount(dept, minlength=len(DEPARTMENTS))
    first = l.groupby(["user", "resource"], sort=False).day.min().reset_index()
    first["dept"] = dept[first.user]
    first = first.sort_values("day")
    # how many colleagues had used the system on an earlier day
    before = first.groupby(["dept", "resource"]).day.rank(method="min") - 1
    rare = 1 - before / size[first.dept]
    rare = np.where(rare > 0.5, rare, 0)
    table = grid(first.day, first.user, rare, (world.days, len(world.users)))
    total = np.cumsum(np.vstack([np.zeros((1, table.shape[1])), table]), 0)
    at = np.arange(world.days)
    return total[at + 1] - total[np.maximum(at + 1 - days, 0)]


def beacons(world):
    """For each day, how regular the most regular young connection to the internet is
    (1 = like a clock), and how many regular ones there are."""
    f = world.flows
    f = f[f.dst >= OUTSIDE][["day", "src", "dst", "t"]].sort_values(["src", "dst", "t"])
    pair = f.src.to_numpy() * 100_000 + f.dst.to_numpy()
    born = f.groupby(["src", "dst"]).day.transform("min").to_numpy()
    same = (np.diff(pair, prepend=-1) == 0) & (np.diff(f.day.to_numpy(), prepend=-1) == 0)
    g = pd.DataFrame(dict(day=f.day.to_numpy(), pair=pair, age=f.day.to_numpy() - born, gap=np.diff(f.t.to_numpy(), prepend=0)))[same]
    g = g.groupby(["day", "pair"]).agg(n=("gap", "size"), mean=("gap", "mean"), std=("gap", "std"), age=("age", "first")).reset_index()
    g = g[g.n >= 5]
    score = 1 / (1 + g["std"] / g["mean"])
    best = np.zeros(world.days)
    young = g.age < 30
    np.maximum.at(best, g.day[young].to_numpy(), score[young].to_numpy())
    many = np.bincount(g.day[score > 0.7], minlength=world.days)
    return best, many


def outgoing(world):
    """Bytes sent to the internet, per hour and machine."""
    f = world.flows[world.flows.dst >= OUTSIDE]
    return grid((f.t // 3600).astype(int), f.src, f.bytes, (world.days * 24, len(HOSTS)))


def daily(world):
    """One row per day for the whole hospital."""
    D, H = world.days, len(HOSTS)
    f, l, a = world.flows, world.logins, world.alerts
    ratio, count = fan_out_ratio(world)
    novelty = cross_department(world)[:, (world.users.department != "IT").to_numpy()]
    clock, regular = beacons(world)
    top = lambda t: np.sort(t, 1)[:, ::-1]
    x = {}
    # the weekly scan sits in the IT department, so the rest is counted without it
    rest = [h for h in range(H) if DEPT_OF[h] != 6 or h >= N_PC]
    x["fan_ratio"] = top(ratio[:, rest])[:, 0]
    x["fan_ratio_2nd"] = top(ratio[:, rest])[:, 1]
    x["fan_count"] = count[:, rest].sum(1)
    x["cross_dept"] = top(novelty)[:, 0]
    x["cross_dept_2nd"] = top(novelty)[:, 1]
    x["beacon"], x["beacons"] = clock, regular

    out = np.log1p(outgoing(world).reshape(D, 24, H).sum(1))
    x["out_jump"] = top((out - usual(out))[:, rest])[:, 0]
    pc = [h for h in range(N_PC)] + [ID["FILES"]]
    x["out_jump_pc"] = top((out - usual(out))[:, pc])[:, 0]
    x["out_max_pc"] = out[:, pc].max(1)

    db = f[(f.dst == ID["EHR-DB"]) | (f.port == 1433)]
    db = db[~db.src.isin([ID["PORTAL"], ID["EHR-APP"], ID["BACKUP"]]) & (db.port == 1433)]
    x["db_bytes_new"] = np.log1p(grid(db.day, db.src, db.bytes, (D, H)).max(1))
    ad = f[(f.dst == ID["AD"]) & f.port.isin(ADMIN_PORTS)]
    ad = ad[DEPT_OF[ad.src] != 6]
    x["ad_admin"] = np.bincount(ad.day, minlength=D)

    fail = grid(l.day[~l.ok], l.user[~l.ok], 1, (D, len(world.users)))
    x["fails_top"], x["fails_2nd"] = top(fail)[:, 0], top(fail)[:, 1]
    hour = (l.t // 3600 % 24).astype(int)
    day_people = ~world.users.night.to_numpy()[l.user]
    odd = l[((hour >= 22) | (hour < 5)).to_numpy() & day_people]
    x["night_top"] = grid(odd.day, odd.user, 1, (D, len(world.users))).max(1)
    server = l[(l.resource >= N_PC) & (DEPT_OF[l.user // 2] != 6)]
    own = l[(l.resource == ID["EHR-DB"]) & (DEPT_OF[l.user // 2] != 6)]
    x["db_logins"] = np.bincount(own.day, minlength=D)
    x["server_logins"] = np.bincount(server.day, minlength=D)

    for kind in ("script", "login_failures", "new_service"):
        x["alert_" + kind] = np.bincount(a.day[(a.kind == kind) & (a.severity != "low")], minlength=D)
    return pd.DataFrame(x, index=pd.RangeIndex(D, name="day"))


def with_history(x):
    """Adds the last week and the last three weeks, because an attack is slow."""
    parts = [x, x.rolling(7, min_periods=1).mean().add_suffix("_week"), x.rolling(7, min_periods=1).max().add_suffix("_week_max"),
             x.rolling(21, min_periods=1).max().add_suffix("_3weeks_max")]
    return pd.concat(parts, axis=1)
