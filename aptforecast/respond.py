"""Decides what to do with each machine, and which connections to cut.

Two optimisation problems:

* plan    an integer programme. For every machine: leave it, patch it, isolate it or
          reinstall it, so that expected harm plus lost care is smallest, within the
          hours the team has and without closing a whole department
* cut     a minimum cut. Which connections to block so that no infected machine can
          reach the patient database, while as little normal traffic as possible stops
"""
import itertools

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .simulate import DEPARTMENTS, DEPT_OF, HOSTS, ID, N_PC, OUTSIDE

#            staff hours, hours offline, share of the danger that is gone
ACTIONS = {"leave": (0, 0, 0.0), "patch": (1.0, 0.5, 0.45), "isolate": (0.5, 24, 0.9), "reinstall": (4.0, 5, 0.97)}
A = np.array(list(ACTIONS.values()))
NAMES = list(ACTIONS)


def costs(risk, damage, care):
    """Expected harm that stays, plus care that is lost, for every machine and action."""
    return risk[:, None] * damage[:, None] * (1 - A[:, 2]) + care[:, None] * A[:, 1]


def offline(action):
    return A[action, 1] >= 5


def plan(risk, damage, care, group, hours, max_offline=2):
    """Best action per machine. group: department or server cluster; at most
    max_offline machines of one group may be offline for hours at the same time."""
    n, k = len(risk), len(A)
    c = costs(risk, damage, care).ravel()
    one = np.kron(np.eye(n), np.ones(k))
    time = np.tile(A[:, 0], n)
    rows, low, high = [one, time[None]], [np.ones(n), [0]], [np.ones(n), [hours]]
    away = (A[:, 1] >= 5).astype(float)
    for g in np.unique(group):
        rows.append(np.kron((group == g).astype(float), away)[None])
        low.append([0])
        high.append([max_offline])
    res = milp(c, constraints=LinearConstraint(np.vstack(rows), np.concatenate(low), np.concatenate(high)),
               integrality=np.ones(n * k), bounds=Bounds(0, 1))
    return res.x.reshape(n, k).argmax(1)


def allowed(action, group, hours, max_offline=2):
    return A[action, 0].sum() <= hours + 1e-9 and all(offline(action[group == g]).sum() <= max_offline for g in np.unique(group))


def by_risk(risk, damage, care, group, hours, first, max_offline=2):
    """What a tired human does: go down the list by risk, same action each time."""
    action = np.zeros(len(risk), int)
    for h in np.argsort(-risk):
        if risk[h] < 0.3:
            break
        trial = action.copy()
        trial[h] = first
        if allowed(trial, group, hours, max_offline):
            action = trial
    return action


def brute_force(risk, damage, care, group, hours, max_offline=2):
    c, best = costs(risk, damage, care), None
    for combo in itertools.product(range(len(A)), repeat=len(risk)):
        a = np.array(combo)
        if allowed(a, group, hours, max_offline):
            value = c[np.arange(len(a)), a].sum()
            if best is None or value < best:
                best = value
    return best


def incident(rng, n_infected=None):
    """A made-up incident: how sure we are about each machine, what it could cost."""
    H = len(HOSTS)
    risk = rng.beta(0.6, 9, H)
    infected = rng.choice(H, n_infected or int(rng.integers(3, 12)), replace=False)
    risk[infected] = rng.beta(5, 2, len(infected))
    damage = np.where(np.arange(H) < N_PC, 40, 400) * rng.uniform(0.6, 1.4, H)
    damage[ID["EHR-DB"]] = 1500
    care = np.where(np.arange(H) < N_PC, 0.4, 6) * rng.uniform(0.5, 1.5, H)
    for d, weight in (("Emergency", 4), ("Wards", 2), ("Radiology", 2)):
        care[np.flatnonzero(DEPT_OF[:N_PC] == DEPARTMENTS.index(d))] *= weight
    group = np.where(np.arange(H) < N_PC, DEPT_OF, 100)
    return risk, damage, care, group, infected


def cut(graph, infected, target):
    """Cheapest set of connections to block. Returns (traffic lost, connections)."""
    g = graph.copy()
    for h in infected:
        g.add_edge("attacker", h)                 # no capacity means unlimited
    value, (near, far) = nx.minimum_cut(g, "attacker", target)
    return value, [(a, b) for a, b in g.edges if a in near and b in far]


def traffic_graph(world, days=28):
    f = world.flows
    f = f[(f.day < days) & (f.dst < OUTSIDE)]
    g = nx.DiGraph()
    for (a, b), n in f.groupby(["src", "dst"]).size().items():
        g.add_edge(int(a), int(b), capacity=n / days)
    return g


def run(incidents=200, seed=70):
    from .simulate import simulate
    rng = np.random.default_rng(seed)
    hours = 16
    total = {"do nothing": [], "isolate by risk": [], "reinstall by risk": [], "optimised plan": []}
    used = np.zeros(len(A))
    for _ in range(incidents):
        risk, damage, care, group, _ = incident(rng)
        c = costs(risk, damage, care)
        value = lambda a: c[np.arange(len(a)), a].sum()
        best = plan(risk, damage, care, group, hours)
        assert allowed(best, group, hours)
        used += np.bincount(best, minlength=len(A))
        total["do nothing"].append(value(np.zeros(len(risk), int)))
        total["isolate by risk"].append(value(by_risk(risk, damage, care, group, hours, 2)))
        total["reinstall by risk"].append(value(by_risk(risk, damage, care, group, hours, 3)))
        total["optimised plan"].append(value(best))
    worst = np.array(total["do nothing"])
    out = dict(incidents=incidents, staff_hours=hours,
               harm_left={k: round(float(np.mean(np.array(v) / worst)), 3) for k, v in total.items()},
               optimised_never_worse=bool(all(o <= min(a, b) + 1e-6 for o, a, b in zip(total["optimised plan"], total["isolate by risk"], total["reinstall by risk"]))),
               actions_per_incident={n: round(float(u / incidents), 1) for n, u in zip(NAMES, used)})

    g = traffic_graph(simulate(4300, 28, attack=False))
    everything = sum(d["capacity"] for *_, d in g.edges(data=True))
    lost = {"unplug the database": [], "unplug the infected machines": [], "minimum cut": []}
    blocked = []
    db = ID["EHR-DB"]
    for _ in range(incidents):
        infected = [int(h) for h in rng.choice([h for h in g.nodes if h != db], int(rng.integers(2, 8)), replace=False)]
        value, edges = cut(g, infected, db)
        check = g.copy()
        check.remove_edges_from(edges)
        assert not any(nx.has_path(check, h, db) for h in infected)
        lost["minimum cut"].append(value)
        blocked.append(len(edges))
        lost["unplug the database"].append(sum(d["capacity"] for *_, d in g.in_edges(db, data=True)))
        lost["unplug the infected machines"].append(sum(d["capacity"] for *_, d in g.out_edges(infected, data=True))
                                                    + sum(d["capacity"] for a, _, d in g.in_edges(infected, data=True) if a not in infected))
    out["cut"] = dict(incidents=incidents, connections_a_day=round(everything), blocked=float(np.mean(blocked)),
                      share_of_traffic_lost={k: round(float(np.mean(v) / everything), 4) for k, v in lost.items()})
    return out
