import dataclasses
import pathlib
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from aptforecast import exfil, forecast, privacy, respond, stream
from aptforecast.features import cross_department, daily, fan_out_ratio, with_history
from aptforecast.simulate import HOSTS, ID, STAGES, readable, simulate


@pytest.fixture(scope="module")
def world():
    return simulate(11, 90)


def test_same_seed_same_hospital(world):
    again = simulate(11, 90)
    pd.testing.assert_frame_equal(world.flows, again.flows)
    pd.testing.assert_frame_equal(world.logins, again.logins)


def test_quiet_hospital_has_no_attacker():
    w = simulate(12, 60, attack=False)
    assert not w.bad_flows.any() and (w.truth.stage == 0).all() and not w.notes


def test_theft_only_on_theft_days(world):
    stolen = world.flows[world.bad_flows & (world.flows.dst == world.notes["drop"]).to_numpy()]
    assert set(stolen.day) <= set(world.truth.day[world.truth.stage == 5])


def test_attack_is_a_tiny_part(world):
    assert 0 < world.bad_flows.mean() < 0.05


def test_readable_logs_have_the_fields_of_real_ones(world):
    r = readable(world)
    assert {"src_ip", "dst_ip", "dst_port", "protocol", "bytes", "packets", "seconds", "time"} <= set(r["flows"])
    assert {"user", "time", "department", "result", "resource"} <= set(r["logins"])
    assert {"time", "severity", "process", "anomaly"} <= set(r["alerts"])
    outside = r["flows"].dst_ip[~r["flows"].dst_ip.str.startswith("10.")]
    assert outside.str.match(r"(192\.0\.2|198\.51\.100|203\.0\.113)\.").all()      # documentation addresses only


def test_features_cannot_see_the_future(world):
    """Cut the logs off after day 60: the features of the first 60 days must stay the same."""
    cut = dataclasses.replace(world, days=60, flows=world.flows[world.flows.day < 60].reset_index(drop=True),
                              logins=world.logins[world.logins.day < 60].reset_index(drop=True),
                              alerts=world.alerts[world.alerts.day < 60].reset_index(drop=True),
                              bad_flows=world.bad_flows[(world.flows.day < 60).to_numpy()])
    full, part = with_history(daily(world))[:60], with_history(daily(cut))
    np.testing.assert_allclose(full.to_numpy(), part.to_numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cross_department(world)[:60], cross_department(cut))
    np.testing.assert_allclose(fan_out_ratio(world)[0][:60], fan_out_ratio(cut)[0])
    series = np.random.default_rng(0).normal(size=(80, 5))
    np.testing.assert_allclose(exfil.running_sum(exfil.surprise(series))[:50], exfil.running_sum(exfil.surprise(series[:50])))


def test_chain_gives_odds():
    worlds = [forecast.prepare((s, True, 70)) for s in range(20, 26)]
    p = forecast.Chain(0.3).fit(worlds[:4]).predict(worlds[5])
    assert p.shape == (70, len(STAGES)) and np.allclose(p.sum(1), 1) and (p >= 0).all()


def test_running_sum_notices_small_steady_theft():
    z = np.full((40, 1), 0.0)
    z[20:] = 1.4                        # never remarkable on any single day
    assert exfil.running_sum(z)[19, 0] == 0 and exfil.running_sum(z)[30, 0] > 3


@pytest.mark.parametrize("seed", range(8))
def test_plan_is_as_good_as_trying_everything(seed):
    rng = np.random.default_rng(seed)
    n = 6
    risk, damage, care = rng.random(n), rng.uniform(20, 400, n), rng.uniform(0.2, 6, n)
    group, hours = rng.integers(0, 2, n), float(rng.integers(2, 12))
    best = respond.plan(risk, damage, care, group, hours, 1)
    assert respond.allowed(best, group, hours, 1)
    value = respond.costs(risk, damage, care)[np.arange(n), best].sum()
    assert value == pytest.approx(respond.brute_force(risk, damage, care, group, hours, 1))


def test_cut_separates_and_is_cheapest():
    g = nx.DiGraph()
    for a, b, c in [(0, 1, 5), (0, 2, 9), (1, 3, 4), (2, 3, 2), (1, 2, 1)]:
        g.add_edge(a, b, capacity=c)
    value, edges = respond.cut(g, [0], 3)
    assert value == 6 and set(edges) == {(1, 3), (2, 3)}


@pytest.mark.parametrize("n", [10, 200, 5_000, 80_000])
def test_small_counter_is_close(n):
    c = stream.Distinct()
    for i in range(n):
        c.add(i)
        c.add(i)                        # seeing it twice must not matter
    assert c.count() == pytest.approx(n, rel=0.2)


def test_pseudonyms(world):
    t = world.logins.head(500)
    a, b = privacy.hide(t, b"key one"), privacy.hide(t, b"key two")
    assert a.user.nunique() == t.user.nunique() and not set(a.user) & set(b.user)
    assert privacy.hide(t, b"key one").user.equals(a.user)


def test_every_machine_has_a_name():
    assert len(set(HOSTS)) == len(HOSTS) and "EHR-DB" in ID
