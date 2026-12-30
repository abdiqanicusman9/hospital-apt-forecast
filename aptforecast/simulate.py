"""Makes the logs of a hospital, with or without an attacker in it.

A "world" is one hospital over some months: network flows, logins and alerts,
plus the truth (what the attacker did on which day), which the detectors never see.

The normal part is noisy on purpose. There are nightly backups, a weekly
vulnerability scan, updates that call home on the minute, nurses who help out in
other departments, night shifts and forgotten passwords. Each of them looks a
little like one step of an attack.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEPARTMENTS = ["Emergency", "Radiology", "Pharmacy", "Laboratory", "Billing", "Wards", "IT"]
SERVERS = ["PORTAL", "EHR-APP", "EHR-DB", "PACS", "LAB-SYS", "PHARMA-SYS", "BILL-SYS", "FILES", "AD", "BACKUP"]
HOME = {"Emergency": "EHR-APP", "Radiology": "PACS", "Pharmacy": "PHARMA-SYS", "Laboratory": "LAB-SYS",
        "Billing": "BILL-SYS", "Wards": "EHR-APP", "IT": "AD"}
STAGES = ["none", "foothold", "privilege", "lateral", "collection", "exfiltration"]
PER_DEPARTMENT = 6
ADMIN_PORTS = (445, 3389, 5985)
START = pd.Timestamp("2025-01-06")      # a Monday
# how busy each hour of the day is
DAY_SHAPE = np.array([.25, .2, .2, .2, .2, .3, .5, .9, 1.4, 1.6, 1.6, 1.5, 1.3, 1.5, 1.6, 1.5, 1.3, 1.0, .8, .7, .6, .5, .4, .3])


@dataclass
class World:
    flows: pd.DataFrame
    logins: pd.DataFrame
    alerts: pd.DataFrame
    truth: pd.DataFrame                 # day, stage
    bad_flows: np.ndarray               # which flows belong to the attacker
    users: pd.DataFrame
    days: int
    notes: dict = field(default_factory=dict)


def hosts():
    names = [f"{d[:3].upper()}-PC{i + 1}" for d in DEPARTMENTS for i in range(PER_DEPARTMENT)]
    return names + SERVERS


HOSTS = hosts()
ID = {h: i for i, h in enumerate(HOSTS)}
N_PC = len(DEPARTMENTS) * PER_DEPARTMENT
OUTSIDE = 1000                          # addresses from here on are on the internet
DEPT_OF = np.array([i // PER_DEPARTMENT for i in range(N_PC)] + [6] * len(SERVERS))


def address(i):
    """Made-up addresses. The ones outside come from ranges reserved for documentation."""
    if i < OUTSIDE:
        return f"10.20.{DEPT_OF[i] + 1 if i < N_PC else 100}.{i % 200 + 10}"
    return f"{['192.0.2', '198.51.100', '203.0.113'][i % 3]}.{i % 254 + 1}"


def times(rng, n, days, shape):
    """n moments spread over the days, following the shape of a working day."""
    day = rng.integers(0, days, n)
    weekend = (day % 7) >= 5
    move = weekend & (rng.random(n) < 0.45)     # quieter weekends
    day[move] = np.minimum(day[move] - day[move] % 7 + rng.integers(0, 5, move.sum()), days - 1)
    hour = rng.choice(24, n, p=shape / shape.sum())
    return day * 86400 + hour * 3600 + rng.integers(0, 3600, n)


def campaign(rng, days):
    """The attacker's plan: one stage per day. What comes next depends on what
    the attacker has reached so far, so it isn't the same story every time."""
    stage = np.zeros(days, int)
    admin = reached = False
    day, now = int(rng.integers(20, max(21, days // 2))), 1
    first = day
    while day < days:
        length = {1: 6, 2: 5, 3: 9, 4: 7, 5: 12}[now]
        stay = max(2, int(rng.gamma(3, length / 3)))
        quiet = 0 if now == 5 else int(rng.random() < 0.3) * int(rng.integers(2, 9))
        stage[day:day + stay + quiet] = now
        day += stay + quiet
        admin |= now == 2
        reached |= now == 3 and rng.random() < (0.75 if admin else 0.35)
        if now == 5:
            now = 4 if rng.random() < 0.35 else 5
            if now == 5 and rng.random() < 0.5:
                break
        elif now == 4:
            now = 5 if rng.random() < 0.8 else 3
        elif admin and reached:
            now = 4 if rng.random() < 0.85 else 3
        elif admin:
            now = 3 if rng.random() < 0.9 else 4
        else:
            now = 2 if rng.random() < 0.7 else 3
            if now == 3 and reached and rng.random() < 0.3:
                now = 4
    return stage, first


def simulate(seed, days=120, attack=True):
    rng = np.random.default_rng(seed)
    flows, logins, alerts = [], [], []

    def flow(t, src, dst, port, size, packets=None, seconds=None, bad=False, udp=False):
        n = len(t)
        size = np.maximum(np.broadcast_to(size, n).astype(float), 60)
        packets = np.maximum(size / 900, 1) if packets is None else packets
        seconds = rng.exponential(8, n) if seconds is None else seconds
        flows.append(pd.DataFrame(dict(
            t=np.asarray(t, float), src=np.broadcast_to(src, n), dst=np.broadcast_to(dst, n),
            port=np.broadcast_to(port, n), proto=np.where(udp, 17, 6), bytes=size.astype(np.int64),
            packets=np.broadcast_to(packets, n).astype(np.int64), seconds=np.round(np.broadcast_to(seconds, n), 2),
            bad=bad)))

    def login(t, user, resource, ok, bad=False):
        n = len(t)
        logins.append(pd.DataFrame(dict(t=np.asarray(t, float), user=np.broadcast_to(user, n),
                                        resource=np.broadcast_to(resource, n), ok=np.broadcast_to(ok, n), bad=bad)))

    def alert(t, host, severity, process, kind):
        n = len(t)
        alerts.append(pd.DataFrame(dict(t=np.asarray(t, float), host=np.broadcast_to(host, n),
                                        severity=np.broadcast_to(severity, n), process=np.broadcast_to(process, n),
                                        kind=np.broadcast_to(kind, n))))

    # ---- people: two per computer, one in five works nights
    n_users = N_PC * 2
    night = rng.random(n_users) < 0.2
    users = pd.DataFrame(dict(user=np.arange(n_users), pc=np.arange(n_users) // 2, night=night,
                              department=[DEPARTMENTS[DEPT_OF[i // 2]] for i in range(n_users)]))
    home = np.array([ID[HOME[DEPARTMENTS[DEPT_OF[i]]]] for i in range(N_PC)])
    shared = np.array([ID["EHR-APP"], ID["FILES"], ID["AD"]])

    # ---- normal traffic
    busy = rng.gamma(6, 1 / 6, N_PC)                      # some computers do much more than others
    n = days * N_PC * 14
    src = rng.choice(N_PC, n, p=busy / busy.sum())
    dst = np.where(rng.random(n) < 0.55, home[src], shared[rng.integers(0, 3, n)])
    flow(times(rng, n, days, DAY_SHAPE), src, dst, np.where(dst == ID["FILES"], 445, 443), rng.lognormal(9.5, 1.3, n))
    n = days * N_PC * 7
    src = rng.choice(N_PC, n, p=busy / busy.sum())
    flow(times(rng, n, days, DAY_SHAPE), src, OUTSIDE + (rng.pareto(1.1, n) * 12).astype(int) % 700, 443, rng.lognormal(9.2, 1.5, n))
    # the portal and the applications ask the database
    n = days * 60
    flow(times(rng, n, days, DAY_SHAPE), rng.choice([ID["PORTAL"], ID["EHR-APP"]], n), ID["EHR-DB"], 1433, rng.lognormal(11, 1, n))
    # radiology sends pictures to a partner, sometimes a lot of them
    n = rng.poisson(1.2 * days)
    flow(times(rng, n, days, DAY_SHAPE), ID["PACS"], OUTSIDE + 801, 443, rng.lognormal(18.2, 0.9, n))
    # backups: every night inside, on Sundays also to a provider outside
    for d in range(days):
        flow(d * 86400 + 3600 + rng.integers(0, 5400, len(SERVERS) - 1), np.arange(N_PC, N_PC + len(SERVERS) - 1), ID["BACKUP"], 445,
             rng.lognormal(21, 0.4, len(SERVERS) - 1))
        if d % 7 == 6:
            flow([d * 86400 + 4 * 3600 + rng.integers(0, 3600)], ID["BACKUP"], OUTSIDE + 800, 443, rng.lognormal(22.5, 0.3, 1))
    # updates that call home on the minute, from a third of the computers and most servers
    for pc in [*rng.choice(N_PC, N_PC // 3, replace=False), *(N_PC + np.flatnonzero(rng.random(len(SERVERS)) < 0.7))]:
        begin, gap = rng.integers(0, days * 86400 // 2), rng.choice([3600, 7200, 14400])
        t = np.arange(begin, days * 86400, gap)
        flow(t + rng.normal(0, 20, len(t)), pc, OUTSIDE + 810 + pc % 5, 443, rng.normal(900, 60, len(t)))
    # IT: weekly scan of everything, and daily work on other computers
    it = np.arange(N_PC - PER_DEPARTMENT, N_PC)
    for d in range(int(rng.integers(0, 7)), days, 7):
        everyone = np.delete(np.arange(len(HOSTS)), it[0])
        for port in ADMIN_PORTS:
            flow(d * 86400 + 20 * 3600 + rng.integers(0, 3600, len(everyone)), it[0], everyone, port, rng.normal(400, 60, len(everyone)))
    n = days * 9
    flow(times(rng, n, days, DAY_SHAPE), rng.choice(it, n), rng.integers(0, len(HOSTS), n), rng.choice(ADMIN_PORTS, n), rng.lognormal(10, 1.2, n))
    # reports: a few people query the patient database directly, and new ones start doing so
    writers = rng.choice(N_PC - PER_DEPARTMENT, 4, replace=False)
    for i, pc in enumerate(writers):
        busy_days = np.flatnonzero(rng.random(days) < 0.2)
        busy_days = busy_days[busy_days >= (0 if i < 2 else rng.integers(0, days))]
        for d in busy_days:
            k = int(rng.integers(1, 5))
            t = d * 86400 + rng.integers(8, 19, k) * 3600 + rng.integers(0, 3600, k)
            flow(t, pc, ID["EHR-DB"], 1433, rng.lognormal(14.8, 1.3, k))
            login(t[:2], pc * 2, ID["EHR-DB"], True)
    # gateways for medical devices look after a fixed group of computers all day
    for pc in rng.choice(N_PC - PER_DEPARTMENT, 4, replace=False):
        group = rng.choice(N_PC, int(rng.integers(4, 10)), replace=False)
        n = days * len(group) * 2
        flow(times(rng, n, days, np.ones(24)), pc, rng.choice(group, n), rng.choice(ADMIN_PORTS), rng.lognormal(7.5, 0.6, n))
    # people outside IT who look after a program on a server themselves
    n = days
    flow(times(rng, n, days, DAY_SHAPE), rng.integers(0, N_PC, n), rng.integers(N_PC, len(HOSTS), n), 3389, rng.lognormal(10, 1, n))
    # people who copy files straight between computers
    n = days * 3
    flow(times(rng, n, days, DAY_SHAPE), rng.integers(0, N_PC, n), rng.integers(0, N_PC, n), 445, rng.lognormal(12, 1.5, n))
    # large but honest uploads: research data, video calls
    n = rng.poisson(0.5 * days)
    flow(times(rng, n, days, DAY_SHAPE), rng.integers(0, N_PC, n), OUTSIDE + rng.integers(0, 700, n), 443, rng.lognormal(18.5, 1.0, n))

    # ---- normal logins
    n = days * n_users * 3
    who = rng.integers(0, n_users, n)
    t = times(rng, n, days, DAY_SHAPE)
    late = night[who]
    t[late] = t[late] // 86400 * 86400 + (rng.normal(25.5, 2.6, late.sum()) % 24 * 3600).astype(int)
    where = np.where(rng.random(n) < 0.7, home[who // 2], shared[rng.integers(0, 3, n)])
    login(t, who, where, rng.random(n) > 0.04)
    for d in range(days):                                  # helping out in another department for a day
        for u in rng.integers(0, n_users, rng.poisson(1.5)):
            k = int(rng.integers(2, 7))
            login(d * 86400 + rng.integers(7, 19, k) * 3600 + rng.integers(0, 3600, k), u, rng.choice(home), True)
        for u in rng.integers(0, n_users, rng.poisson(1.6 if d % 7 == 0 else 0.5)):     # forgotten passwords
            k = int(rng.integers(3, 9))
            login(d * 86400 + 8 * 3600 + np.sort(rng.integers(0, 900, k)), u, ID["AD"], False)
    n = days * 2                                           # administrators on servers
    login(times(rng, n, days, DAY_SHAPE), rng.integers((N_PC - PER_DEPARTMENT) * 2, n_users, n), rng.integers(N_PC, len(HOSTS), n), True)

    # ---- normal alerts, most of them about nothing
    kinds = [("low", "chrome.exe", "unusual_domain"), ("low", "outlook.exe", "attachment"), ("medium", "powershell.exe", "script"),
             ("medium", "lsass.exe", "login_failures"), ("low", "svchost.exe", "new_service"), ("high", "powershell.exe", "script")]
    n = rng.poisson(days * 5)
    pick = rng.choice(6, n, p=[.4, .25, .15, .1, .08, .02])
    alert(times(rng, n, days, DAY_SHAPE), rng.integers(0, len(HOSTS), n), [kinds[i][0] for i in pick], [kinds[i][1] for i in pick], [kinds[i][2] for i in pick])

    # ---- the attacker
    stage, first = campaign(rng, days) if attack else (np.zeros(days, int), None)
    notes = {}
    if attack:
        c2, drop = OUTSIDE + 900 + int(rng.integers(0, 50)), OUTSIDE + 960 + int(rng.integers(0, 30))
        foot = ID["PORTAL"]
        owned = [foot, int(rng.integers(0, N_PC - PER_DEPARTMENT))]
        victim = owned[1] * 2                              # whose password they use
        staging = int(rng.choice([ID["FILES"], owned[1]]))
        gap, wobble = rng.choice([1800, 3600, 7200]), rng.uniform(0.02, 0.35)
        volume = rng.uniform(17.2, 19.6)                   # careful or greedy
        patience = rng.uniform(0.4, 1.0)                   # on how many days they do anything
        for d in range(first, days):
            s, at = stage[d], d * 86400
            if stage[d:].max() == 0:
                break
            t = at + np.arange(0, 86400, gap)
            flow(t + rng.normal(0, gap * wobble, len(t)), foot, c2, 443, rng.normal(1100, 200, len(t)), bad=True)
            if s == 0 or rng.random() > patience:
                continue
            hours = lambda k: at + rng.choice([20, 21, 22, 23, 0, 1, 2, 3, 9, 14], k) * 3600 + rng.integers(0, 3600, k)
            if s == 1:
                k = int(rng.integers(2, 6))
                flow(hours(k), foot, rng.choice(shared, k), 443, rng.lognormal(8, 1, k), bad=True)
                if rng.random() < 0.3:
                    alert(hours(1), foot, "medium", "w3wp.exe", "script")
            elif s == 2:
                k = int(rng.integers(4, 14))
                login(hours(k), rng.choice([victim, victim + 1, n_users - 1], k), ID["AD"], rng.random(k) < 0.25, bad=True)
                flow(hours(3), owned[-1], ID["AD"], 5985, rng.lognormal(9, 1, 3), bad=True)
                if rng.random() < 0.35:
                    alert(hours(1), owned[-1], rng.choice(["medium", "high"]), "lsass.exe", "login_failures")
            elif s == 3:
                k = int(rng.integers(3, 12))
                goals = rng.choice(len(HOSTS), k, replace=False)
                source = int(rng.choice(owned))
                flow(hours(k), source, goals, rng.choice(ADMIN_PORTS, k), rng.lognormal(9.5, 1, k), bad=True)
                k2 = int(rng.integers(1, 5))
                login(hours(k2), victim, rng.choice(np.arange(N_PC, len(HOSTS)), k2), rng.random(k2) < 0.8, bad=True)
                if rng.random() < 0.4:
                    owned.append(int(goals[0]))
                if rng.random() < 0.25:
                    alert(hours(1), int(goals[0]), "medium", "services.exe", "new_service")
            elif s == 4:
                k = int(rng.integers(3, 9))
                flow(hours(k), staging, rng.choice([ID["EHR-DB"], ID["EHR-APP"], ID["FILES"]], k), 1433, rng.lognormal(15.5, 1, k), bad=True)
                login(hours(2), victim, ID["EHR-DB"], True, bad=True)
            elif s == 5:
                k = int(rng.integers(2, 7))
                flow(hours(k), staging, drop, 443, rng.lognormal(volume, 0.6, k) / k, bad=True)
        notes = dict(foothold=HOSTS[foot], staging=HOSTS[staging], first_day=int(first), staging_id=staging, drop=drop, victim=victim)

    f = pd.concat(flows, ignore_index=True).sort_values("t", ignore_index=True)
    f = f[(f.t >= 0) & (f.t < days * 86400) & (f.src != f.dst)].reset_index(drop=True)
    l = pd.concat(logins, ignore_index=True).sort_values("t", ignore_index=True)
    a = pd.concat(alerts, ignore_index=True).sort_values("t", ignore_index=True)
    bad = f.pop("bad").to_numpy()
    l = l.drop(columns="bad")
    for table in (f, l, a):
        table["day"] = (table.t // 86400).astype(int)
    return World(f, l, a, pd.DataFrame(dict(day=np.arange(days), stage=stage)), bad, users, days, notes)


def readable(world):
    """The three logs the way a real system would write them."""
    when = lambda t: (START + pd.to_timedelta(t, unit="s")).dt.floor("s")
    f, l, a = world.flows, world.logins, world.alerts
    dept = world.users.department.to_numpy()
    return dict(
        flows=pd.DataFrame(dict(time=when(f.t), src_ip=f.src.map(address), dst_ip=f.dst.map(address), dst_port=f.port,
                                protocol=f.proto.map({6: "TCP", 17: "UDP"}), bytes=f.bytes, packets=f.packets, seconds=f.seconds)),
        logins=pd.DataFrame(dict(time=when(l.t), user=l.user.map("u{:03d}".format), department=dept[l.user],
                                 resource=l.resource.map(lambda i: HOSTS[i]), result=np.where(l.ok, "success", "failure"))),
        alerts=pd.DataFrame(dict(time=when(a.t), host=a.host.map(lambda i: HOSTS[i]), severity=a.severity, process=a.process, anomaly=a.kind)))
