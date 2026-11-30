"""Solar panel packing: the arrangement of a set of solar panels that makes
the most power, for Factory Must Fall.

The rule: a solar panel makes 35% more power for every OTHER solar panel
adjacent to it. Adjacent means flush (no gap) and sharing at least one tile
of edge - a staggered contact of a single tile counts, a corner alone does
not. Normal (4x4) and advanced (5x5) panels count each other. So a set of
panels makes

    total = sum_i b_i * (1 + a * d_i)
          = sum_i b_i + a * sum over touching pairs (b_i + b_j)

with b_i a panel's own output (type x merge level), d_i its neighbour count
and a the boost per neighbour. The panels stand on an infinite flat grid.

Run it directly for its window, `--cli` for the command line, or import
`optimise` from another script:

    import solar_packing as sp
    res = sp.optimise({"normal": {1: 6, 3: 1}, "advanced": {1: 2}})
    res["total_kw"], res["panels"]

See README.md for what it does and how.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import queue as queue_mod
import random
import sys
import threading
import time

# The panels: size in tiles and output in kW per merge level. Pass your own
# table as optimise(..., panels=...) if your outputs differ (run modifiers);
# the window lets you edit the outputs.
PANELS = {
    "normal": {"name": "Solar panel", "icon": "\u2600", "size": 4,
               "kw": {1: 15.0, 2: 30.0, 3: 45.0}},
    "advanced": {"name": "Advanced solar panel", "icon": "\u263c", "size": 5,
                 "kw": {1: 50.0, 2: 100.0, 3: 150.0}},
}
DEFAULT_CONTACT = 0.35   # boost per adjacent panel

TIME_LIMIT = 30.0        # seconds of wall clock, the default for optimise()
SEEDS = 4                # independent searches, run side by side
STALL_PER_PANEL = 1.0    # a seed stops after this many s x panels without a
STALL_MAX = 15.0         # gain, at most this many s, and never under
STALL_MIN = 3.0          # this many
SA_STEPS = 30000         # annealing steps per panel per restart
SA_T0 = 1.5              # start temperature, x a x the mean panel output
SA_T1 = 0.05             # end temperature, x a x the smallest output
SWAP_SHARE = 0.1         # of the annealing moves that swap two panels
EXACT_PANELS = 6         # whole-problem integer programme up to this many
EXACT_SLACK = 2          # tiles of window beyond the best arrangement's
EXACT_TIME = 20.0        # seconds for it, at most


# --- the panels --------------------------------------------------------------

def panel_list(inventory, panels=None):
    """The inventory ({type: {level: count}}, levels as int or str) as one
    (type, level, size, kw) per panel, best first. Unknown types or levels
    are left out."""
    panels = panels or PANELS
    units = []
    for key, by_level in (inventory or {}).items():
        spec = panels.get(key)
        if spec is None:
            continue
        for level, count in (by_level or {}).items():
            level = int(level)
            kw = spec["kw"].get(level)
            if kw is None:
                continue
            units += [(key, level, int(spec["size"]), float(kw))] \
                * int(count or 0)
    units.sort(key=lambda u: (-u[3], -u[2], u[0], -u[1]))
    return units


# --- geometry ----------------------------------------------------------------

def touching(x1, y1, s1, x2, y2, s2):
    """Flush and sharing at least one tile of edge (corners do not count)."""
    if x1 + s1 == x2 or x2 + s2 == x1:
        return min(y1 + s1, y2 + s2) > max(y1, y2)
    if y1 + s1 == y2 or y2 + s2 == y1:
        return min(x1 + s1, x2 + s2) > max(x1, x2)
    return False


def overlapping(x1, y1, s1, x2, y2, s2):
    return x1 < x2 + s2 and x2 < x1 + s1 and y1 < y2 + s2 and y2 < y1 + s1


def contact_edge(x1, y1, s1, x2, y2, s2):
    """The shared stretch of edge of two touching panels as
    ((xa, ya), (xb, yb)) in tile-corner coordinates, else None."""
    if x1 + s1 == x2 or x2 + s2 == x1:
        lo, hi = max(y1, y2), min(y1 + s1, y2 + s2)
        if hi > lo:
            x = x2 if x1 + s1 == x2 else x1
            return (x, lo), (x, hi)
    if y1 + s1 == y2 or y2 + s2 == y1:
        lo, hi = max(x1, x2), min(x1 + s1, x2 + s2)
        if hi > lo:
            y = y2 if y1 + s1 == y2 else y1
            return (lo, y), (hi, y)
    return None


def flush_spots(xj, yj, sj, s):
    """Every spot (low corner) where a size-s panel touches the panel at
    (xj, yj, sj)."""
    for o in range(-s + 1, sj):
        yield xj + sj, yj + o
        yield xj - s, yj + o
        yield xj + o, yj + sj
        yield xj + o, yj - s


def max_neighbours(size, sizes):
    """At most how many panels a size-`size` panel can touch, given the sizes
    present: 8 when a smaller panel exists (the pinwheel), else 6."""
    return 8 if any(t < size for t in sizes) else 6


# --- the arrangement ---------------------------------------------------------

class Packing:
    """Panels with positions and neighbour sets. Panel i: size S[i], output
    B[i], identity U[i] (index into the unit list), low corner (X[i], Y[i]).
    Plain lists, so it pickles cheaply between processes."""

    def __init__(self, units, alpha, xs, ys):
        self.units = units
        self.alpha = alpha
        self.n = len(units)
        self.S = [u[2] for u in units]
        self.B = [u[3] for u in units]
        self.U = list(range(self.n))
        self.X = list(xs)
        self.Y = list(ys)
        self.rebuild()

    def rebuild(self):
        """Recompute the neighbour sets from the positions."""
        self.nb = [set() for _ in range(self.n)]
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if touching(self.X[i], self.Y[i], self.S[i],
                            self.X[j], self.Y[j], self.S[j]):
                    self.nb[i].add(j)
                    self.nb[j].add(i)

    def copy(self):
        other = Packing.__new__(Packing)
        other.units, other.alpha, other.n = self.units, self.alpha, self.n
        other.S, other.B, other.U = list(self.S), list(self.B), list(self.U)
        other.X, other.Y = list(self.X), list(self.Y)
        other.nb = [set(s) for s in self.nb]
        return other

    def value(self):
        a = self.alpha
        return sum(b * (1.0 + a * len(n)) for b, n in zip(self.B, self.nb))

    def contacts(self):
        return sum(len(n) for n in self.nb) // 2

    def sort_levels(self):
        """Within each size, the best panel into the slot with the most
        neighbours - exact for this arrangement."""
        for size in set(self.S):
            idx = [i for i in range(self.n) if self.S[i] == size]
            slots = sorted(idx, key=lambda i: -len(self.nb[i]))
            vals = sorted(((self.B[i], self.U[i]) for i in idx),
                          key=lambda t: -t[0])
            for i, (b, u) in zip(slots, vals):
                self.B[i], self.U[i] = b, u

    def normalised(self):
        """The same arrangement moved so the bounding box starts at 0, 0."""
        out = self.copy()
        mx, my = min(out.X), min(out.Y)
        out.X = [x - mx for x in out.X]
        out.Y = [y - my for y in out.Y]
        return out


def greedy(units, alpha, rng, noise=0.0):
    """Panels by output, each on the flush spot adding the most (its own
    output x neighbours plus theirs), ties nearest the middle; `noise`
    randomises the ties for restarts."""
    xs, ys = [], []
    placed = []                          # (x, y, s, b)
    for (_key, _level, s, b) in units:
        if not placed:
            xs.append(0)
            ys.append(0)
            placed.append((0, 0, s, b))
            continue
        cx = sum(p[0] + p[2] / 2.0 for p in placed) / len(placed)
        cy = sum(p[1] + p[2] / 2.0 for p in placed) / len(placed)
        best, best_key = None, None
        seen = set()
        for (xj, yj, sj, _bj) in placed:
            for (x, y) in flush_spots(xj, yj, sj, s):
                if (x, y) in seen:
                    continue
                seen.add((x, y))
                gain = 0.0
                bad = False
                for (xk, yk, sk, bk) in placed:
                    if overlapping(x, y, s, xk, yk, sk):
                        bad = True
                        break
                    if touching(x, y, s, xk, yk, sk):
                        gain += b + bk
                if bad:
                    continue
                d2 = (x + s / 2.0 - cx) ** 2 + (y + s / 2.0 - cy) ** 2
                k = (alpha * gain, -d2 + (rng.random() * noise if noise else 0))
                if best_key is None or k > best_key:
                    best, best_key = (x, y), k
        xs.append(best[0])
        ys.append(best[1])
        placed.append((best[0], best[1], s, b))
    return Packing(units, alpha, xs, ys)


def anneal(pk, rng, steps, t0, t1, deadline, stop=None):
    """Simulated annealing on `pk` in place; returns the best arrangement
    seen (a copy, levels sorted)."""
    n = pk.n
    if n < 2:
        best = pk.copy()
        best.sort_levels()
        return best
    a = pk.alpha
    S, B, X, Y, nb, U = pk.S, pk.B, pk.X, pk.Y, pk.nb, pk.U
    cur = pk.value()
    best, best_v = pk.copy(), cur
    by_size = {}
    for i in range(n):
        by_size.setdefault(S[i], []).append(i)
    swappable = [g for g in by_size.values()
                 if len(g) > 1 and len({B[i] for i in g}) > 1]
    ratio = (t1 / t0) ** (1.0 / max(1, steps))
    t = t0
    rand, randrange, exp = rng.random, rng.randrange, math.exp
    for step in range(steps):
        t *= ratio
        if (step & 1023) == 0 and (time.time() > deadline
                                   or (stop is not None and stop.is_set())):
            break
        if swappable and rand() < SWAP_SHARE:
            g = swappable[randrange(len(swappable))]
            i, j = g[randrange(len(g))], g[randrange(len(g))]
            if B[i] == B[j]:
                continue
            delta = a * (B[i] - B[j]) * (len(nb[j]) - len(nb[i]))
            if delta >= 0 or rand() < exp(delta / t):
                B[i], B[j] = B[j], B[i]
                U[i], U[j] = U[j], U[i]
                cur += delta
            continue
        i = randrange(n)
        j = randrange(n - 1)
        if j >= i:
            j += 1
        si, sj = S[i], S[j]
        o = randrange(-si + 1, sj)
        side = randrange(4)
        if side == 0:
            nx, ny = X[j] + sj, Y[j] + o
        elif side == 1:
            nx, ny = X[j] - si, Y[j] + o
        elif side == 2:
            nx, ny = X[j] + o, Y[j] + sj
        else:
            nx, ny = X[j] + o, Y[j] - si
        if nx == X[i] and ny == Y[i]:
            continue
        new = []
        bad = False
        for k in range(n):
            if k == i:
                continue
            xk, yk, sk = X[k], Y[k], S[k]
            if nx < xk + sk and xk < nx + si and ny < yk + sk and yk < ny + si:
                bad = True
                break
            if nx + si == xk or xk + sk == nx:
                if min(ny + si, yk + sk) > max(ny, yk):
                    new.append(k)
            elif ny + si == yk or yk + sk == ny:
                if min(nx + si, xk + sk) > max(nx, xk):
                    new.append(k)
        if bad:
            continue
        old = nb[i]
        newset = set(new)
        delta = B[i] * (len(newset) - len(old))
        for k in newset - old:
            delta += B[k]
        for k in old - newset:
            delta -= B[k]
        delta *= a
        if delta >= 0 or rand() < exp(delta / t):
            for k in old - newset:
                nb[k].discard(i)
            for k in newset - old:
                nb[k].add(i)
            nb[i] = newset
            X[i], Y[i] = nx, ny
            cur += delta
            if cur > best_v + 1e-9:
                best, best_v = pk.copy(), cur
    best.sort_levels()
    return best


def stall_seconds(n, time_limit):
    """How long a seed searches on without a gain before it stops."""
    return min(time_limit, max(STALL_MIN, min(STALL_MAX, STALL_PER_PANEL * n)))


def search_seed(units, alpha, seed, deadline, stop=None, report=None):
    """One seed's search: the plain greedy build (seed 0) or a randomised one,
    then annealing restarts from fresh randomised builds until `deadline` (a
    time.time() - wall clock, so processes share it) or a stall.
    `report(value, contacts)` hears every gain. Returns (best Packing,
    restarts)."""
    t_start = time.time()
    rng = random.Random(seed)
    n = len(units)
    best = greedy(units, alpha, rng, noise=0.0 if seed == 0 else 4.0)
    best.sort_levels()
    best_v = best.value()
    if report:
        report(best_v, best.contacts())
    if n < 2:
        return best, 0
    stall = stall_seconds(n, deadline - t_start)
    last_gain = time.time()
    bmean = sum(u[3] for u in units) / n
    t0 = alpha * bmean * SA_T0
    t1 = alpha * min(u[3] for u in units) * SA_T1
    restarts = 0
    while time.time() < deadline and not (stop is not None and stop.is_set()):
        start = best.copy() if restarts == 0 else greedy(units, alpha, rng, 4.0)
        got = anneal(start, rng, SA_STEPS * n, t0, t1, deadline, stop)
        restarts += 1
        v = got.value()
        if v > best_v + 1e-9:
            best, best_v, last_gain = got, v, time.time()
            if report:
                report(best_v, best.contacts())
        if time.time() - last_gain > stall:
            break
    return best, restarts


# --- the process pool --------------------------------------------------------

_JOB = {}                # in a pool process: the stop event and report queue


def _job_init(stop, reports):
    _JOB["stop"], _JOB["reports"] = stop, reports


def _seed_job(args):
    units, alpha, seed, deadline = args
    reports = _JOB.get("reports")

    def report(value, contacts):
        if reports is not None:
            try:
                reports.put_nowait((seed, value, contacts))
            except Exception:                              # noqa: BLE001
                pass
    best, restarts = search_seed(units, alpha, seed, deadline,
                                 _JOB.get("stop"), report)
    return seed, best, restarts


def _run_seeds(units, alpha, seeds, deadline, workers, stop, say, t_start):
    """Every seed's search, side by side in a process pool (or in a row
    in-process with workers=1); [(seed, Packing, restarts)]."""
    best_seen = [None]

    def heard(seed, value, contacts):
        if best_seen[0] is None or value > best_seen[0]:
            best_seen[0] = value
            say("seed {}: {:.1f} kW, {} contacts ({:.0f} s)".format(
                seed, value, contacts, time.time() - t_start))

    if workers == 1 or len(seeds) == 1:
        out = []
        for k, seed in enumerate(seeds):
            if stop is not None and stop.is_set():
                break
            # in a row: each seed an equal share of what is left
            share = (deadline - time.time()) / (len(seeds) - k)
            best, restarts = search_seed(
                units, alpha, seed, time.time() + share, stop,
                lambda v, c, s=seed: heard(s, v, c))
            out.append((seed, best, restarts))
        return out
    ctx = mp.get_context("spawn")
    mstop = ctx.Event()
    reports = ctx.Queue()
    out = []
    with ctx.Pool(min(len(seeds), workers or len(seeds)),
                  initializer=_job_init, initargs=(mstop, reports)) as pool:
        pending = pool.map_async(_seed_job,
                                 [(units, alpha, s, deadline) for s in seeds])
        while True:
            if stop is not None and stop.is_set():
                mstop.set()
            try:
                seed, value, contacts = reports.get(timeout=0.1)
                heard(seed, value, contacts)
                continue
            except queue_mod.Empty:
                pass
            if pending.ready():
                break
        out = pending.get()
    return out


# --- the integer programme ---------------------------------------------------

def ilp_exact(pk, slack=EXACT_SLACK, time_limit=EXACT_TIME):
    """The whole problem as an integer programme on the candidate grid of a
    square window as wide as `pk`'s bounding box (its longer side) plus
    `slack`. Returns (Packing or None, optimal in that window?, window side).

    One binary per (class, low corner) - a class is a distinct (size,
    output) - cells covered at most once, each class placed as often as
    owned; four per-side credits w per candidate, w <= 2x and w <= the
    candidates touching that side, their sum <= the neighbour cap x x;
    contacts <= 3n - 6 (planar); a panel on the left edge and one on the
    bottom edge, which takes the translations out. Objective a b_P w_P at
    each end of a contact, so a pair earns a (b_P + b_Q)."""
    import numpy as np
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp

    a = pk.alpha
    side = max(max(x + s for x, s in zip(pk.X, pk.S)) - min(pk.X),
               max(y + s for y, s in zip(pk.Y, pk.S)) - min(pk.Y)) + slack
    classes = {}
    for i in range(pk.n):
        classes.setdefault((pk.S[i], pk.B[i]), []).append(i)
    ckeys = list(classes)
    sizes = set(pk.S)
    cand, index = [], {}
    for c, (s, _b) in enumerate(ckeys):
        for x in range(side - s + 1):
            for y in range(side - s + 1):
                index[(c, x, y)] = len(cand)
                cand.append((c, x, y))
    P = len(cand)
    nvar = 5 * P
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(terms, low, high):
        nonlocal r
        for j, v in terms:
            rows.append(r)
            cols.append(j)
            vals.append(v)
        lo.append(low)
        hi.append(high)
        r += 1

    cover = {}
    for i, (c, x, y) in enumerate(cand):
        s = ckeys[c][0]
        for dx in range(s):
            for dy in range(s):
                cover.setdefault((x + dx, y + dy), []).append(i)
    for lst in cover.values():
        if len(lst) > 1:
            add([(i, 1) for i in lst], -np.inf, 1)
    for c, key in enumerate(ckeys):
        count = len(classes[key])
        add([(i, 1) for i, p in enumerate(cand) if p[0] == c], count, count)
    for i, (c, x, y) in enumerate(cand):
        s = ckeys[c][0]
        sides = ([], [], [], [])
        for c2, (t, _b2) in enumerate(ckeys):
            for o in range(-t + 1, s):
                for sd, (x2, y2) in enumerate(((x + s, y + o), (x - t, y + o),
                                               (x + o, y + s), (x + o, y - t))):
                    j = index.get((c2, x2, y2))
                    if j is not None:
                        sides[sd].append(j)
        for sd in range(4):
            w = P + 4 * i + sd
            if not sides[sd]:
                add([(w, 1)], -np.inf, 0)
                continue
            add([(w, 1), (i, -2)], -np.inf, 0)
            add([(w, 1)] + [(j, -1) for j in sides[sd]], -np.inf, 0)
        add([(P + 4 * i + sd, 1) for sd in range(4)]
            + [(i, -max_neighbours(s, sizes))], -np.inf, 0)
    if pk.n >= 3:
        add([(P + j, 1) for j in range(4 * P)], -np.inf, 2 * (3 * pk.n - 6))
    add([(i, 1) for i, p in enumerate(cand) if p[1] == 0], 1, np.inf)
    add([(i, 1) for i, p in enumerate(cand) if p[2] == 0], 1, np.inf)
    cost = np.zeros(nvar)
    for i, (c, _x, _y) in enumerate(cand):
        for sd in range(4):
            cost[P + 4 * i + sd] = -a * ckeys[c][1]
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, nvar))
    res = milp(cost, constraints=LinearConstraint(A, lo, hi),
               integrality=np.r_[np.ones(P), np.zeros(4 * P)],
               bounds=Bounds(np.zeros(nvar),
                             np.r_[np.ones(P), np.full(4 * P, 2.0)]),
               options={"time_limit": max(0.1, time_limit), "disp": False})
    if res.x is None:
        return None, False, side
    out = pk.copy()
    pools = {key: list(members) for key, members in classes.items()}
    for i in range(P):
        if res.x[i] > 0.5:
            c, x, y = cand[i]
            k = pools[ckeys[c]].pop()
            out.X[k], out.Y[k] = x, y
    if any(pools.values()):
        return None, False, side
    out.rebuild()
    out.sort_levels()
    return out, res.status == 0, side


# --- the driver --------------------------------------------------------------

def optimise(inventory, panels=None, time_limit=TIME_LIMIT,
             alpha=DEFAULT_CONTACT, seeds=SEEDS, workers=None, progress=None,
             stop=None):
    """The best arrangement found for the panels in `inventory`
    ({type: {level: count}}, e.g. {"normal": {1: 6}, "advanced": {2: 1}}).

    panels      the panel table (default PANELS): size and kW per level
    time_limit  seconds of wall clock for the seeds (side by side), process
                start-up included; a small set's integer programme follows
    alpha       the boost per adjacent panel, as a fraction (0.35)
    seeds       how many independent searches; the best is kept
    workers     processes (None = one per seed; 1 = in-process, in a row,
                each seed on its share of the time)
    progress    progress(text) hears stage lines
    stop        a threading.Event that ends the search early (best so far)
    Returns `result()`'s dict."""
    t_start = time.time()
    panels = panels or PANELS
    a = float(alpha)
    units = panel_list(inventory, panels)
    say = progress or (lambda text: None)
    if not units:
        return result(None, panels, a, t_start, "nothing to place", None)
    n = len(units)
    seeds = max(1, int(seeds))
    say("{} panels, {} seed(s)".format(n, seeds))
    # one wall-clock deadline for every seed, process start-up included;
    # the integer programme of a small set comes after it
    runs = _run_seeds(units, a, list(range(seeds)), t_start + time_limit,
                      workers, stop, say, t_start)
    if not runs:                               # stopped before any seed ran
        best = greedy(units, a, random.Random(0))
        best.sort_levels()
        runs = [(0, best, 0)]
    seed, best, _ = max(runs, key=lambda t: (t[1].value(), -t[0]))
    restarts = sum(t[2] for t in runs)
    values = [round(t[1].value(), 2) for t in sorted(runs, key=lambda t: t[0])]
    method = "greedy + annealing, {} seed(s) {} (best: seed {}), {} restarts" \
        .format(len(runs), values, seed, restarts)
    proven = None
    if 1 < n <= EXACT_PANELS and not (stop is not None and stop.is_set()):
        say("integer programme: all {} panels".format(n))
        got, optimal, side = ilp_exact(best.normalised(), EXACT_SLACK,
                                       EXACT_TIME)
        if got is not None and got.value() > best.value() + 1e-9:
            best = got
            method += "; integer programme improved it"
        if optimal and got is not None:
            proven = side
        method += "; integer programme {} in a {}x{} window".format(
            "optimal" if optimal else "not proven", side, side)
    elif n == 1:
        proven = 0
    return result(best.normalised(), panels, a, t_start, method, proven)


def result(pk, panels, alpha, t_start, method, proven):
    """The answer as plain data: one row per panel (type, level, name, size,
    x, y = the footprint's low corner on a grid starting at 0, 0, y up;
    centre; neighbours and neighbour_ids - their row indices -, base_kw,
    output_kw), the contacts as edge segments ((x, y), (x, y)) in tile-corner
    coordinates, totals, how it was found; `proven` is the side of the
    window the integer programme proved the arrangement optimal in, else
    None."""
    rows, edges = [], []
    if pk is not None:
        for i in range(pk.n):
            key, level, size, _kw = pk.units[pk.U[i]]
            rows.append({
                "type": key, "level": level, "name": panels[key]["name"],
                "size": size, "x": pk.X[i], "y": pk.Y[i],
                "centre": [pk.X[i] + size / 2.0, pk.Y[i] + size / 2.0],
                "neighbours": len(pk.nb[i]),
                "neighbour_ids": sorted(pk.nb[i]),
                "base_kw": pk.B[i],
                "output_kw": pk.B[i] * (1.0 + alpha * len(pk.nb[i])),
            })
            for j in sorted(pk.nb[i]):
                if j > i:
                    edges.append(list(contact_edge(
                        pk.X[i], pk.Y[i], pk.S[i], pk.X[j], pk.Y[j], pk.S[j])))
    base = sum(r["base_kw"] for r in rows)
    total = sum(r["output_kw"] for r in rows)
    return {"panels": rows, "contact_edges": edges, "base_kw": base,
            "total_kw": total, "gain": (total / base) if base else 1.0,
            "contacts": len(edges), "alpha": alpha, "method": method,
            "proven": proven, "seconds": time.time() - t_start}


def report_lines(res):
    """A short text report of a result."""
    if not res["panels"]:
        return ["No solar panels to place."]
    lines = ["{} panels: {:.1f} kW from {:.1f} kW base (x{:.3f}), {} contacts"
             .format(len(res["panels"]), res["total_kw"], res["base_kw"],
                     res["gain"], res["contacts"]),
             "boost per neighbour {:.0%}; {:.1f} s".format(res["alpha"],
                                                         res["seconds"]),
             res["method"]]
    if res["proven"]:
        lines.append("OPTIMAL within a {0}x{0} window".format(res["proven"]))
    lines.append("")
    lines.append("{:<22} {:>2} {:>7} {:>4} {:>7} {:>7}".format(
        "panel", "lv", "x,y", "nbrs", "base", "output"))
    for r in sorted(res["panels"], key=lambda r: (-r["output_kw"],
                                                  -r["y"], r["x"])):
        lines.append("{:<22} {:>2} {:>7} {:>4} {:>7.1f} {:>7.1f}".format(
            r["name"][:22], r["level"], "{},{}".format(r["x"], r["y"]),
            r["neighbours"], r["base_kw"], r["output_kw"]))
    return lines


# --- the window --------------------------------------------------------------

LEVEL_BG = {1: "#bfe3ff", 2: "#ffffff", 3: "#ffc9dd"}     # chip per level
LEVEL_FG = "#15181d"
ICON_COLOUR = "#6a1fb1"
MAP_BG = "#101014"
GRID_RGB = "#24242c"
GRID_MAJOR = "#34343f"
CONTACT_COLOUR = "#ffb000"
CONSOLE_LINES = 8
MIN_SCALE, MAX_SCALE = 2.0, 80.0    # pixels per tile


def main():
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageDraw, ImageFont, ImageTk

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Solar panel packing")
            self.geometry("1280x820")
            self.minsize(900, 600)
            self.protocol("WM_DELETE_WINDOW", self.on_close)
            self.result = None
            self.result_panels = PANELS
            self.scale = 20.0
            self.origin = None            # screen px of tile corner (0, 0)
            self._drag = None
            self._busy = False
            self._stop = threading.Event()
            self._msgs = queue_mod.Queue()
            self._chips = {}
            self._fonts = {}
            self.entries = {}             # (type, level) -> count entry
            self.kw_entries = {}          # (type, level) -> kW entry
            self.show_contacts = tk.BooleanVar(value=True)
            self.show_labels = tk.BooleanVar(value=True)
            self._build_ui()
            self.after(100, self._poll)
            self.after(150, self.redraw)

        # --- layout ------------------------------------------------------
        def _build_ui(self):
            bar = ttk.Frame(self, padding=(8, 6, 8, 2))
            bar.pack(side=tk.TOP, fill=tk.X)
            self.opt_btn = ttk.Button(bar, text="Optimise",
                                      command=self.run_optimise)
            self.opt_btn.pack(side=tk.LEFT)
            self.stop_btn = ttk.Button(bar, text="Stop", state="disabled",
                                       command=self.stop_optimise)
            self.stop_btn.pack(side=tk.LEFT, padx=(6, 0))
            ttk.Button(bar, text="Fit", command=self.fit).pack(
                side=tk.LEFT, padx=(12, 0))
            ttk.Button(bar, text="Clear", command=self.clear).pack(
                side=tk.LEFT, padx=(6, 0))
            bar2 = ttk.Frame(self, padding=(8, 0, 8, 6))
            bar2.pack(side=tk.TOP, fill=tk.X)
            ttk.Checkbutton(bar2, text="show contacts",
                            variable=self.show_contacts,
                            command=self.redraw).pack(side=tk.LEFT)
            ttk.Checkbutton(bar2, text="show output", variable=self.show_labels,
                            command=self._labels_changed).pack(side=tk.LEFT,
                                                               padx=(10, 0))

            pane = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
            pane.pack(fill=tk.BOTH, expand=True)
            left = ttk.Frame(pane)
            self.canvas = tk.Canvas(left, bg=MAP_BG, highlightthickness=0)
            self.canvas.pack(fill=tk.BOTH, expand=True)
            pane.add(left, weight=4)
            right = ttk.Frame(pane, padding=(8, 8))
            pane.add(right, weight=1)
            nb = ttk.Notebook(right)
            nb.pack(fill=tk.BOTH, expand=True)
            tab = ttk.Frame(nb, padding=(6, 6))
            nb.add(tab, text="Panels")
            self.tab = tab
            self.summary = tk.Text(right, height=CONSOLE_LINES, wrap="word",
                                   font=("Consolas", 9), relief="flat",
                                   background="#f5f5f7", width=58)
            self.summary.pack(side=tk.BOTTOM, fill=tk.X, before=nb)
            self.summary.configure(state="disabled")
            self.status = ttk.Label(self, text="Type the panels you own and "
                                    "press Optimise.", anchor="w",
                                    padding=(8, 4), relief="sunken")
            self.status.pack(side=tk.BOTTOM, fill=tk.X)
            self._build_tab()

            c = self.canvas
            for btn in ("1", "2"):
                c.bind("<ButtonPress-%s>" % btn, self._drag_start)
                c.bind("<B%s-Motion>" % btn, self._drag_move)
                c.bind("<ButtonRelease-%s>" % btn,
                       lambda e: setattr(self, "_drag", None))
            c.bind("<MouseWheel>", self._on_wheel)
            c.bind("<Button-4>", self._on_wheel)
            c.bind("<Button-5>", self._on_wheel)
            c.bind("<Configure>", lambda e: self.redraw())
            c.bind("<Motion>", self._on_motion)

        def _entry(self, parent, width, background, value=""):
            e = tk.Entry(parent, width=width, justify="center",
                         font=("Consolas", 10), relief="solid", borderwidth=1,
                         background=background, foreground=LEVEL_FG)
            if value != "":
                e.insert(0, value)
            return e

        def _build_tab(self):
            body = self.tab
            ttk.Label(body, text="Solar panels you own",
                      font=("Segoe UI", 10, "bold")).grid(
                row=0, column=0, columnspan=3, sticky="w")
            self.total_lbl = ttk.Label(body, text="0 panels",
                                       font=("Segoe UI", 10, "bold"))
            self.total_lbl.grid(row=0, column=3, columnspan=2, sticky="e")
            ttk.Label(body, foreground="#555", wraplength=440,
                      text="How many you own, by merge level. A panel gets "
                           "the boost per panel touching it (flush, 1 tile "
                           "of edge is enough; corners do not count)."
                      ).grid(row=1, column=0, columnspan=5, sticky="w",
                             pady=(0, 6))
            for col, level in ((2, 1), (3, 2), (4, 3)):
                tk.Label(body, text="lv %d" % level, width=5,
                         background=LEVEL_BG[level], foreground=LEVEL_FG,
                         relief="flat", font=("Segoe UI", 9, "bold")).grid(
                    row=2, column=col, padx=1, pady=(0, 2))
            ttk.Label(body, text="panel", font=("Segoe UI", 9, "bold")).grid(
                row=2, column=1, sticky="w")
            row = 3
            for key, spec in PANELS.items():
                tk.Label(body, text=spec["icon"], foreground=ICON_COLOUR,
                         font=("Segoe UI Symbol", 11)).grid(
                    row=row, column=0, sticky="w")
                ttk.Label(body, text="{} ({}x{})".format(
                    spec["name"], spec["size"], spec["size"])).grid(
                    row=row, column=1, sticky="w", padx=(2, 8))
                for level in (1, 2, 3):
                    e = self._entry(body, 5, LEVEL_BG[level])
                    e.grid(row=row, column=1 + level, padx=1, pady=1)
                    e.bind("<KeyRelease>", lambda ev: self._refresh_total())
                    e.bind("<Return>", lambda ev: self.run_optimise())
                    self.entries[(key, level)] = e
                row += 1
                # the output per level: the game's figures, editable for a
                # run that changes them
                ttk.Label(body, text="kW each", foreground="#888",
                          font=("Segoe UI", 8)).grid(
                    row=row, column=1, sticky="e", padx=(2, 8))
                for level in (1, 2, 3):
                    e = self._entry(body, 5, "#ffffff",
                                    "{:g}".format(spec["kw"][level]))
                    e.configure(font=("Consolas", 8), foreground="#555")
                    e.grid(row=row, column=1 + level, padx=1, pady=(0, 4))
                    self.kw_entries[(key, level)] = e
                row += 1
            ttk.Label(body, text="search", foreground="#888",
                      font=("Segoe UI", 8)).grid(row=row, column=0,
                                                 columnspan=2, sticky="w",
                                                 pady=(10, 0))
            row += 1
            self.knobs = {}
            for key, text, value in (
                    ("alpha", "boost per neighbour, %",
                     "{:g}".format(DEFAULT_CONTACT * 100)),
                    ("time", "time limit, s", "{:g}".format(TIME_LIMIT)),
                    ("seeds", "seeds (run side by side)", str(SEEDS))):
                ttk.Label(body, text=text).grid(row=row, column=1,
                                                columnspan=3, sticky="w",
                                                padx=(2, 8))
                e = self._entry(body, 6, "#ffffff", value)
                e.grid(row=row, column=4, padx=1, pady=1)
                self.knobs[key] = e
                row += 1

        # --- inputs ------------------------------------------------------
        def _inventory(self):
            inv = {}
            for (key, level), e in self.entries.items():
                text = e.get().strip()
                if text.isdigit() and int(text) > 0:
                    inv.setdefault(key, {})[level] = int(text)
            return inv

        def _panels(self):
            """PANELS with the outputs typed in (a bad cell keeps the
            default)."""
            table = {}
            for key, spec in PANELS.items():
                kw = {}
                for level in (1, 2, 3):
                    try:
                        value = float(self.kw_entries[(key, level)].get())
                        kw[level] = value if value > 0 else spec["kw"][level]
                    except ValueError:
                        kw[level] = spec["kw"][level]
                table[key] = dict(spec, kw=kw)
            return table

        def _refresh_total(self):
            n = sum(sum(v.values()) for v in self._inventory().values())
            self.total_lbl.configure(text="{} panels".format(n))

        def _knob(self, key, kind, default):
            try:
                value = kind(self.knobs[key].get().strip())
                return value if value > 0 else default
            except ValueError:
                return default

        # --- the search --------------------------------------------------
        def run_optimise(self):
            if self._busy:
                return
            inv = self._inventory()
            self._refresh_total()
            if not inv:
                self.set_status("No panels to place - type how many you own.")
                return
            panels = self._panels()
            alpha = self._knob("alpha", float, DEFAULT_CONTACT * 100) / 100.0
            tlim = self._knob("time", float, TIME_LIMIT)
            seeds = self._knob("seeds", int, SEEDS)
            self._busy = True
            self._stop.clear()
            self._t0 = time.time()
            self.opt_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
            self.set_status("Optimising...")

            def work():
                try:
                    res = optimise(inv, panels, tlim, alpha, seeds,
                                   progress=lambda t: self._msgs.put(
                                       ("progress", t)),
                                   stop=self._stop)
                    self._msgs.put(("done", (res, panels)))
                except Exception as exc:                   # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    self._msgs.put(("error", exc))
            threading.Thread(target=work, daemon=True).start()

        def stop_optimise(self):
            self._stop.set()
            self.set_status("Stopping - keeping the best so far...")

        def _poll(self):
            try:
                while True:
                    kind, payload = self._msgs.get_nowait()
                    if kind == "progress":
                        self.set_status("Optimising ({:.0f} s): {}".format(
                            time.time() - self._t0, payload))
                    elif kind == "done":
                        self._finish(*payload)
                    else:
                        self._finish(None, None, payload)
            except queue_mod.Empty:
                pass
            self.after(100, self._poll)

        def _finish(self, res, panels, error=None):
            self._busy = False
            self.opt_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            if error is not None:
                self.set_status("Optimise failed: {}".format(error))
                return
            self.result, self.result_panels = res, panels
            self._console("\n".join(report_lines(res)))
            self.set_status("{:.1f} kW from {:.1f} kW base (x{:.3f}), {} "
                            "contacts, {:.1f} s{}".format(
                                res["total_kw"], res["base_kw"], res["gain"],
                                res["contacts"], res["seconds"],
                                " - optimal" if res["proven"] else ""))
            self.fit()

        def clear(self):
            if self._busy:
                return
            for e in self.entries.values():
                e.delete(0, tk.END)
            self._refresh_total()
            self.result = None
            self._console("")
            self.fit()

        def _console(self, text):
            self.summary.configure(state="normal")
            self.summary.delete("1.0", tk.END)
            self.summary.insert(tk.END, text)
            self.summary.configure(state="disabled")

        def set_status(self, text):
            self.status.configure(text=text)

        def on_close(self):
            self._stop.set()
            self.destroy()

        # --- the map -----------------------------------------------------
        def _bounds(self):
            rows = (self.result or {}).get("panels") or []
            if not rows:
                return 0, 0, 20, 20
            return (min(r["x"] for r in rows), min(r["y"] for r in rows),
                    max(r["x"] + r["size"] for r in rows),
                    max(r["y"] + r["size"] for r in rows))

        def fit(self):
            self.update_idletasks()
            cw = max(self.canvas.winfo_width(), 50)
            ch = max(self.canvas.winfo_height(), 50)
            x0, y0, x1, y1 = self._bounds()
            w, h = x1 - x0 + 4, y1 - y0 + 4
            self.scale = max(MIN_SCALE, min(MAX_SCALE, min(cw / w, ch / h)))
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            self.origin = (cw / 2.0 - cx * self.scale,
                           ch / 2.0 + cy * self.scale)
            self._chips.clear()
            self.redraw()

        def _px(self, x, y):
            ox, oy = self.origin
            return ox + x * self.scale, oy - y * self.scale

        def _tile_at(self, px, py):
            ox, oy = self.origin
            return (math.floor((px - ox) / self.scale),
                    math.floor((oy - py) / self.scale))

        def _labels_changed(self):
            self._chips.clear()
            self.redraw()

        def redraw(self):
            c = self.canvas
            if self.origin is None:
                self.fit()
                return
            c.delete("all")
            cw, ch = c.winfo_width(), c.winfo_height()
            s = self.scale
            tx0, ty1 = self._tile_at(0, 0)
            tx1, ty0 = self._tile_at(cw, ch)
            if s >= 5:
                for tx in range(tx0, tx1 + 2):
                    px, _ = self._px(tx, 0)
                    c.create_line(px, 0, px, ch, fill=GRID_MAJOR
                                  if tx % 5 == 0 else GRID_RGB)
                for ty in range(ty0, ty1 + 2):
                    _, py = self._px(0, ty)
                    c.create_line(0, py, cw, py, fill=GRID_MAJOR
                                  if ty % 5 == 0 else GRID_RGB)
            res = self.result or {}
            for r in res.get("panels") or []:
                side = max(4, int(round(r["size"] * s)))
                px, py = self._px(r["x"], r["y"] + r["size"])
                img = self._chip(r["type"], r["level"], side)
                c.create_image(px, py, anchor="nw", image=img)
                if self.show_labels.get() and side >= 40:
                    cx, cy = px + side / 2.0, py + side / 2.0
                    c.create_text(cx, cy + side * 0.28,
                                  text="{:.0f} kW".format(r["output_kw"]),
                                  fill=LEVEL_FG,
                                  font=("Segoe UI", max(7, int(s * 0.45)),
                                        "bold"))
                    c.create_text(cx, py + side * 0.16,
                                  text="{} nbr{}".format(
                                      r["neighbours"],
                                      "" if r["neighbours"] == 1 else "s"),
                                  fill="#555", font=("Segoe UI",
                                                     max(6, int(s * 0.35))))
            if self.show_contacts.get():
                width = max(2, int(s * 0.22))
                for (a, b) in res.get("contact_edges") or []:
                    pa, pb = self._px(*a), self._px(*b)
                    # inset a little so two contacts meeting at a corner
                    # read as two
                    dx, dy = pb[0] - pa[0], pb[1] - pa[1]
                    length = math.hypot(dx, dy) or 1.0
                    k = min(0.25 * s, length / 4.0) / length
                    c.create_line(pa[0] + dx * k, pa[1] + dy * k,
                                  pb[0] - dx * k, pb[1] - dy * k,
                                  fill=CONTACT_COLOUR, width=width,
                                  capstyle="round")

        def _chip(self, key, level, side):
            ck = (key, level, side)
            img = self._chips.get(ck)
            if img is not None:
                return img
            if len(self._chips) > 300:
                self._chips.clear()
            spec = self.result_panels.get(key) or {}
            chip = Image.new("RGBA", (side, side), LEVEL_BG.get(level,
                                                                "#ffffff"))
            draw = ImageDraw.Draw(chip)
            draw.rectangle([0, 0, side - 1, side - 1], outline=LEVEL_FG)
            px = max(6, int(side * 0.42))
            if px not in self._fonts:
                self._fonts[px] = _symbol_font(ImageFont, px)
            label_room = self.show_labels.get() and side >= 40
            draw.text((side / 2.0, side * (0.47 if label_room else 0.5)),
                      spec.get("icon", "?"), fill=ICON_COLOUR,
                      font=self._fonts[px], anchor="mm")
            img = ImageTk.PhotoImage(chip)
            self._chips[ck] = img
            return img

        def _drag_start(self, evt):
            self._drag = (evt.x, evt.y)

        def _drag_move(self, evt):
            if self._drag and self.origin:
                dx, dy = evt.x - self._drag[0], evt.y - self._drag[1]
                self._drag = (evt.x, evt.y)
                self.origin = (self.origin[0] + dx, self.origin[1] + dy)
                self.redraw()

        def _on_wheel(self, evt):
            up = getattr(evt, "delta", 0) > 0 or getattr(evt, "num", 0) == 4
            old = self.scale
            self.scale = max(MIN_SCALE, min(MAX_SCALE,
                                            old * (1.2 if up else 1 / 1.2)))
            k = self.scale / old
            ox, oy = self.origin
            self.origin = (evt.x - (evt.x - ox) * k, evt.y - (evt.y - oy) * k)
            self._chips.clear()
            self.redraw()
            return "break"

        def _on_motion(self, evt):
            if self._busy or self.origin is None:
                return
            tx, ty = self._tile_at(evt.x, evt.y)
            for r in (self.result or {}).get("panels") or []:
                if (r["x"] <= tx < r["x"] + r["size"]
                        and r["y"] <= ty < r["y"] + r["size"]):
                    self.set_status(
                        "{} lv{} at {},{}: {:.1f} kW base, {} neighbour(s) "
                        "-> {:.1f} kW".format(r["name"], r["level"], r["x"],
                                              r["y"], r["base_kw"],
                                              r["neighbours"],
                                              r["output_kw"]))
                    return

    App().mainloop()


def _symbol_font(image_font, px):
    """A font with the sun symbols: Segoe UI Symbol on Windows, DejaVu Sans
    elsewhere, else Pillow's default."""
    for name in ("seguisym.ttf", "DejaVuSans.ttf", "Symbola.ttf",
                 "Arial Unicode.ttf"):
        try:
            return image_font.truetype(name, px)
        except OSError:
            continue
    try:
        return image_font.load_default(px)
    except TypeError:
        return image_font.load_default()


USAGE = """usage:
  python solar_packing.py                      open the window
  python solar_packing.py --cli TYPE:LEVEL:COUNT ... [options]

  TYPE is normal or advanced, e.g.  normal:1:6 normal:3:1 advanced:1:2

options:
  --time S      time limit in seconds (default {time:g})
  --seeds N     independent searches run side by side (default {seeds})
  --boost P     boost per adjacent panel in percent (default {boost:g})
  --json        print the result as JSON instead of a table
""".format(time=TIME_LIMIT, seeds=SEEDS, boost=DEFAULT_CONTACT * 100)


def _cli(args):
    inv, tlim, seeds, alpha, as_json = {}, TIME_LIMIT, SEEDS, \
        DEFAULT_CONTACT, False
    it = iter(args)
    try:
        for arg in it:
            if arg == "--time":
                tlim = float(next(it))
            elif arg == "--seeds":
                seeds = int(next(it))
            elif arg == "--boost":
                alpha = float(next(it)) / 100.0
            elif arg == "--json":
                as_json = True
            elif arg in ("-h", "--help"):
                print(USAGE)
                return 0
            else:
                key, level, count = arg.split(":")
                if key not in PANELS:
                    raise ValueError("unknown panel type " + repr(key))
                inv.setdefault(key, {})[int(level)] = \
                    inv.get(key, {}).get(int(level), 0) + int(count)
    except (ValueError, StopIteration) as exc:
        print("error: {}\n\n{}".format(exc, USAGE), file=sys.stderr)
        return 2
    say = (lambda text: print(text, file=sys.stderr)) if as_json else print
    out = optimise(inv, time_limit=tlim, alpha=alpha, seeds=seeds,
                   progress=say)
    if as_json:
        import json
        print(json.dumps(out, indent=1))
    else:
        print("\n".join(report_lines(out)))
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] in ("--cli", "-h", "--help"):
        sys.exit(_cli(sys.argv[2:] if sys.argv[1] == "--cli"
                      else sys.argv[1:]))
    main()
