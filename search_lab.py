"""Search and reasoning lab. Run in a fresh folder with Python 3.10+."""
from collections import deque
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path("results")
S, G = (1, 1), (8, 10)
METHODS = ("BFS", "DFS", "A*", "A* FIFO")
EXAMPLE = 9

# %% Maze and graph search
def generate(seed):
    grid = np.zeros((10, 12), dtype=np.int8)
    grid[S], grid[G] = 2, 3
    free = np.flatnonzero(grid == 0)
    rng = np.random.default_rng(seed)
    grid.flat[rng.choice(free, 12, replace=False)] = 1
    return grid


def endpoints(grid):
    assert grid.shape == (10, 12) and np.isin(grid, range(4)).all()
    assert (grid == 1).sum() == 12
    start, goal = [np.argwhere(grid == i).tolist() for i in (2, 3)]
    assert len(start) == len(goal) == 1
    return tuple(start[0]), tuple(goal[0])


def distance(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


def moves(grid, p):
    r, c = p
    for i, j in ((r,c+1), (r+1,c), (r,c-1), (r-1,c)):
        if 0 <= i < 10 and 0 <= j < 12 and grid[i,j] != 1:
            yield i, j


def search(grid, start, goal, method):
    assert method in METHODS
    informed = method.startswith("A")
    serial = count()
    frontier = [] if informed else deque()
    best, parent, expanded = {start: 0}, {start: None}, []

    def push(p, cost):
        if informed:
            h = distance(p, goal)
            tie = h if method == "A*" else 0
            heappush(frontier, (cost+h, tie, next(serial), cost, p))
        else:
            frontier.append((cost, p))

    push(start, 0)
    while frontier:
        if informed:
            *_, cost, p = heappop(frontier)
            if cost != best[p]:
                continue
        elif method == "DFS":
            cost, p = frontier.pop()
        else:
            cost, p = frontier.popleft()
        if p == goal:
            path = []
            while p is not None:
                path.append(p)
                p = parent[p]
            return path[::-1], expanded
        expanded.append(p)
        for q in moves(grid, p):
            if q not in best or (informed and cost + 1 < best[q]):
                best[q], parent[q] = cost + 1, p
                push(q, cost + 1)
    return [], expanded


def oracle(grid, start):
    # Independent synchronous distance relaxation with a blocked rim.
    d = np.full((12, 14), 999)
    inner = d[1:-1, 1:-1]
    inner[start] = 0
    for _ in range(grid.size):
        near = np.minimum.reduce((d[:-2,1:-1], d[2:,1:-1],
                                  d[1:-1,:-2], d[1:-1,2:]))
        new = np.where(grid == 1, 999, np.minimum(inner, near+1))
        if np.array_equal(new, inner):
            return inner.copy()
        inner[:] = new
    raise AssertionError("No fixed point")


def check(grid, start, goal, method, path, seen, opt):
    assert len(set(seen)) == len(seen) and goal not in seen
    assert bool(path) == (opt < 999)
    if path:
        assert path[0] == start and path[-1] == goal
        assert len(path) == len(set(path))
        assert all(b in moves(grid, a) for a, b in zip(path, path[1:]))
        if method != "DFS":
            assert len(path)-1 == opt


# %% Map data and constraint solver
# Mainland South America. Original generalisation in degrees west, north.
# Geography reference: UN Geospatial, South America (2020). Not for navigation.
# Each chain belongs to both regions named in its key. XX denotes exterior.
LINES = """
COXX 78,1.5 77.4,3 77,4 77.6,5.5 77.4,7.2 77.8,8.1 77.3,8.6
 76.8,8 75.5,9.4 75.6,10.5 74.5,11 73,11.3 71.6,12.4 71.4,11.9
COVE 71.4,11.9 72.5,11 73.3,9.2 72.4,8.4 72,7.1 70,7 67.5,6.2
 67.9,5 67.5,3 66.8,2.8 67.1,1.2
VEXX 71.4,11.9 71.9,10.8 71.6,9 71,9.6 71.5,10.8 70,11.5
 69,11.5 68.2,10.5 66,10.6 64.5,10.1 62,10.7 62.5,9.8 60,8.5
VEGY 60,8.5 60.8,8.3 61,7.5 60.3,6.9 61.4,6.2 60.7,5.2
VEBR 60.7,5.2 62,4.1 64,4.2 64.8,2.1 66,1.8 66.9,1 67.1,1.2
GYXX 60,8.5 58.5,7.3 57.2,6
GYSR 57.2,6 57.6,5.1 57.9,4 57.2,3.4 56.5,1.95
GYBR 56.5,1.95 58.5,1.3 59.9,2 59.6,3.9 60.7,5.2
SRXX 57.2,6 55,5.9 54,5.75
SRGF 54,5.75 54.4,4.7 54,3.5 54.6,2.3
SRBR 54.6,2.3 55.8,2.5 56.5,1.95
GFXX 54,5.75 52.4,4.9 51.6,4.2
GFBR 51.6,4.2 52,3.6 52.6,2.2 54.6,2.3
COBR 67.1,1.2 69.9,1.7 70,-0.2 69.4,-1.1 69.95,-4.2
COPE 69.95,-4.2 70.6,-3.7 70.1,-2.5 71.7,-2.2 73.1,-2.4
 74.3,-1 75.2,0
COEC 75.2,0 76.5,0.3 77.3,0.8 78,1.5
ECXX 78,1.5 79.7,0.8 80.9,-1 80.9,-2.2 79.8,-2.3 80.2,-3.4
ECPE 80.2,-3.4 79.4,-4.8 78.5,-4.3 78,-3.3 76,-2.1 75.2,0
PEXX 80.2,-3.4 81.3,-4.7 81,-6 80.2,-6.5 78.6,-9 77,-12
 76.2,-13.6 75.7,-15 73.3,-16.4 71.4,-17.5 70.4,-18.35
PECL 70.4,-18.35 69.5,-17.5
PEBO 69.5,-17.5 69,-16.5 69.4,-15 68.7,-12.5 69.6,-10.95
PEBR 69.6,-10.95 70.6,-11 71.2,-10 72.9,-9.5 73.9,-7.6
 72.8,-5.2 71.8,-4.3 69.95,-4.2
BOBR 69.6,-10.95 69.6,-9.7 67,-11 65.4,-9.8 65.2,-11.7
 63.1,-13 60.4,-13.7 60.2,-16.2 58.4,-16.4 57.5,-18.2 58.2,-20.2
BOPY 58.2,-20.2 59.1,-19.3 61.8,-19.6 62.6,-22.2
BOAR 62.6,-22.2 63.9,-22 64.3,-22.8 65.5,-22.1 66.2,-21.8 67.2,-22.8
BOCL 67.2,-22.8 68.5,-21 68.9,-18.9 69.5,-17.5
PYBR 58.2,-20.2 57.9,-22.1 56.2,-22.3 55.4,-23.9 54.6,-24 54.6,-25.6
PYAR 54.6,-25.6 55.6,-27.3 56.7,-27.5 58.6,-27.3 57.6,-25.3
 60,-23.8 62.6,-22.2
ARBR 54.6,-25.6 53.7,-26.2 53.8,-27.2 55.7,-28.2 57.6,-30.2
ARUY 57.6,-30.2 58.2,-32.4 58.4,-34.5
UYBR 57.6,-30.2 56.4,-30.1 55.2,-31.1 53.5,-32.7 53.4,-33.75
UYXX 53.4,-33.75 54.8,-34.9 56.4,-34.9 58.4,-34.5
BRXX 51.6,4.2 50,2 50.5,0.1 49,-0.2 48.5,-1.4 48,-0.6
 46,-1 44.5,-2.7 41,-2.9 38.5,-3.8 35.2,-5.3 34.8,-7.9
 35.5,-9.2 37.5,-11.4 38.5,-13 39,-15.7 39.7,-18.5
 40.5,-20.6 41,-22 42.2,-23 44,-23 46.5,-24 48.5,-25.6
 48.6,-28.3 50.2,-30 52,-32 53.4,-33.75
ARXX 58.4,-34.5 57,-35.3 56.7,-36.5 57.6,-38.1 60,-39 62,-39
 62.5,-41 65,-40.8 65,-42 63.7,-42.5 65,-43 65.6,-45
 67.5,-46 66.5,-47.3 65.8,-48 68.9,-50.1 69,-51.6 68.4,-52.3
ARCL 68.4,-52.3 71.9,-52 72.5,-50.7 73.5,-49 72,-47 71.6,-44
 72,-42 71.4,-40 71,-37 70.4,-35 70,-33 70.5,-31 69.6,-28
 68.3,-26.7 68.5,-24.5 67.2,-22.8
CLXX 68.4,-52.3 71,-53.7 73.5,-53 75.7,-50.5 74.5,-48 75.5,-46
 73,-44 72.6,-42 73.8,-41 73.4,-38 73.7,-37 72,-34.5
 71.6,-33 71.7,-30 70.5,-27 70.7,-23 70.1,-21 70.4,-18.35
"""
# Joining reversed chains keeps shared boundaries coincident.
lines, adj = {}, {}
for row in LINES.strip().replace("\n ", " ").splitlines():
    key, *xy = row.split()
    a, b = key[:2], key[2:]
    lines[a,b] = [tuple(map(float, p.split(","))) for p in xy]
    adj.setdefault(a, set())
    if b != "XX":
        adj[a].add(b)
        adj.setdefault(b, set()).add(a)
edges = sorted((a,b) for a in adj for b in adj[a] if a < b)
regions = sorted(adj)
assert len(regions) == 13 and len(edges) == 25


def polygon(a):
    parts = [v for k,v in lines.items() if a in k]
    ring = parts.pop()[:]
    while parts:
        seg = next(v for v in parts if ring[-1] in (v[0],v[-1]))
        parts.remove(seg)
        ring += (seg if ring[-1] == seg[0] else seg[::-1])[1:]
    assert ring[0] == ring[-1]
    return ring


MODES = ("Fixed", "MRV", "MRV + degree", "MRV + degree + FC")


def colour(k, mode):
    assert mode in MODES and k > 0
    chosen, log = {}, []
    stats = dict(trials=0, undos=0, cuts=0)

    def visit(dom):
        if not dom:
            return chosen.copy()
        def legal(u):
            used = {chosen[v] for v in adj[u] if v in chosen}
            return [c for c in dom[u] if c not in used]

        def rank(u):
            degree = len(adj[u] & dom.keys()) if "degree" in mode else 0
            return len(legal(u)), -degree, u

        u = min(dom) if mode == "Fixed" else min(dom, key=rank)
        for c in legal(u):
            stats["trials"] += 1
            chosen[u] = c
            log.append(chosen.copy())
            rest = dom.copy()
            del rest[u]
            if mode.endswith("FC"):
                for v in adj[u] & rest.keys():
                    rest[v] = [x for x in rest[v] if x != c]
            if all(rest.values()):
                result = visit(rest)
                if result is not None:
                    return result
            else:
                stats["cuts"] += 1
            del chosen[u]
            stats["undos"] += 1
            log.append(chosen.copy())
        return None
    sol = visit({u: list(range(k)) for u in regions})
    return sol, stats, log


# %% Figures
INK, TEAL, LIGHT = "#142F45", "#007469", "#C7E6E3"
PALETTE = ["#6DCDC0", "#F8BD69", "#A9BCEE", "#F38F83", "#DAB7E5"]
LABELS = dict(AR=(64,-37), BO=(64,-16.8), BR=(51,-10), CL=(70.2,-24),
              CO=(73,4.5), EC=(78.4,-1.6), GF=(53.2,4), GY=(58.9,4.7),
              PE=(75,-9), PY=(58.6,-23), SR=(55.9,4.3), UY=(56,-32.8),
              VE=(66,7.6))


def label(d, pos, value, size, fill=INK, anchor="mm"):
    f = ImageFont.load_default(size=size)
    d.text(pos, str(value), font=f, fill=fill, anchor=anchor)


def board(grid, path, seen):
    im = Image.new("RGB", (816, 680), "white")
    d = ImageDraw.Draw(im)
    def centre(p):
        return p[1]*68+34, p[0]*68+34
    for p in np.ndindex(grid.shape):
        x, y = centre(p)
        fill = INK if grid[p] == 1 else (LIGHT if p in seen else "#EEF3F5")
        d.rounded_rectangle((x-32,y-32,x+32,y+32), 6, fill)
    if len(path) > 1:
        d.line(list(map(centre, path)), TEAL, 13, joint="curve")
        for p in path[1:-1]:
            d.circle(centre(p), 10, TEAL)
    for p, name in zip(endpoints(grid), "SG"):
        d.circle(centre(p), 25, "#F5B648")
        label(d, centre(p), name, 32)
    return im


def atlas(sol):
    im = Image.new("RGB", (1180, 1130), "white")
    d = ImageDraw.Draw(im)
    def xy(w, n):
        return round((83-w)*16), round((14-n)*16)
    for u in regions:
        pts = [xy(*p) for p in polygon(u)]
        fill = PALETTE[sol[u]] if u in sol else "#E8EEF1"
        d.polygon(pts, fill, INK, width=2)
    for u in regions:
        x, y = xy(*LABELS[u])
        if u in ("CL", "GY", "SR", "GF"):
            dx, dy = dict(CL=(-97,0), GY=(10,-104), SR=(62,-103),
                          GF=(112,-78))[u]
            d.line((x, y, x+dx, y+dy), INK, 2)
            d.circle((x,y), 5, INK)
            x, y = x+dx, y+dy-18
        label(d, (x,y), u, 25)
    label(d, (615,668), "MAINLAND SOUTH AMERICA", 28, TEAL, "lm")
    names = ("Argentina Bolivia Brazil Chile Colombia Ecuador French_Guiana "
             "Guyana Peru Paraguay Suriname Uruguay Venezuela").split()
    for i, (u, name) in enumerate(zip(regions, names)):
        x, y = 615+285*(i//7), 729+56*(i%7)
        d.circle((x+17,y), 17, PALETTE[sol[u]] if u in sol else "#E8EEF1")
        if u in sol:
            label(d, (x+17,y), sol[u]+1, 21)
        label(d, (x+45,y), u+"   "+name.replace("_"," "), 23, INK, "lm")
    return im


def panel(grid, runs):
    im = Image.new("RGB", (1720, 1600), "white")
    d = ImageDraw.Draw(im)
    for i, (method, (path, seen)) in enumerate(runs.items()):
        x, y = 10+875*(i%2), 20+770*(i//2)
        label(d, (x,y+24), method, 42, INK, "lm")
        msg = f"{len(path)-1} steps    /    {len(seen)} expansions"
        label(d, (x+815,y+24), msg, 33, TEAL, "rm")
        im.paste(board(grid, path, seen), (x,y+65))
    label(d, (860,1570), "Navy: wall       Mint: expanded       "
          "Grey: unexpanded       Green: returned path", 32)
    return im


# %% Experiments
def timing(fn):
    fn()
    batches = []
    for _ in range(7):
        t = perf_counter_ns()
        for _ in range(20):
            fn()
        batches.append((perf_counter_ns()-t)/20000)
    return round(median(batches), 3)


def export(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def comparison(cases):
    im = Image.new("RGB", (1650, 680), "white")
    d = ImageDraw.Draw(im)
    label(d, (16,42), "Expanded cells across 100 mazes", 42, INK, "lm")
    label(d, (16,104), "Each dot is one maze. The vertical bar marks the median.",
          31, TEAL, "lm")
    for x in range(0,111,10):
        xx = 210+12*x
        d.line((xx,167,xx,600), "#D5E2E3", 2)
        label(d, (xx,640), x, 28)
    for i, m in enumerate(METHODS):
        y = 216+i*107
        label(d, (16,y), m, 32, INK, "lm")
        values = [r["expanded"] for r in cases if r["method"] == m]
        for j, v in enumerate(values):
            d.circle((210+12*v,y+(j*37 % 79)-39), 4, TEAL)
        x = 210+12*median(values)
        d.line((x,y-45,x,y+45), "#BD481E", 7)
        label(d, (1610,y), int(median(values)), 34, INK, "rm")
    return im


def main():
    OUT.mkdir(exist_ok=True)
    grid = generate(EXAMPLE)
    np.save(OUT/"saved_maze.npy", grid)
    np.savetxt(OUT/"saved_maze.txt", grid, fmt="%d")
    grid = np.load(OUT/"saved_maze.npy", allow_pickle=False)
    assert np.array_equal(grid, np.loadtxt(OUT/"saved_maze.txt"))
    cases, runs = [], {}
    for seed in range(100):
        g = grid if seed == EXAMPLE else generate(seed)
        start, goal = endpoints(g)
        opt = int(oracle(g, start)[goal])
        order = seed % len(METHODS)
        for m in METHODS[order:] + METHODS[:order]:
            fun = lambda: search(g, start, goal, m)
            path, seen = fun()
            check(g, start, goal, m, path, seen, opt)
            cases.append(dict(seed=seed, method=m, optimum=opt if path else "",
                              steps=len(path)-1 if path else "",
                              expanded=len(seen), us=timing(fun)))
            if seed == EXAMPLE:
                runs[m] = (path, seen)
                print(cases[-1])
    export("mazes.csv", cases)
    comparison(cases).save(OUT/"expansions.png")
    panel(grid, {m:runs[m] for m in METHODS}).save(OUT/"paths.png")
    for m in METHODS:
        group = [r for r in cases if r["method"] == m and r["steps"] != ""]
        print(m, "solved", len(group), "optimal",
              sum(r["steps"] == r["optimum"] for r in group),
              "median steps / expansions / us",
              [median(r[k] for r in group) for k in ("steps","expanded","us")])

    # An unreachable goal is a separate negative control.
    blocked = grid.copy()
    blocked.fill(0)
    blocked[S], blocked[G] = 2, 3
    blocked[0,:8] = 1
    for pos in moves(blocked, G):
        blocked[pos] = 1
    assert endpoints(blocked) == (S,G) and oracle(blocked,S)[G] == 999
    for m in METHODS:
        assert not search(blocked,S,G,m)[0]

    trials, assignments = [], []
    for k in (3,4,5):
        for mode in MODES:
            fn = lambda: colour(k, mode)
            sol, stats, log = fn()
            assert (sol is None) == (k == 3)
            if sol is not None:
                assert sorted(sol) == regions and all(0 <= c < k for c in sol.values())
                assert all(sol[a] != sol[b] for a,b in edges)
                assignments.append(dict(k=k, mode=mode,
                                        **{u:sol[u]+1 for u in regions}))
            trials.append(dict(k=k, mode=mode, solved=sol is not None,
                               used=len(set((sol or {}).values())),
                               **stats, us=timing(fn)))
            print(trials[-1])
            if mode == MODES[-1] and sol:
                atlas(sol).save(OUT/f"map{k}.png")
    export("colouring.csv", trials)
    export("assignments.csv", assignments)
    export("borders.csv", [dict(a=a,b=b) for a,b in edges])
    print("All checks passed. Results:", OUT.resolve())


if __name__ == "__main__":
    main()




