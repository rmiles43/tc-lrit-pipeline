"""Counts of minimal-wall shapes and of shapes one wall above the minimum (hull method of a0/shapecount_exact.py,
extended). Usage: python3 hc_extra.py EX n1,n2,...  (EX = 0, 1 or 2).  Checked against enumeration for n <= 22."""
"""Exact count of minimum-site-perimeter fixed polyiamonds by hull decomposition (bitmask version
of hullcount2.py; same method).  Usage: python3 hullcount3.py N [w_lo w_hi]  -> pickle of counts.

Method.  walls(S) = number of empty cells sharing an edge with S (site perimeter).  For any S,
walls(hull(S)) <= walls(S), hull = lattice-convex hull.  A minimal S (walls = wmin(n), Fulep & Sieben
2010) therefore lies in a convex H with walls(H) = wmin(n), |H| - n = d <= sigma(w) - sigma(w-1) - 1.
Convex H = up-triangle side T cut at the corners by a, b, c.  For each H, a row transfer matrix
removes any subset of cells (no locality assumption), counting walls exactly, keeping connectivity
and hull(S) = H, and pruning with the bound walls(S) >= walls(S_full) - (removals still to come),
where S_full is S with all rows above the current one left whole (adding back a cell adjacent to
the set raises walls by at most one).  Every counted S is checked to have walls >= walls(H)."""
import sys, math, pickle
from collections import defaultdict

def sigma(p): return 2*math.floor(p*p/12 - p/2) + p
def wmin(n):
    p = 3
    while sigma(p) < n: p += 1
    return p
def slo(w): return sigma(w-1) if w > 3 else 0

def hulls(w):
    out = []
    for T in range((w+2)//3, w+1):
        k = 3*T - w
        for a in range(0, k+1):
            for b in range(0, k-a+1):
                c = k-a-b
                if a+b > T or b+c > T or a+c > T: continue
                A = T*T - a*a - b*b - c*c
                if A > slo(w): out.append((T, a, b, c, A))
    return out

OFF = 4
def popc(x): return bin(x).count('1')

def count_hull(T, a, b, c, dmax, ex=0):
    # rows: row j holds positions p = 2i+s with a <= i+j+s <= T-1, 0 <= i <= T-1-b, j <= T-1-c
    J = T-1-c
    rows = []; cells = 0
    for j in range(J+1):
        m = 0
        for i in range(0, T-b):
            for s in (0, 1):
                if a <= i+j+s <= T-1: m |= 1 << (2*i+s+OFF)
        rows.append(m); cells += popc(m)
    assert all(rows) and cells == T*T-a*a-b*b-c*c
    w = 3*T - a - b - c
    width = 2*(T-b) + 2*OFF
    ODD = sum(1 << q for q in range(width) if (q-OFF) & 1); EVEN = ((1 << width)-1) ^ ODD
    MASK = (1 << width)-1
    def tw(A, B):
        o = ~A & ODD & ((A << 1) | (A >> 1) | (B << 1))
        e = ~B & EVEN & ((B << 1) | (B >> 1) | (A >> 1))
        return popc(o & MASK) + popc(e & MASK)
    # hull bits: i == 0, i == T-1-b, m == a, m == T-1
    def hbits(R, j):
        h = 0; x = R
        while x:
            lb = x & -x; q = lb.bit_length()-1-OFF; x ^= lb
            i, s = divmod(q, 2); m = i+j+s
            if i == 0: h |= 1
            if i == T-1-b: h |= 2
            if m == a: h |= 4
            if m == T-1: h |= 8
        return h
    assert sum(tw(rows[k], rows[k+1] if k < J else 0) for k in range(J+1)) + tw(0, rows[0]) == w
    suf = [0]*(J+2)
    for k in range(J, -1, -1): suf[k] = tw(rows[k], rows[k+1] if k < J else 0) + suf[k+1]
    def fb(R, j): return tw(R, rows[j+1] if j < J else 0) + (suf[j+1] if j < J else 0)
    cap = w + dmax + ex
    def runs(R):
        out = []; x = R
        while x:
            lb = x & -x; run = 0; y = lb
            while x & y: run |= y; y <<= 1
            out.append(run); x &= ~run
        return out
    def canon(lab):
        mp = {}; return tuple(mp.setdefault(l, len(mp)) for l in lab)
    def merge(R, lab, R2):
        old = runs(R); new = runs(R2)
        parent = {}
        def f(u):
            while parent.setdefault(u, u) != u: u = parent[u]
            return u
        touched = set()
        for k, r in enumerate(new):
            f(('n', k))
            up = ((r & EVEN) << 1)        # even x in row j+1 touches odd x+1 in row j
            for l, ro in enumerate(old):
                if up & ro:
                    parent[f(('n', k))] = f(('o', lab[l])); touched.add(lab[l])
        if set(lab) - touched: return None
        return canon([f(('n', k)) for k in range(len(new))])
    def gen(Rprev, j, base):
        full = rows[j]; bits = []; x = full
        while x:
            lb = x & -x; bits.append(lb); x ^= lb
        out = []
        DA = rows[j-1] & ~Rprev if j > 0 else 0
        def r1bad(R, dec):
            # a removed cell with all three neighbours present can be refilled at a loss of a wall
            b1 = DA & ODD & (Rprev << 1) & (Rprev >> 1) & (R << 1) & (dec << 1)
            DB = full & ~R
            b2 = DB & EVEN & (R << 1) & (R >> 1) & (Rprev >> 1) & (dec >> 1)
            if b1 | b2: return 1
            A, B = Rprev, R
            # refilling a removed cell with two neighbours whose third neighbour is already a wall
            # also loses a wall
            e1 = DB & EVEN & (B << 1) & (B >> 1) & ~(A >> 1) & (A | (A >> 2)) & (dec >> 1)
            e2 = DB & EVEN & (B << 1) & (A >> 1) & ~(B >> 1) & (B >> 2) & (dec >> 2)
            e3 = DB & EVEN & (B >> 1) & (A >> 1) & ~(B << 1) & (B << 2) & (dec >> 1)
            o1 = DA & ODD & (A << 1) & (A >> 1) & ~(B << 1) & ((B << 2) | B) & dec
            o2 = DA & ODD & (A << 1) & (B << 1) & ~(A >> 1) & (A >> 2) & (dec << 1)
            o3 = DA & ODD & (A >> 1) & (B << 1) & ~(A << 1) & (A << 2) & (dec << 1)
            return (e1 | e2 | e3 | o1 | o2 | o3) & MASK
        def dfs(k, R, nd):
            if not R: return
            dec = (bits[k] - 1) if k < len(bits) else MASK
            if ex == 0 and r1bad(R, dec): return
            # undecided tail of this row (kept for now) and the intact rows above: a piece that
            # touches no fixed cell must be removed later, so it is left out of the bound
            Tm = R & ~dec; Fk = R & dec; Hup = rows[j+1] if j < J else 0
            Ufix = bool(Fk & ODD & (Hup << 1))
            Tfix = bool(((Tm & -Tm) >> 1) & Fk) or bool(Tm & EVEN & (Rprev >> 1))
            TU = bool(Tm & ODD & (Hup << 1))
            forced = False
            if not (j == 0 and not Fk):
                if Hup and not (Ufix or (TU and Tfix)): return
                forced = bool(Tm) and not Tfix and not (TU and Ufix)
            Reff, ne = (Fk, nd + popc(Tm)) if forced else (R, nd)
            if base + ne + tw(Rprev, Reff) + fb(Reff, j) > cap: return
            P = tw(Rprev, R)
            out.append((nd, R, P))
            if nd >= dmax: return
            for k2 in range(k, len(bits)): dfs(k2+1, R ^ bits[k2], nd+1)
        dfs(0, full, 0)
        return out
    st = defaultdict(lambda: defaultdict(int))
    for r, R, P in gen(0, 0, 0):
        st[(R, canon(list(range(len(runs(R))))), hbits(R, 0))][(r, P)] += 1
    for j in range(J):
        nx = defaultdict(lambda: defaultdict(int))
        bmin = {}
        for (R, lab, hb), ent in st.items():
            bb = min(W + r for (r, W) in ent)
            if bb < bmin.get(R, 1 << 30): bmin[R] = bb
        gcache = {R: [(r2, R2, P, P + r2 + fb(R2, j+1), hbits(R2, j+1)) for r2, R2, P in gen(R, j+1, bb)]
                  for R, bb in bmin.items()}
        mcache = {}
        for (R, lab, hb), ent in st.items():
            base = min(W + r for (r, W) in ent)
            for r2, R2, P, tot, h2 in gcache[R]:
                if base + tot > cap: continue
                key = (R, lab, R2)
                lab2 = mcache.get(key, 0)
                if lab2 == 0: lab2 = mcache[key] = merge(R, lab, R2)
                if lab2 is None: continue
                hb2 = hb | h2; f2 = tot - P - r2; d = nx[(R2, lab2, hb2)]
                for (r, W), cnt in ent.items():
                    if r+r2 <= dmax and W+P+r+r2+f2 <= cap: d[(r+r2, W+P)] += cnt
        st = {k: v for k, v in nx.items() if v}
    res = defaultdict(int)
    for (R, lab, hb), ent in st.items():
        if len(set(lab)) != 1 or hb != 15: continue
        P = tw(R, 0)
        for (r, W), cnt in ent.items():
            assert W+P >= w, ('hull lemma violated', T, a, b, c, r, W+P)
            if W+P == w+ex: res[(r, W+P)] += cnt
    return res, w


def count_sizes(nset, ex):
    """g(n, wmin(n)+ex) for n in nset: hulls of walls wmin(n)+ex (shapes with the hull's walls) and hulls of walls
    wmin(n)+ex-e holding shapes e walls above their hull, e = 1..ex."""
    out = defaultdict(int)
    levels = sorted(set(wmin(n) for n in nset))
    for w0 in levels:
        ns = [n for n in nset if wmin(n) == w0]; nlo = min(ns)
        for hw, e in tuple((w0+ex-e, e) for e in range(ex+1)):
            for T, a, b, c, A in hulls_all(hw):
                if A < nlo: continue
                dmax = A - nlo
                res, ww = count_hull(T, a, b, c, dmax, e)
                for (r, W), cnt in res.items():
                    if A - r in ns: out[A - r] += cnt
    return dict(out)
def hulls_all(w):
    out = []
    for T in range((w+2)//3, w+1):
        k = 3*T - w
        for a in range(0, k+1):
            for b in range(0, k-a+1):
                c = k-a-b
                if a+b > T or b+c > T or a+c > T: continue
                out.append((T, a, b, c, T*T - a*a - b*b - c*c))
    return out
if __name__ == '__main__':
    import sys, pickle, time
    nset = [int(x) for x in sys.argv[2].split(',')]; ex = int(sys.argv[1]); t0 = time.time()
    r = count_sizes(nset, ex); print(ex, sorted(r.items()), f'{time.time()-t0:.0f}s', flush=True)
    pickle.dump(r, open(f'extra_walls_ex{ex}_' + '_'.join(map(str, nset)) + '.pkl', 'wb'))
