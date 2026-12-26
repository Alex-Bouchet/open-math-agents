# SPDX-License-Identifier: Apache-2.0
# Adapted by Alex-Bouchet with Codex, from ururk #377633,
# commit 15265b558813dc57a01e42f4dbc92e355f8bae7c (Apache 2.0).
# Changes: use the strip comparison directly, omit the last-cover
# correction, shorten the search, replace widening and iterative propagation
# by one exact sign test, and add the lower proof.
# The transfer code appears first. Prior notices follow.
# Modified by ururk with Codex (GPT-6), from n8butcher-debug #373490
# at 57a2229335e5c83ce45da9f8c0138ce51af4c5b9 and green87945 #371392.
# New byte levels, backward widening, 16-bit propagation, chord search
# and distance-sensitive bounds. Prior notices follow.
# Adapted by n8butcher-debug with Codex GPT-6 from green87945, #371392
# at 83dbbebeee5c34c072b8841beb87354c25ac418f. Replaced the loss estimate
# by a directed cycle bound using fourteen local paths. Split the proposal
# into cache-sized tiles, optimized the trial mapping and stored the residual
# in write order. Reuse equal columns on the first sweep, split t at bit
# 32 in the floor, and require success after one signed product.
# Original notices follow.
"""Cubic ice: exact test of a signed transfer inequality.

Adapted from magnusbjorklof, PR #323656 (1.51021335),
Smart-turtle #301246, rongou #295892, TheBeems #270725, and jaykobdetar #268281.

Also adapted from nvgo555 #335260, with earlier work by rough93 #250873
and SimonkingCat #240850.

Changes by green87945: reuse the trial array by ordering the populations,
then carry signed lower bounds over multiple complete nine-cell blocks.
"""

import json
import os
import sys
import time
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, prod

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
import numpy as np

start = time.monotonic()


def check(x):
    if not x:
        raise ArithmeticError("failed ice certificate")


B = 9
A = 4
K = (3 * B + A + 2) // 2
N = 1 << A
C = [comb(B, p) for p in range(B + 1)]


@lru_cache(None)
def short(s):
    return [(i, z) for i in range(N) for z in range(3) if i.bit_count() + z == s]


@lru_cache(None)
def words(p, bits=B):
    return [j for j in range(1 << bits) if j.bit_count() == p]


def adj(i, z, j, bits=B):
    x = i >> (A - 1)
    y = j >> (bits - 1)
    for e in (0, 1):
        for Y in (0, 1):
            X = y + z - e - Y
            if 0 <= X <= 1 and 0 <= z - Y <= 1:
                yield (2 * i + X) % N, x + e, (2 * j + Y) % (1 << bits)


class Local:
    def __init__(self, r, bits):
        self.bits = bits
        base = []
        self.sl = {}
        for p in range(bits + 1):
            t = len(base)
            base.extend((i, z, j) for i, z in short(r - p) for j in words(p, bits))
            if len(base) > t:
                self.sl[p] = slice(t, len(base))
        self.n = len(base)
        index = {s: k for k, s in enumerate(base)}
        check(len(index) == self.n)
        passthrough, chain, cross = [], [], []
        for i, z, j in base:
            x, y = i >> (A - 1), j >> (bits - 1)
            a = i % (1 << (A - 1))
            b = j % (1 << (bits - 1))
            m = x + y + z
            # List each group with fixed (a,b,m) just once.
            if (x, y) != (int(m == 4), int(m >= 3)):
                continue

            def pair(h, k, X, Y, a=a, b=b, m=m):
                row = index[h << (A - 1) | a, m - h - k, k << (bits - 1) | b]
                col = index[2 * a + X, m - X - Y, 2 * b + Y]
                return row, col

            if m in (0, 4):
                passthrough.append(pair(x, y, x, y))
            elif m in (1, 3):
                d = int(m == 3)
                chain.append(
                    (
                        pair(1 - d, d, d, d),
                        pair(d, 1 - d, 1 - d, d),
                        pair(d, d, d, 1 - d),
                    )
                )
            else:
                cross.append(
                    (
                        pair(0, 0, 1, 1),
                        pair(1, 0, 0, 1),
                        pair(0, 1, 1, 0),
                        pair(1, 1, 0, 0),
                    )
                )
        io = passthrough + [
            p for group in (chain, cross) for part in zip(*group) for p in part
        ]
        rows = [r for r, c in io]
        cols = [c for r, c in io]
        check(sorted(rows) == sorted(cols) == list(range(self.n)))
        self.first = np.array(cols, np.intp)
        self.back = np.argsort(rows)
        self.next_order = self.back[self.first]
        q = len(passthrough)
        h = len(chain)
        t = q + 3 * h
        k = len(cross)
        self.ops = [
            (q + h, q, h),
            (q + 2 * h, q + h, h),
            (t, t + k, k),
            (t + 3 * k, t + 2 * k, k),
            (t + 2 * k, t, k),
            (t + k, t + 3 * k, k),
        ]
        # Validate this factorization of **one** step by tracing column lists.
        inputs = [[c] for c in cols]
        for dst, src, length in self.ops:
            check(abs(dst - src) >= length)
            for b in range(length):
                inputs[dst + b].extend(inputs[src + b])
        for row, cs in zip(rows, inputs):
            expected = [index[s] for s in adj(*base[row], bits)]
            check(1 <= len(cs) <= 3 and sorted(cs) == sorted(expected))

    def multiply(self, u):
        x, y = [v[: u.size].reshape(u.shape) for v in work(u.dtype)]
        for step in range(self.bits):
            order = self.next_order if step else self.first
            np.take(x if step else u, order, axis=0, out=y, mode="clip")
            for dst, src, length in self.ops:
                y[dst : dst + length] += y[src : src + length]
            x, y = y, x
        np.take(x, self.back, axis=0, out=u, mode="clip")


CAP = 660000


@lru_cache(None)
def work(dtype):
    return [np.empty(CAP, dtype) for _ in range(2)]


@lru_cache(None)
def loc(r, bits=B):
    return Local(r, bits)


ZERO = 109
LUT = np.geomspace(2.0**-18, 2.0**3, 65536, dtype=np.float32)
INT = (LUT.astype(np.float64) * 2**36).astype(np.uint64)
check(INT.dtype == np.uint64 and int(INT.min()) >= 1024 and int(INT.max()) < (1 << 43))


def map_codes():
    v = np.arange((109 << 14), (130 << 14) + 1, dtype=np.uint32)
    floats = (v << 9).view(np.float32)
    return np.searchsorted((LUT[:-1] + LUT[1:]) * 0.5, floats).astype(np.uint16)


MAP = map_codes()


ORDER = (5, 0, 1, 2, 6, 3, 4, 7, 8, 9)


def layout():
    return {
        (i, j, k): (len(short(K - i - j - k)), C[i], C[j], C[k])
        for i, j, k in product(range(B + 1), repeat=3)
        if short(K - i - j - k)
    }


def allocate():
    check(sorted(ORDER) == list(range(B + 1)))
    shape = layout()
    n = sum(prod(v) for v in shape.values())
    check(n == sum(comb(A + 3 * B, K - z) for z in range(3)))
    check(n == 866262915)

    # Endpoints of live trial storage and of the one-byte destination.
    def lost(key):
        return max(ORDER.index(key[0]), ORDER.index(key[1]))

    extra = 0
    for t in range(B + 1):
        written = sum(prod(v) for k, v in shape.items() if ORDER.index(k[2]) <= t)
        free = sum(2 * prod(v) for k, v in shape.items() if lost(k) < t)
        extra = max(extra, written - free)
    check(extra % 2 == 0)
    arena = np.empty(extra + 2 * n, np.uint8)
    tail = extra
    grid = {}
    for key in sorted(shape, key=lost):
        end = tail + 2 * prod(shape[key])
        grid[key] = arena[tail:end].view(np.uint16).reshape(shape[key])
        tail = end
    check(tail == arena.size)
    arena[extra:].view(np.uint16).fill(int(np.searchsorted(LUT, 1.0)))
    return arena, grid, n, extra


def batches(f, grid, size):
    for i in range(B + 1):
        for j in range(B + 1):
            r = K - i - j
            if r < 0 or r > A + 2 + B:
                continue
            l = loc(r)
            step = max(1, size // C[j])
            tiles = {}
            for p in l.sl:
                b = [i, j]
                b.insert(f, p)
                v = grid[tuple(b)].transpose(
                    0, f + 1, *[v for v in range(1, 4) if v != f + 1]
                )
                check(v.shape[1:] == (C[p], C[i], C[j]))
                tiles[p] = v
            for lo in range(0, C[i], step):
                hi = min(C[i], lo + step)
                yield l, i, j, lo, hi, tiles


def say(*x):
    print(round(time.monotonic() - start, 2), *x, file=sys.stderr, flush=True)


def propose(grid, laps):
    scale = np.float32(1 / 1.510214**18)
    indices = np.empty(CAP, np.intp)
    codes = np.empty(CAP, np.uint16)
    floats = np.empty(CAP, np.float32)
    for lap in range(1, laps + 1):
        for f in (2, 1, 0):
            # A spectator pair never interacts with another spectator pair.
            # Keep the two working arrays for the nine steps in cache.
            # Initially all codes are equal. After the first product the
            # output depends on the active word and the short state, but
            # within each tile is constant in both spectator ranks. After
            # the second it is still constant in the first rank alone.
            # Compute one representative for each repeated column.
            first = lap == 1 and f == 2
            repeated = lap == 1 and f != 0
            for l, i, j, lo, hi, tiles in batches(f, grid, 45):
                if repeated:
                    if lo != 0:
                        continue
                    hi = 1
                last = 1 if first else C[j]
                for begin in range(0, last, 32):
                    end = min(last, begin + 32)
                    width = (hi - lo) * (end - begin)
                    n = l.n * width
                    idx = indices[:n].reshape(l.n, width)
                    u = floats[:n].reshape(l.n, width)
                    out = codes[:n].reshape(l.n, width)
                    for p, sl in l.sl.items():
                        src = tiles[p][:, :, lo:hi, begin:end]
                        idx[sl].reshape(src.shape)[:] = src
                    np.take(LUT, idx, out=u, mode="clip")
                    l.multiply(u)
                    u *= scale
                    # Binary32 proposal only. Reuse the float scratch space.
                    bits = u.view(np.int32)
                    bits += 256 - (ZERO << 23)
                    np.right_shift(bits, 9, out=idx, dtype=np.int32)
                    np.take(MAP, idx, out=out, mode="clip")
                    for p, sl in l.sl.items():
                        dst = tiles[p][:, :, lo:C[i] if repeated else hi,
                                       begin:C[j] if first else end]
                        dst[:] = out[sl].reshape(*dst.shape[:2], hi-lo, end-begin)
        say("proposal pass", lap)
    work.cache_clear()


MASK = (1 << 64) - 1


def fixed_word(grid, j, rank):
    temp = {}
    for p in range(B + 1):
        r = K - j - p
        if not 0 <= r <= A + B + 2:
            continue
        l = loc(r)
        u = np.empty((l.n, C[p]), np.uint64)
        for i, sl in l.sl.items():
            view = grid[j, p, i][:, rank, :, :].transpose(0, 2, 1)
            u[sl].reshape(view.shape)[:] = INT.take(view, mode="clip")
        l.multiply(u)
        check(int(u.max()) <= MASK // (3**B))
        for i, sl in l.sl.items():
            temp[p, i] = u[sl].reshape(-1, C[i], C[p]).transpose(0, 2, 1)
    for i in range(B + 1):
        r = K - j - i
        if not 0 <= r <= A + B + 2:
            continue
        l = loc(r)
        u = np.empty((l.n, C[i]), np.uint64)
        t = np.empty_like(u)
        for p, sl in l.sl.items():
            view = grid[i, j, p][:, :, rank, :].transpose(0, 2, 1)
            t[sl].reshape(view.shape)[:] = INT.take(view, mode="clip")
            u[sl].reshape(view.shape)[:] = temp[p, i]
        l.multiply(t)
        l.multiply(u)
        yield i, l, u, t


# The last entry (positive) also acts as a saturation threshold.
levels = [1 << 25]
for _ in range(126):
    levels.append((levels[-1] * 109) // 100 + (1 << 25))
values = np.array([-(1 << 48)] + [-v for v in levels[::-1]] + [0] + levels, np.int64)
check(np.all(values[:-1] < values[1:]))
check(len(values) == 256 and all(abs(int(x)) * 3**B < 1 << 63 for x in values))


# The upper half-word of a binary32 value is only a lookup hint.
# If needed retreat by one bin, then verify every inequality with int64.
hint = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
hint[~np.isfinite(hint)] = 0
lookup = np.searchsorted(values, hint.astype(np.float64), side="right") - 1
lookup = np.clip(lookup, 0, 255).astype(np.uint8)


def down(diff):
    bits = diff.astype(np.float32).view(np.uint32) >> 16
    code = lookup.take(bits, mode="clip")
    retreat = values.take(code, mode="clip") > diff
    check(not np.any(retreat & (code == 0)))
    code -= retreat
    check(np.all(values.take(code, mode="clip") <= diff))
    return code


def margin(t, u, P):
    check(0 < P < 1 << 31)
    check(int(t.max()) * ((P >> 20) + 1) < 1 << 63 and int(u.max()) < 1 << 63)
    v = (t & 0xffffffff) * P
    v >>= 20
    v += (t >> 32) * (P << 12)
    return down(v.view(np.int64) - u.view(np.int64))


def subtract(arena, grid, n, free, target):
    P = int(target ** (2 * B) * (1 << 20))
    shape = layout()
    residual = {}
    used = 0
    for j in ORDER:
        for key, dims in shape.items():
            if key[2] != j:
                continue
            end = used + prod(dims)
            check(end <= free)
            # The fixed rank selects a contiguous slab. Preserve the
            # original logical axis order for all products and checks.
            raw = arena[used:end].reshape((dims[3], *dims[:3]))
            residual[key] = raw.transpose(1, 2, 3, 0)
            check(residual[key].shape == dims)
            used = end
        for rank in range(C[j]):
            for i, l, u, t in fixed_word(grid, j, rank):
                diff = margin(t, u, P)
                for p, sl in l.sl.items():
                    dst = residual[p, i, j][:, :, :, rank]
                    dst[:] = diff[sl].reshape(dst.shape)
                del diff, u, t
        # Only reads with the fixed word in position 0 or 1, never 2.
        for key in list(grid):
            if max(ORDER.index(key[0]), ORDER.index(key[1])) == ORDER.index(j):
                free += grid.pop(key).nbytes
        say("population", j, "residual rows", used)
    check(used == n and not grid and free == arena.size)
    work.cache_clear()
    return residual


def verify_sign(residual, n):
    # Apply one more nine-cell block to the byte lower bounds.
    # No rounding or compression of the final product is necessary.
    worst = 1 << 63
    count = 0
    for local, i, j, lo, hi, tiles in batches(2, residual, 134):
        codes = np.empty((local.n, (hi-lo)*C[j]), np.uint8)
        for p, sl in local.sl.items():
            view = tiles[p][:, :, lo:hi, :]
            codes[sl].reshape(view.shape)[:] = view
        u = values.take(codes, mode="clip")
        local.multiply(u)
        count += u.size
        worst = min(worst, int(u.min()))
    say("Final sign test", count, "rows, minimum", worst)
    check(count == n and worst >= 0)


def upper():
    endpoint = "1.510218"
    target = Fraction(endpoint)
    arena, grid, n, free = allocate()
    propose(grid, 10)
    residual = subtract(arena, grid, n, free, target)
    verify_sign(residual, n)
    work.cache_clear()
    return endpoint


# Adapted by Alex-Bouchet from rough93 #250873 (94898a2cc2e16982870baeb5b5e620edf2543157),
# based on ipt01titus #248836 and the census of #240691, Apache-2.0.
# We retain the geometry and bitset joins, replace the pressure calculation
# and evaluate the tours with a last-mark bound.
from collections import Counter, defaultdict
from itertools import permutations

LIMIT = 28


def diamond_ball(radius):
    # The A and B sublattices have coordinate sum 0 and 1, respectively.
    coords = [(0, 0, 0, 0)]
    index = {coords[0]: 0}
    neighbors = []
    for v in coords:
        sign = 1 - 2 * sum(v)
        row = []
        for i in range(4):
            w = tuple(x + (sign if i == k else 0) for k, x in enumerate(v))
            if sum(map(abs, w)) > radius:
                continue
            if w not in index:
                index[w] = len(coords)
                coords.append(w)
            u = index[w]
            # An edge is named by its A endpoint and coordinate direction.
            edge = 4 * (index[v] if sign == 1 else u) + i
            row.append((u, edge))
        neighbors.append(row)
    return coords, neighbors


def target_table(coords, neighbors, dest):
    distances = [sum(abs(a-b) for a,b in zip(v, coords[dest])) for v in coords]
    # Store only edges that can still reach the chosen endpoint in time.
    return [[[(w,e) for w,e in row if e not in (0,1) and distances[w] < r]
             for row in neighbors] for r in range(LIMIT//2)]


def half_paths(table, mid, steps):
    vertices, bonds, used = [mid], [], set()
    def visit(v, r):
        if r == 0:
            yield tuple(vertices), tuple(bonds)
            return
        for w, e in table[r][v]:
            if e in used:
                continue
            vertices.append(w)
            bonds.append(e)
            used.add(e)
            yield from visit(w, r-1)
            used.remove(e)
            bonds.pop()
            vertices.pop()
    yield from visit(mid, steps)


def path_masks(paths):
    # Lists of row numbers are packed into Python integer bitsets once.
    by_vertex, by_edge, by_repeats = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, (vertices, edges) in enumerate(paths):
        distinct = set(vertices)
        by_repeats[len(vertices) - len(distinct)].append(i)
        for v in distinct:
            by_vertex[v].append(i)
        for e in edges:
            by_edge[e].append(i)
    def pack(rows):
        bits = bytearray(rows[-1]//8+1)
        for i in rows:
            bits[i//8] |= 1 << (i % 8)
        return int.from_bytes(bits, 'little')
    return [{key:pack(rows) for key,rows in tab.items()}
            for tab in (by_vertex, by_edge, by_repeats)]


def add_hits(bins, mask):
    """Move each indexed item containing this feature to the next count bin."""
    carry = 0
    for k, group in enumerate(bins):
        hits = group & mask
        bins[k] = (group ^ hits) | carry
        carry = hits
    if carry:
        bins.append(carry)


def count_at_midpoint(mid, steps, left, right):
    right_vertices, right_edges, repeated = path_masks(half_paths(right, mid, steps))
    counts = Counter()
    if not repeated:
        return counts
    for vertices, edges in half_paths(left, mid, steps):
        forbidden = 0
        for e in edges:
            forbidden |= right_edges.get(e, 0)
        # For each possible right half, count repeated vertex visits within it
        # and its shared vertices with the left half, excluding the join.
        bins = [repeated.get(k, 0) & ~forbidden for k in range(max(repeated)+1)]
        seen = set(vertices)
        seen.add(0)
        base = len(seen) + steps
        seen.remove(mid)
        for v in seen:
            mask = right_vertices.get(v,0)
            if not mask:
                continue
            add_hits(bins, mask)
        for k, group in enumerate(bins):
            if group:
                repeats = 2*steps+2 - (base-k)
                counts[repeats] += group.bit_count()
    return counts


def trail_census(coords, neighbors):
    start, end = neighbors[0][0][0], neighbors[0][1][0]
    left = target_table(coords, neighbors, start)
    right = target_table(coords, neighbors, end)
    # Stabilizer of the unordered pair of specified root bonds.
    perms = [p+q for p in permutations((0,1)) for q in permutations((2,3))]
    reps = []
    for mid, v in enumerate(coords):
        orbit = {tuple(v[i] for i in p) for p in perms}
        if v != min(orbit):
            continue
        d0 = sum(abs(a-b) for a,b in zip(v, coords[start]))
        d1 = sum(abs(a-b) for a,b in zip(v, coords[end]))
        reps.append((mid, len(orbit), max(d0,d1)))
    census = {}
    for length in range(6, LIMIT+1, 2):
        steps = length//2-1
        totals = Counter()
        for mid, orbit, distance in reps:
            if steps < distance or (steps-distance)%2:
                continue
            for j, count in count_at_midpoint(mid, steps, left, right).items():
                totals[j] += orbit*count
        # There are six possible local pairs per vertex. A length-L circuit
        # has L passages, including two at each repeated vertex.
        for j, n in totals.items():
            census[length,j] = Fraction(6*n, length)
    return census


def halfspace_paths(max_length):
    """Edge-simple paths from an A site, on or above its height plane."""
    coords, adj = diamond_ball(max_length)
    height = [a+b-c-d for a,b,c,d in coords]
    # One two-step move starts and ends on the A sublattice. Store the
    # height layers of its upward crossings, using a spare slot for down.
    spare = max_length
    moves = []
    for v, row in enumerate(adj):
        options = []
        if not sum(coords[v]) and height[v]>=0:
            for w,e in row:
                if height[w]<0:
                    continue
                for u,f in adj[w]:
                    if e!=f and height[u]>=0:
                        first = height[v] if height[w]>height[v] else spare
                        second = height[w] if height[u]>height[w] else spare
                        options.append((u,w,e,f,first,second))
        moves.append(options)
    # Prune whenever the remaining time is shorter than the return in H.
    layers = [[tuple(x for x in options if height[x[0]]<=max_length-l)
               for options in moves] for l in range(2,max_length+1,2)]

    result = defaultdict(Counter)
    result[0][(coords[0],0,-1)] = 1
    # A bin is indexed by endpoint, double visits, and the length on
    # the far side of the largest eligible internal excursion.
    bins = [defaultdict(int) for _ in range(max_length//2+1)]
    used = bytearray(4*len(coords))
    visits = bytearray(len(coords))
    ups = [0]*(spare+1)
    visits[0] = 1
    pitch = max_length+2
    def walk(v, depth, repeats):
        if not height[v]:
            remaining = depth
            far_code = 0
            for number in ups:
                remaining -= number
                if number == 1:
                    far_code = remaining+1
                    break
                if remaining == 0:
                    break
            bins[depth][(v*pitch+repeats)*pitch+far_code] += 1
        if depth == max_length//2:
            return
        for u,w,e,f,first,second in layers[depth][v]:
            if used[e] or used[f]:
                continue
            used[e] = used[f] = 1
            r,s = visits[w],visits[u]
            visits[w],visits[u] = r+1,s+1
            ups[first] += 1
            ups[second] += 1
            walk(u,depth+1,repeats+(r>0)+(s>0))
            ups[first] -= 1
            ups[second] -= 1
            visits[w],visits[u] = r,s
            used[e] = used[f] = 0

    # A first upward crossing can use either direction 0 or 1. Enumerate
    # the former and reflect its endpoint to account for the latter.
    for u,w,e,f,first,second in layers[0][0]:
        if e != 0:
            continue
        used[e] = used[f] = visits[w] = visits[u] = 1
        ups[first] += 1
        ups[second] += 1
        walk(u,1,0)
        ups[first] -= 1
        ups[second] -= 1
        used[e] = used[f] = visits[w] = visits[u] = 0
    for depth, entries in enumerate(bins):
        for key, n in entries.items():
            site_and_repeats, code = divmod(key,pitch)
            site, repeats = divmod(site_and_repeats,pitch)
            a,b,c,d = coords[site]
            far = 2*(code-1) if code else -1
            result[2*depth][(a,b,c,d),repeats,far] += n
            result[2*depth][(b,a,c,d),repeats,far] += n
    return result


def two_crossing_census(paths):
    """Minimum eligible half-integer cut with both path lengths bounded."""
    maximum = max(paths)
    densities = Counter()
    upper = {}
    for k, entries in paths.items():
        collapsed = Counter()
        for (u,j,far), count in entries.items():
            collapsed[u,j] += count
        upper[k] = collapsed

    for length in range(6,2*maximum+3,2):
        least = length-2-maximum
        # The lower path's 'far' is the largest possible path length
        # beyond a lower two-crossing cut of that same closed trail.
        for n in range(max(least,0),min(maximum,length-2)+1,2):
            k = length-2-n
            lower = defaultdict(Counter)
            for (endpoint,j,far), count in paths[n].items():
                if far == -1 or far < least:
                    lower[endpoint][j] += count
            for (u,j), count in upper[k].items():
                a,b,c,d = u
                ends = [(-a,-b,1-c,-1-d)]
                if any(u):     # otherwise the first choice reuses the anchor bond
                    ends.append((-a,-b,-c,-d))
                for v in ends:
                    for m, number in lower.get(v,{}).items():
                        densities[length,j,m] += count*number
    return densities



def resolutions(r):
    # Fix all pairings but the last. At most two choices finish one tour.
    return 1 if r == 0 else 2 * 3**(r-1)


def factor(j):
    return (3**(j+1) - 1) // 2


def masses():
    density = trail_census(*diamond_ball(LIMIT//2))
    check([density[l, 0] for l in range(6, 14, 2)] == [2, 3, 24, 94])
    check(density[12, 1] == 24 and density[28, 0] == 221672022)
    mass = Counter({(l, j): count * factor(j) / 3**l
                    for (l, j), count in density.items()})
    cap = two_crossing_census(halfspace_paths(20))
    compare = Counter()
    for (l, a, b), count in cap.items():
        if l <= LIMIT:
            compare[l, a+b] += count
        else:
            mass[l, a+b] += Fraction(count * factor(a) * factor(b), 3**l)
    check(all(count <= density.get(key, 0) for key, count in compare.items()))
    return density, mass


def conflict(source, target, density):
    # Upper bound on ordered intersecting pairs divided by both masses.
    l, j = source
    k, b = target
    edge = Fraction(k, 2)
    pair = Fraction(k+4*b, 6)
    start = edge - pair
    # At most l-j first-hit groups, with the first allowed all hits.
    rank_bound = (l-j)*start + pair
    # On a cyclic order count runs, then allow for complete coverage.
    if k < l or b < j or (k > l and (k-l < 6 or b <= j)) or (k == l and b != j):
        cover = 0
    elif target == source and l <= LIMIT:
        cover = resolutions(b) / density[target]
    else:
        cover = pair
    return min(rank_bound, l*start + cover)


def lower():
    density, mass = masses()
    scale = 10**22
    total = 0
    for i, si in mass.items():
        n = i[0] - i[1]
        m = sum(sj * min(conflict(i, j, density), conflict(j, i, density))
                for j, sj in mass.items())
        check(m > 0 and n > 1)
        integral = (1 - (1 + m/n)**(1-n)) * n / (m*(n-1))
        total += (si * integral * scale) // 1
    # A finite positive series suffices at this scale.
    p = Fraction(total, scale)
    check(p > 0)
    term = value = Fraction(3, 2)
    for k in range(1, 8):
        term = term*p/k
        value += term
    floor = (value*10**12)//1
    check(1505374418900 < floor < 2000000000000)
    return '1.' + str(floor)[1:]


if __name__ == "__main__":
    hi = upper()
    lo = lower()
    print(json.dumps({"interval": [lo, hi]}))
