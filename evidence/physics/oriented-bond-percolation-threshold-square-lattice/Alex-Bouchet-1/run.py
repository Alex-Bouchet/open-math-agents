"""Two-sided bounds for square-lattice oriented bond percolation.

Apache-2.0. Modified by Alex-Bouchet with Codex, gpt-6.
Extinction adapted from MoistGavin #267266 (4d3fb3436e36), including
nikcron #260597 and #260497. Thinning follows mohui666 #373929.
Changes include the projected search, exact scaled-letter construction,
conditional drift test and prefix error budget.

Survival adapted from Cameron-Lyons #332834 (2a4a364f82ff), including
the original kernel and correction data. Earlier sources include
RickyDash 09821606, rongou #295318, TheMemeticist #273163 and Ajaypal260
#286076, lefttosolve2/open-math-agents. Added a hierarchy of left-cone
tests and a reflected finite-seed calculation. See README.md for proofs.
"""
import base64
import json
import lzma
import os
import struct
import sys
from fractions import Fraction
from functools import cache
from math import lcm

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np


def check(condition, location="extinction"):
    if not condition:
        raise ArithmeticError(location)


# Extinction. A binary matrix product has one three-index core per
# position. core[b] is the matrix to use if the bit here is b.

def mix(core, prob):
    return core[0] + prob * (core[1] - core[0])


def drop_advance(t, prob):
    # The two expected future potentials, conditional on the leading bit.
    # Only for the floating-point proposal. check_lower rebuilds exact letters.
    both = prob * (2 - prob)
    drop = t[:-2] + [t[-2] @ mix(t[-1], prob / (1 - prob*(1-prob)))]
    first = mix(t[0], prob)
    advance = []
    for i in range(1, len(t)):
        core = t[i]
        a, b, d = core[0], mix(core, prob), mix(core, both)
        if i == 1:
            y = np.stack([first @ b, first @ d])
        else:
            y = np.stack([np.vstack((a, b)), np.vstack((b, d))])
        if i != len(t) - 1:
            k = y.shape[2]
            z = np.zeros((2, y.shape[1], 2*k), dtype=y.dtype)
            z[0, :, :k] = y[0]
            z[1, :, k:] = y[1]
            y = z
        advance.append(y)
    return drop, advance


def difference(future, current, extra, cap):
    """Clear denominators, take a block sum, and thin whole letters."""
    out = []
    check(len(future) == len(current) >= 2)
    for i, ((x, dx), (y, dy)) in enumerate(zip(future, current, strict=True)):
        a0, a1 = x.shape[1:]
        b0, b1 = y.shape[1:]
        den = lcm(dx, dy, extra.denominator)
        z = np.zeros((2, a0 + b0 + 1, a1 + b1 + 1), dtype=object)
        z[:, :a0, :a1] = x * (den // dx)
        z[:, a0:a0+b0, a1:a1+b1] = y * (den // dy)
        z[:, -1, -1] = den
        if not i:
            check(a0 == b0 == 1)
            z = z[:, 0:1] - z[:, 1:2] + extra.numerator * (z[:, 2:3] // extra.denominator)
        if i == len(future) - 1:
            check(a1 == b1 == 1)
            z = z.sum(axis=2, keepdims=True)
        a, b = cap.numerator, cap.denominator
        z[1] = z[0] * (b-a) + z[1] * a
        z[0] *= b
        out.append((z, den * b))
    return out


def nearest(x):
    return np.frompyfunc(lambda v: int(round(v)), 1, 1)(x)


def digits(x):
    # Signed base 2^26 digits of an arbitrary integer matrix.
    check(x.dtype == object)
    parts = []
    while True:
        t = (x + (1 << 25)) % (1 << 26) - (1 << 25)
        parts.append(t.astype(np.int64))
        x = (x - t) // (1 << 26)
        if not x.any():
            return parts


def multiply(x, y):
    """Exact integer matrix product. Only the small digit products use int64."""
    check(x.ndim == y.ndim == 2 and x.shape[1] == y.shape[0])
    xs, ys = digits(x), digits(y)
    check(x.shape[1] * min(len(xs), len(ys)) * (1 << 50) < (1 << 63))
    out = []
    for i, xi in enumerate(xs):
        for j, yj in enumerate(ys):
            z = np.einsum("ij,jk->ik", xi, yj)
            if i + j == len(out):
                out.append(z)
            else:
                out[i+j] += z
    result = out[-1].astype(object)
    for z in reversed(out[:-1]):
        result = (result << 26) + z.astype(object)
    return result


def squared(x):
    check(x.dtype == object)
    return (x*x).sum()


scale = 1 << 72
inv_scale = 1 << 33
grid = 1 << 26
epsilon = Fraction(1, 65536)


def small(z):
    check(z.dtype == object and abs(z).max() <= 2 * grid)
    return z.astype(np.int64)


def certify_norm(x):
    # x/scale is the high-precision proposal, z/grid its coarse rounding.
    step = scale // grid
    z = small((x + step // 2) // step)
    check(squared(x - step*z.astype(object)) * (1 << 36) < scale**2)
    gram = z @ z.T
    # A proposed square root of the slack in the norm inequality.
    lam, u = np.linalg.eigh(np.eye(len(gram)) * (1.00001*grid**2) - gram)
    w = small(nearest(u * np.sqrt(np.maximum(0, lam))))
    total = gram.astype(object) + (w @ w.T).astype(object)
    check(max(abs(total).sum(axis=1)) <= (grid + grid // 65536)**2)
    return z


def certify_core(g, next_g, m, den):
    """Verify the two changes of basis and their operator norm bounds."""
    check(max(g.shape + next_g.shape) <= 256)
    check(g.shape[0] == g.shape[1] and next_g.shape[0] == next_g.shape[1])
    check(m.shape == (2, len(g), len(next_g)))
    scale_inv = inv_scale * scale
    v = nearest(np.linalg.inv(g.astype(float) / float(scale)) * inv_scale)
    z = multiply(v, g) - scale_inv * np.eye(len(g), dtype=object)
    check(4 * squared(z) <= scale_inv**2)

    # Work with both right-hand sides side by side.
    rhs = multiply(np.vstack(m), next_g)
    rhs = np.hstack(np.split(rhs, 2))
    x = nearest(np.linalg.solve(g.astype(float), rhs.astype(float)) * float(scale / den))
    for _ in range(4):
        residual = scale * rhs - den * multiply(g, x)
        if 4 * squared(v) * squared(residual) * (1 << 38) <= (scale_inv * scale * den)**2:
            return [certify_norm(r) for r in np.hsplit(x, 2)]
        x += nearest((v.astype(float) @ residual.astype(float)) / float(scale_inv * den))
    raise ArithmeticError("change of basis failed")


def cover_prefixes(z, start, c):
    n = len(z)
    rho = 1 + 2 * epsilon
    check(c < 0 and start > 0 and rho**n <= Fraction(4, 3))
    rows = np.array([[grid]], dtype=np.int64)
    for i in range(n+1):
        check(abs(rows).max() <= 2 * grid and rows.shape[1] <= 256)
        limit = ((-c) / (start * rho**(n-i)) - i*epsilon) * grid
        check(limit > 0)
        # At the leaves only the upper side matters.
        if i == n:
            check(rows.shape[1] == 1)
            check(int(rows.max()) < limit)
            return
        # Discard rows strictly below limit. Each such row proves
        # the bound for all possible completions of this prefix.
        l2 = limit**2
        cut = -(-l2.numerator // l2.denominator)
        if cut > (1 << 62):
            return
        rows = rows[(rows*rows).sum(axis=1) >= cut]
        if len(rows) == 0:
            return
        check(i < n and len(rows) <= 100000)
        rows = np.vstack([(np.einsum("ij,jk->ik", rows, x) + grid//2) // grid
                          for x in z[i]])
    raise ArithmeticError("uncovered word")


def check_residual(cores, c):
    # No properties of the proposed bases are assumed.
    g = [nearest(x * float(scale)) for x in propose_bases(cores)]
    check(len(g) == len(cores) + 1 and g[-1].item() == scale)
    z = [certify_core(g[i], g[i+1], m, den)
         for i, (m, den) in enumerate(cores)]
    check(g[0].item() > 0)
    cover_prefixes(z, Fraction(g[0].item(), scale), c)


def check_lower(prob, n, c):
    cap = Fraction(7, 8)
    enter = prob / (1 - prob*(1-prob))
    check(0 < prob < 1 and max(enter, prob*(2-prob)) <= cap)
    k = 1
    u = 1 << 41
    t = []
    for core in propose_potential(n, float(prob)):
        check(core.ndim == 3 and core.shape[:2] == (2, k))
        k = core.shape[2]
        t.append(nearest(core * u))
    check(k == 1 and len(t) == n >= 3)
    # The advance letters only contain p or p(2-p), except for the
    # first letter which combines the head and the next output.
    drop = [(z, u) for z in t[:-2]]
    a, b = enter.numerator, enter.denominator
    drop.append((t[-2] @ (t[-1][0]*(b-a) + t[-1][1]*a), b*u**2))
    p, q = prob.numerator, prob.denominator
    rr = q - p
    lead = rr*t[0][0] + p*t[0][1]
    advance = []
    for i in range(1, n):
        y, z = t[i]
        l, m, h = q*q*y, q*(rr*y+p*z), rr**2*y+(q*q-rr**2)*z
        if i == 1:
            left, right, d = lead @ m, lead @ h, q**3*u**2
        else:
            left, right, d = np.vstack((l,m)), np.vstack((m,h)), q*q*u
        if i < n-1:
            zero = np.zeros_like(left)
            left, right = np.hstack((left,zero)), np.hstack((zero,right))
        advance.append((np.stack((left,right)), d))
    for bit, future in enumerate((drop, advance)):
        current = [(t[0][bit] @ t[1], u**2)] + [(z, u) for z in t[2:]]
        reward = -1 if bit == 0 else Fraction(1, 2)
        check_residual(difference(future, current, reward - c, cap), c)


# Everything below this line up to the driver is numerical search.
# These routines only propose a finite list of integers for the verifier.

def propose_bases(cores):
    """Fit quadratic bounds to both continuations, working from the right."""
    mats = [m.astype(float) / float(den) for m, den in cores]
    # Precondition using a Markov distribution on prefixes.
    f = [np.eye(1)]
    y0 = y1 = np.eye(1) * np.sqrt(0.5)
    for a0, a1 in mats[:-1]:
        def advance(x, u, v):
            stack = np.vstack((np.sqrt(u)*(y0 @ x), np.sqrt(v)*(y1 @ x)))
            return np.linalg.qr(stack, mode="r")
        y0, y1 = advance(a0, 0.8, 0.4), advance(a1, 0.2, 0.6)
        _, values, axes = np.linalg.svd(np.vstack([y0, y1]), full_matrices=True)
        values = np.pad(values, (0, len(axes) - len(values)))
        f.append(np.maximum(values, values[0]*1.e-8 + 1.e-16)[:, None] * axes)

    h = np.eye(1)
    out = [h]
    for i in reversed(range(len(mats))):
        x, y = f[i] @ (mats[i] @ h)
        a0, a1 = x @ x.T, y @ y.T
        lam, u = np.linalg.eigh(a1 - a0)
        upper = a0 + (u * np.maximum(lam, 0)) @ u.T
        upper += 1.e-6 * np.trace(upper) * np.eye(len(upper))
        h = np.linalg.solve(f[i], np.linalg.cholesky(upper))
        out.append(h)
    return out[::-1]


def total(*products):
    """Sum of equal-length matrix products by block direct sum."""
    ans = []
    for i, cores in enumerate(zip(*products)):
        if i == 0:
            z = np.concatenate(cores, axis=2)
        elif i == len(products[0]) - 1:
            z = np.concatenate(cores, axis=1)
        else:
            z = np.zeros((2, sum(x.shape[1] for x in cores), sum(x.shape[2] for x in cores)))
            j = k = 0
            for x in cores:
                a0, a1 = x.shape[1:]
                z[:, j:j+a0, k:k+a1] = x
                j += a0
                k += a1
        ans.append(z)
    return ans


def combine_transitions(drop, advance):
    # Prepend the bit which selects the two branches.
    joined = total(drop, advance)
    d = drop[0].shape[2]
    first = np.zeros((2, 2, joined[0].shape[2]))
    first[:, 0, :d] = drop[0][:, 0]
    first[:, 1, d:] = advance[0][:, 0]
    return [np.eye(2).reshape(2, 1, 2), first] + joined[1:]


def compress(t, rank):
    """Tensor train rounding with Bernoulli weights."""
    weights = np.sqrt([1 - 0.275, 0.275])[:, None, None]
    x = list(t)
    for i in reversed(range(1, len(t))):
        l = x[i].shape[1]
        orth, tri = np.linalg.qr((x[i]*weights).transpose(0, 2, 1).reshape(-1, l))
        x[i] = orth.reshape(2, -1, orth.shape[1]).transpose(0, 2, 1) / weights
        x[i-1] = x[i-1] @ tri.T
    for i in range(len(t)-1):
        m = x[i].shape[2]
        u, s, v = np.linalg.svd((x[i]*weights).reshape(-1, m), full_matrices=False)
        r = min(rank, max(1, int(sum(s > 1.e-13))))
        x[i] = u[:, :r].reshape(2, -1, r) / weights
        x[i+1] = (s[:r, None]*v[:r]) @ x[i+1]
    return x


def sweep(terms, t, weights):
    """Compress a sum by projecting onto the preceding right bases,
    then orthonormalizing updated left bases.
    """
    cores = list(zip(*terms))
    right = np.eye(1)
    env = [np.eye(1)] * len(terms)
    suffix = [None] * len(t)
    for i in reversed(range(1, len(t))):
        x = t[i] @ right
        ortho, r = np.linalg.qr((x*weights).transpose(0, 2, 1).reshape(-1, x.shape[1]))
        right = r.T
        v = ortho.reshape(2, -1, ortho.shape[1]) * weights
        env = [((a @ b) @ v).sum(axis=0) for a, b in zip(cores[i], env)]
        suffix[i] = env
    left = [np.eye(1)] * len(terms)
    out = []
    for i in range(len(t)-1):
        m0 = [u @ x for u, x in zip(left, cores[i])]
        n = m0[0].shape[1]
        z = sum(u @ v for u, v in zip(m0, suffix[i+1]))
        ortho, _ = np.linalg.qr((z*weights).reshape(2*n, -1))
        u = ortho.reshape(2, n, ortho.shape[1])
        out.append(u / weights)
        z = (u*weights).transpose(0, 2, 1)
        left = [(z @ v).sum(axis=0) for v in m0]
    out.append(sum(u @ x for u, x in zip(left, cores[-1])))
    return out



def projected(t, prob, count, rank):
    ones = [np.ones((2, 1, 1))] * (len(t)-1)
    reward = np.array([-1., .5]).reshape(2, 1, 1)
    weights = np.sqrt([1 - .275, .275])[:, None, None]
    for step in range(count):
        y = combine_transitions(*drop_advance(t, prob))
        v = np.ones((1, 1))
        for core in y:
            v = v @ core[1]
        terms = [y, [reward - (v.item() + 0.5)] + ones]
        if step in (0,3,8,16,35,64,110):
            t = compress(total(*terms), rank)
        else:
            t = sweep(terms, t, weights)
    return t


def propose_potential(n, prob):
    """Relative value iteration with extrapolation and increasing ranks."""
    ones = [np.ones((2, 1, 1))] * (n-1)
    t = [np.zeros((2, 1, 1))] + ones
    reward = np.array([-1., .5]).reshape(2, 1, 1)
    stages = [(14,450,0.), (18,200,1.0), (22,175,1.15), (26,149,1.4),
              (30,125,1.55), (37,109,1.75), (44,144,0.)]
    for rank, count, factor in stages:
        old = t
        for _ in range(count if rank < 30 else 3):
            y = combine_transitions(*drop_advance(t, prob))
            v = np.ones((1, 1))
            for core in y:
                v = v @ core[1]
            t = compress(total(y, [reward - (v.item() + 0.5)] + ones), rank)
        if rank >= 30:
            t = projected(t, prob, count-3, rank)
        if factor:
            t = compress(total([t[0]*(1 + factor)] + t[1:],
                               [old[0]*(-factor)] + old[1:]), rank)
    return projected(t, prob, 175, 80)


# Survival. All the integer coefficients are from #332834.
P = Fraction("6491/10000")
DEPTH, LEFT = 2, 7
RD, D = 1 << 28, 1 << 48
S = RD * D
H = P.denominator**2
B, M = H**2, H**9
R = (103869650, 126196919, 128546493, 133056203, 134440867, 134246035, 134217728)
W = (RD, 140227421, 397391537, 648742691, 908977685, 1179441019, 1447634723)
TAIL = (165852850683904, 9390874689536, 568328192)
J = [
    -903872512,
    -89156222976,
    886477684736,
    6798726660096,
    8537663078400,
    -969442066432,
    -8393759653888,
    -5657311838208,
    -1053076488192,
    -57424216064,
    -11212423168,
]
CORE = [[[0, 0, 0, 0, 0, 0],
  [0, 182226858217104, 20715672266976, 691929288358, 3787, 0],
  [0, 20715672266976, 188083186238924, 276119161608, 268266475002, 95320801280],
  [0, 691929288358, 276119161608, 173287985102788, 10477745541295, 19150143488],
  [0, 3787, 268266475002, 10477745541295, 165184195147827, 9435667759104],
  [0, 0, 95320801280, 19150143488, 9435667759104, 165761740963840]],
 [[70165674305171, 33996, 13202, 3806, 0, 0],
  [33996, 152504076067628, 5618320185272, 2107330225061, 56263037927, 0],
  [13202, 5618320185272, 165893196388194, 8346380152760, 1028632308863, 205111951360],
  [3806, 2107330225061, 8346380152760, 167827730748599, 8987160064440, -15146680320],
  [0, 56263037927, 1028632308863, 8987160064440, 166354759439141, 9468630794240],
  [0, 0, 205111951360, -15146680320, 9468630794240, 165823922569216]],
 [[192868282784175, 6306979197672, 13194, 3806, 0, 0],
  [6306979197672, 140538454295019, 7361611947464, 892910637206, 84849638389, 0],
  [13194, 7361611947464, 165826514461954, 8405340490340, 148868931453, 1483735040],
  [3806, 892910637206, 8405340490340, 166850283491721, 9536538694782, -92274688],
  [0, 84849638389, 148868931453, 9536538694782, 166276205157794, 9403681996800],
  [0, 0, 1483735040, -92274688, 9403681996800, 165828638015488]],
 [[205462442055877, 8515227119608, 756108273679, 96044407405, 0, 0],
  [8515227119608, 133282324025593, 7445626374039, 1090735564528, 69477508099, 0],
  [756108273679, 7445626374039, 157783604418940, 12684594600025, 162472320449, 1350565888],
  [96044407405, 1090735564528, 12684594600025, 164053317524707, 9549005919726, 11946426368],
  [0, 69477508099, 162472320449, 9549005919726, 166366111271205, 9402503397376],
  [0, 0, 1350565888, 11946426368, 9402503397376, 165832783036416]],
 [[42271512237844, 855345193, 469053453, 171716572, 0, 0],
  [855345193, 156472538561789, 9326269454358, 3461553026753, 52658942936, 0],
  [469053453, 9326269454358, 168027310810973, 7816090635494, 1844376190461, 232783872],
  [171716572, 3461553026753, 7816090635494, 169007610319162, 8394277767817, 208192667648],
  [0, 52658942936, 1844376190461, 8394277767817, 166278744694290, 9474874015744],
  [0, 0, 232783872, 208192667648, 9474874015744, 165756963651584]],
 [[107144879935336, 4563980845595, 2176785109966, 539506953794, 0, 0],
  [4563980845595, 144306837114681, 9068630883976, 3349425089723, 3787, 0],
  [2176785109966, 9068630883976, 149645449976189, 17169435612851, 1335409148857, 27891073024],
  [539506953794, 3349425089723, 17169435612851, 161716510027780, 9087598858544, 57140051968],
  [0, 3787, 1335409148857, 9087598858544, 166273790987350, 9481949806592],
  [0, 0, 27891073024, 57140051968, 9481949806592, 165746104598528]],
 [[194195841530076, 9490572279279, 731213999357, 122613683625, 0, 0],
  [9490572279279, 137341572833711, 5961589905121, 1831555531500, 96138200089, 0],
  [731213999357, 5961589905121, 158277390657195, 13013019793302, 261420981470, 4991221760],
  [122613683625, 1831555531500, 13013019793302, 163510777881870, 9804194289669, 19604176896],
  [0, 96138200089, 261420981470, 9804194289669, 166105715131404, 9441928806400],
  [0, 0, 4991221760, 19604176896, 9441928806400, 165797800443904]],
 [[206706121656956, 11193408229170, 3222065269296, 113939767111, 0, 0],
  [11193408229170, 133840079540803, 6941821641137, 2349661227402, 28327255975, 0],
  [3222065269296, 6941821641137, 154066277268202, 15317031081129, 268689215187, 1485832192],
  [113939767111, 2349661227402, 15317031081129, 161567431730943, 10089438441748, 200278016],
  [0, 28327255975, 268689215187, 10089438441748, 165997746861893, 9437430415360],
  [0, 0, 1485832192, 200278016, 9437430415360, 165802667933696]],
 [[20119566490, 13475766104, 7389909013, 2705399504, 0, 0],
  [13475766104, 183290935092475, 7345285643200, 2689064194077, 3787, 0],
  [7389909013, 7345285643200, 180475005051603, 4172369826239, 268266475002, 95320801280],
  [2705399504, 2689064194077, 4172369826239, 168828494268426, 10477745541295, 19150143488],
  [0, 3787, 268266475002, 10477745541295, 165184195147827, 9435667759104],
  [0, 0, 95320801280, 19150143488, 9435667759104, 165761740963840]],
 [[74715256962754, 2283910106947, 1252463130993, 458519098203, 0, 0],
  [2283910106947, 155465618868863, 5825474743740, 2183168243105, 56263037927, 0],
  [1252463130993, 5825474743740, 158851659091700, 12532346649760, 1028632308863, 205111951360],
  [458519098203, 2183168243105, 12532346649760, 164786833562662, 8987160064440, -15146680320],
  [0, 56263037927, 1028632308863, 8987160064440, 166354759439141, 9468630794240],
  [0, 0, 205111951360, -15146680320, 9468630794240, 165823922569216]],
 [[193062499626088, 8746371887512, 13221, 3806, 0, 0],
  [8746371887512, 138617970759865, 4382021971552, 1581601725291, 84849638389, 0],
  [13221, 4382021971552, 163245988832206, 9837063584314, 148868931453, 1483735040],
  [3806, 1581601725291, 9837063584314, 165534082504639, 9536538694782, -92274688],
  [0, 84849638389, 148868931453, 9536538694782, 166276205157794, 9403681996800],
  [0, 0, 1483735040, -92274688, 9403681996800, 165828638015488]],
 [[205428994111618, 11818322153839, 1178771504019, 213968713929, 0, 0],
  [11818322153839, 134756035501074, 5574217171508, 1300350836742, 69477508099, 0],
  [1178771504019, 5574217171508, 154383709013733, 14892764984771, 162472320449, 1350565888],
  [213968713929, 1300350836742, 14892764984771, 162554842578277, 9549005919726, 11946426368],
  [0, 69477508099, 162472320449, 9549005919726, 166366111271205, 9402503397376],
  [0, 0, 1350565888, 11946426368, 9402503397376, 165832783036416]],
 [[43504171403401, 938300666, 514545014, 188370752, 0, 0],
  [938300666, 156404947944888, 8883495618699, 3299456231039, 52658942936, 0],
  [514545014, 8883495618699, 162441688005951, 10445484141816, 1844376190461, 232783872],
  [188370752, 3299456231039, 10445484141816, 166599973956441, 8394277767817, 208192667648],
  [0, 52658942936, 1844376190461, 8394277767817, 166278744694290, 9474874015744],
  [0, 0, 232783872, 208192667648, 9474874015744, 165756963651584]],
 [[106921287825078, 4793982070567, 2088668195490, 338103379656, 0, 0],
  [4793982070567, 143234538941633, 9561353826117, 3547246562292, 3787, 0],
  [2088668195490, 9561353826117, 149171001220247, 16950053297579, 1335409148857, 27891073024],
  [338103379656, 3547246562292, 16950053297579, 161851051372716, 9087598858544, 57140051968],
  [0, 3787, 1335409148857, 9087598858544, 166273790987350, 9481949806592],
  [0, 0, 27891073024, 57140051968, 9481949806592, 165746104598528]],
 [[192357880380484, 9434329892218, 581838319830, 149060438442, 0, 0],
  [9434329892218, 136131185766839, 4786002163962, 1778321302999, 96138200089, 0],
  [581838319830, 4786002163962, 155887012122708, 14165394359156, 261420981470, 4991221760],
  [149060438442, 1778321302999, 14165394359156, 162605683214483, 9804194289669, 19604176896],
  [0, 96138200089, 261420981470, 9804194289669, 166105715131404, 9441928806400],
  [0, 0, 4991221760, 19604176896, 9441928806400, 165797800443904]],
 [[204649368171844, 13134445893459, 2426024244785, 7281147064, 0, 0],
  [13134445893459, 130788489826009, 6407135061452, 2355040257540, 28327255975, 0],
  [2426024244785, 6407135061452, 152557690862697, 16049061560892, 268689215187, 1485832192],
  [7281147064, 2355040257540, 16049061560892, 161111931462460, 10089438441748, 200278016],
  [0, 28327255975, 268689215187, 10089438441748, 165997746861893, 9437430415360],
  [0, 0, 1485832192, 200278016, 9437430415360, 165802667933696]],
 [[5634245321753, 488364033215, 13208, 3806, 0, 0],
  [488364033215, 185022402736210, 18211954909966, 2676626569357, 3787, 0],
  [13208, 18211954909966, 183737096869293, -443785708914, 268266475002, 95320801280],
  [3806, 2676626569357, -443785708914, 171795787398193, 10477745541295, 19150143488],
  [0, 3787, 268266475002, 10477745541295, 165184195147827, 9435667759104],
  [0, 0, 95320801280, 19150143488, 9435667759104, 165761740963840]],
 [[75902776736588, 974665857485, 534492597026, 195674472789, 0, 0],
  [974665857485, 155356721377236, 7151258875859, 2668529712853, 56263037927, 0],
  [534492597026, 7151258875859, 158935524794076, 10998915380570, 1028632308863, 205111951360],
  [195674472789, 2668529712853, 10998915380570, 165788390329511, 8987160064440, -15146680320],
  [0, 56263037927, 1028632308863, 8987160064440, 166354759439141, 9468630794240],
  [0, 0, 205111951360, -15146680320, 9468630794240, 165823922569216]],
 [[194117555417190, 8243581790605, 22045243991, 8070628087, 0, 0],
  [8243581790605, 140276784728278, 5391000750658, 1773338897896, 84849638389, 0],
  [22045243991, 5391000750658, 165758418482653, 8393963591774, 148868931453, 1483735040],
  [8070628087, 1773338897896, 8393963591774, 166491571176700, 9536538694782, -92274688],
  [0, 84849638389, 148868931453, 9536538694782, 166276205157794, 9403681996800],
  [0, 0, 1483735040, -92274688, 9403681996800, 165828638015488]],
 [[206109135085598, 10550236777581, 1107558828385, 298398291515, 0, 0],
  [10550236777581, 134612175435366, 6181368030862, 1130294203884, 69477508099, 0],
  [1107558828385, 6181368030862, 154412620232767, 14593541102971, 162472320449, 1350565888],
  [298398291515, 1130294203884, 14593541102971, 162675350439378, 9549005919726, 11946426368],
  [0, 69477508099, 162472320449, 9549005919726, 166366111271205, 9402503397376],
  [0, 0, 1350565888, 11946426368, 9402503397376, 165832783036416]],
 [[41641818884306, 33958, 13205, 3806, 0, 0],
  [33958, 155918083254729, 9572374935308, 3551650739531, 52658942936, 0],
  [13205, 9572374935308, 164887548720985, 8857640761358, 1844376190461, 232783872],
  [3806, 3551650739531, 8857640761358, 167500952172900, 8394277767817, 208192667648],
  [0, 52658942936, 1844376190461, 8394277767817, 166278744694290, 9474874015744],
  [0, 0, 232783872, 208192667648, 9474874015744, 165756963651584]],
 [[107261555385281, 4898490585857, 2215484355515, 494478745154, 0, 0],
  [4898490585857, 143783921618677, 9397012866122, 3503508301360, 3787, 0],
  [2215484355515, 9397012866122, 148801678434062, 17024190955978, 1335409148857, 27891073024],
  [494478745154, 3503508301360, 17024190955978, 162018752783273, 9087598858544, 57140051968],
  [0, 3787, 1335409148857, 9087598858544, 166273790987350, 9481949806592],
  [0, 0, 27891073024, 57140051968, 9481949806592, 165746104598528]],
 [[193750252561091, 8593710941276, 987276641799, 113142184486, 0, 0],
  [8593710941276, 137457218549667, 4931183369934, 1941221380183, 96138200089, 0],
  [987276641799, 4931183369934, 157006399788082, 13709682999290, 261420981470, 4991221760],
  [113142184486, 1941221380183, 13709682999290, 162953271892940, 9804194289669, 19604176896],
  [0, 96138200089, 261420981470, 9804194289669, 166105715131404, 9441928806400],
  [0, 0, 4991221760, 19604176896, 9441928806400, 165797800443904]],
 [[204291186307689, 11303090439220, 3428520458500, 5290, 0, 0],
  [11303090439220, 133747692860292, 5971641273565, 2425501463015, 28327255975, 0],
  [3428520458500, 5971641273565, 152657549996054, 16200650252006, 268689215187, 1485832192],
  [5290, 2425501463015, 16200650252006, 161131034879165, 10089438441748, 200278016],
  [0, 28327255975, 268689215187, 10089438441748, 165997746861893, 9437430415360],
  [0, 0, 1485832192, 200278016, 9437430415360, 165802667933696]],
 [[1057272995046, 365357741573, 13209, 3806, 0, 0],
  [365357741573, 179934374159308, 8996716098663, 3293642792971, 3787, 0],
  [13209, 8996716098663, 178891154491734, 3190936990481, 268266475002, 95320801280],
  [3806, 3293642792971, 3190936990481, 169018535874302, 10477745541295, 19150143488],
  [0, 3787, 268266475002, 10477745541295, 165184195147827, 9435667759104],
  [0, 0, 95320801280, 19150143488, 9435667759104, 165761740963840]],
 [[75783667529004, 2533387296827, 1359419285745, 474106148435, 0, 0],
  [2533387296827, 154951208590226, 6121738717212, 2296342462418, 56263037927, 0],
  [1359419285745, 6121738717212, 157320038958083, 13126203535099, 1028632308863, 205111951360],
  [474106148435, 2296342462418, 13126203535099, 164536653018827, 8987160064440, -15146680320],
  [0, 56263037927, 1028632308863, 8987160064440, 166354759439141, 9468630794240],
  [0, 0, 205111951360, -15146680320, 9468630794240, 165823922569216]],
 [[193476206775854, 9691851738932, 13232, 3806, 0, 0],
  [9691851738932, 139313865427935, 3965772338062, 1527999771394, 84849638389, 0],
  [13232, 3965772338062, 161866116623778, 10707969110485, 148868931453, 1483735040],
  [3806, 1527999771394, 10707969110485, 164988643615280, 9536538694782, -92274688],
  [0, 84849638389, 148868931453, 9536538694782, 166276205157794, 9403681996800],
  [0, 0, 1483735040, -92274688, 9403681996800, 165828638015488]],
 [[205304643137871, 12805144973688, 1516139823806, 80994932133, 0, 0],
  [12805144973688, 135129638230002, 5255920476032, 1311419005867, 69477508099, 0],
  [1516139823806, 5255920476032, 153462102970861, 15434867029970, 162472320449, 1350565888],
  [80994932133, 1311419005867, 15434867029970, 162180034586849, 9549005919726, 11946426368],
  [0, 69477508099, 162472320449, 9549005919726, 166366111271205, 9402503397376],
  [0, 0, 1350565888, 11946426368, 9402503397376, 165832783036416]],
 [[44645044851603, 94056076591, 35238494178, 3806, 0, 0],
  [94056076591, 156412925939404, 9467967449011, 3443971351899, 52658942936, 0],
  [35238494178, 9467967449011, 162364939595320, 9909544426316, 1844376190461, 232783872],
  [3806, 3443971351899, 9909544426316, 166848466622948, 8394277767817, 208192667648],
  [0, 52658942936, 1844376190461, 8394277767817, 166278744694290, 9474874015744],
  [0, 0, 232783872, 208192667648, 9474874015744, 165756963651584]],
 [[106255419828798, 6137540073184, 1943383307724, 47476795662, 0, 0],
  [6137540073184, 143016964839635, 9905209294294, 3759033392150, 3787, 0],
  [1943383307724, 9905209294294, 149159928018868, 16930453739409, 1335409148857, 27891073024],
  [47476795662, 3759033392150, 16930453739409, 162122194109907, 9087598858544, 57140051968],
  [0, 3787, 1335409148857, 9087598858544, 166273790987350, 9481949806592],
  [0, 0, 27891073024, 57140051968, 9481949806592, 165746104598528]],
 [[192813587823021, 8812071790111, 1531474423447, 28589382202, 0, 0],
  [8812071790111, 137447748216765, 4772888767080, 1734466386349, 96138200089, 0],
  [1531474423447, 4772888767080, 154976382329501, 14801371994692, 261420981470, 4991221760],
  [28589382202, 1734466386349, 14801371994692, 162273405929747, 9804194289669, 19604176896],
  [0, 96138200089, 261420981470, 9804194289669, 166105715131404, 9441928806400],
  [0, 0, 4991221760, 19604176896, 9441928806400, 165797800443904]],
 [[201629615966576, 14630138841266, 2338709373833, 3806, 0, 0],
  [14630138841266, 131194874018246, 6633670075667, 2350043374912, 28327255975, 0],
  [2338709373833, 6633670075667, 152156595484884, 16458746350014, 268689215187, 1485832192],
  [3806, 2350043374912, 16458746350014, 160980160429108, 10089438441748, 200278016],
  [0, 28327255975, 268689215187, 10089438441748, 165997746861893, 9437430415360],
  [0, 0, 1485832192, 200278016, 9437430415360, 165802667933696]]]

def w(i):
    return W[i] if i < 7 else RD * i - 162978213


def kernel(e, i, j):
    if min(i, j) < 0:
        return 0
    if max(i, j) < 6:
        return CORE[e][i][j]
    d = abs(i - j)
    return TAIL[d] if d < 3 else 0


def entry(e, i, j):
    """S times the operator I - L K_e."""
    a, b = R[min(i, 6)], R[min(i + 1, 6)]
    return (
        S * (i == j)
        - (a + b) * kernel(e, i, j)
        + a * kernel(e, i - 1, j)
        + b * kernel(e, i + 1, j)
    )


@cache
def stencil(e, i):
    return tuple((j, v) for j in range(max(0, i - 6), i + 7) if (v := entry(e, i, j)))


def extend(row, e):
    """Multiply a finite row on the right by S A_e, without truncation."""
    n = len(row)
    result = [0] * max(n + 3, 9)
    for i, a in enumerate(row):
        if a:
            for j, b in stencil(e, i):
                result[j] += a * b
    return result


def validate_operators():
    check(0 < P < 1 and min(R) > 0 and min(map(w, range(1, 8))) > 0, "parameters")
    check(not any(CORE[0][0]), "empty word")
    for e in range(32):
        k = CORE[e]
        check(k == [list(c) for c in zip(*k, strict=True)], "symmetric kernel")
        # Check the two types of generator. Rays longer than 16 agree here.
        for t in range(17):
            v = [1 if not t else w(1)] + [5*w(j) if j <= t else 0 for j in range(1, 17)]
            y = [sum(a * v[j] for j, a in stencil(e, i)) for i in range(11)]
            check(min(y) >= 0 and 5*y[0] >= y[1], ("cone", e, t))
            for i in range(1, 10):
                check(y[i] * w(i + 1) >= y[i + 1] * w(i), ("ratios", e, t, i))
    c = {d: entry(0, 10, 10 + d) for d in range(-3, 4)}
    check(sum(c.values()) == S and min(c.values()) >= 0, "tail")
    for t, coeff in c.items():
        check(coeff == c[-t], "bulk symmetry")
        check(
            coeff * w(10 + t) * w(11)
            + RD**2 * sum(d * cv for d, cv in c.items() if d < t)
            >= 0,
            ("moving cut", t),
        )
    # The last column starts at o. Here it is simpler to propagate from
    # the left using 1^T A_e = 1^T - r_0 o^T K_e.
    loss = [0] * 6
    for h, e in enumerate((1, 2, 4, 8, 16)):
        loss = extend(loss, e)
        for j in range(6):
            loss[j] += S**h * R[0] * CORE[e][0][j]
    check(1_000_000 * loss[0] > 330320 * S**5 and loss[0] <= S**5, "singleton")
    print("Survival lower bound", Fraction(loss[0], S**5), file=sys.stderr)


def channel():
    """Two generations scanned one index at a time. U has scale B, pi scale M."""
    num, den = P.numerator, P.denominator

    def child(pair, bit):
        z = pair.bit_count()
        dry = (den - num)**z * den**(2 - z)
        return H - dry if bit else dry

    def edges(pair, s):
        for t in (0, 1):
            for b in (0, 1):
                f = 16*t + 2*(s & 7) + b
                e = 2*(s & 15) + b
                mass = child(pair, t) * child(2*(s >> 4) + t, b)
                if mass:
                    yield f, e, mass

    U = [[list(edges(ab, s)) for s in range(32)] for ab in range(4)]
    check(all(sum(v for _, _, v in row) == B for tab in U for row in tab), "U")
    pi = [[0]*32 for _ in range(64)]
    for z in range(64):
        for t in range(32):
            q = 1
            for j in range(5):
                q *= child((z >> j) & 3, (t >> j) & 1)
            for b in range(16):
                mass = q
                for j in range(4):
                    mass *= child((t >> j) & 3, (b >> j) & 1)
                pi[z][16*(t & 1) + b] += mass
        check(sum(pi[z]) == M, "marginal")
    for z in range(128):
        row = [0]*32
        for s, moves in enumerate(U[z & 3]):
            for f, _, q in moves:
                row[f] += pi[z >> 1][s] * q
        check(row == [B*q for q in pi[z & 63]], ("overlap", z))
    return U, pi


def zeros(width, height=12):
    return [[0] * width for _ in range(height)]


def accumulate(out, matrix, multiplier):
    for a, b in zip(out, matrix, strict=True):
        for j, v in enumerate(b):
            if v:
                a[j] += multiplier * v


def corners(U, pi):
    """Compute the 256 input words with thirty-two residuals each. Scale M D B^2 S^2."""
    it = iter(struct.iter_unpack("<6q", lzma.decompress(base64.b85decode(DATA), memlimit=32 << 20)))
    # Each block has six rows. BASE records a 6-bit context and a
    # 4-bit state projection. OFFSET depends on the entire 7-bit context.
    def block():
        return [next(it) for _ in range(6)]

    base = [[block() for _ in range(16)] for _ in range(64)]
    offset = [block() for _ in range(128)]
    check(next(it, None) is None, "length of witness")
    C = []
    for z in range(128):
        line = []
        for s in range(32):
            b = base[z & 63][8*(s >> 4) + (s & 7)]
            c = zeros(18, 18)
            for i, row in enumerate(c):
                for j in range(max(0, i - 5), min(18, i + 6)):
                    row[j] = pi[z & 63][s] * J[5 + j - i]
                if i < 6:
                    for j in range(6):
                        row[j] += pi[z & 63][s] * (b[i][j] + offset[z][i][j])
            line.append(c)
        C.append(line)
    check(not any(C[0][0][0]) and not any(r[0] for r in C[0][0]), "endpoints")
    check(not any(any(r) for m in C[0][1:] for r in m), "vacuum states")
    for z in range(128):
        a = z >> 2

        def left(m, letter=a):
            # First twelve rows of S A_letter^T m.
            out = zeros(len(m[0]))
            for i, row in enumerate(m):
                for j, coef in stencil(letter, i):
                    if j < 12:
                        for k, v in enumerate(row):
                            if v:
                                out[j][k] += coef * v
            return out

        delta = [zeros(18, 6) for _ in range(32)]
        for s, moves in enumerate(U[z & 3]):
            for f, e, q in moves:
                mass = pi[z >> 1][s] * q
                for i, row in enumerate(delta[f]):
                    for j in range(6):
                        row[j] += mass * (CORE[e][i][j] - CORE[(z >> 1) & 31][i][j])
        mid = [left(m) for m in delta]
        for s, m in enumerate(mid):
            accumulate(m, C[z][s][:12], -S * B)
        for bit in (0, 1):
            u = 2 * z + bit
            line = []
            for c in C[u & 127]:
                line.append([[v * B**2 * S for v in row[:12]] for row in left(c)])
            for s, moves in enumerate(U[u & 3]):
                for f, e, q in moves:
                    accumulate(line[f], [extend(r, e)[:12] for r in mid[s]], q)
            yield u, line


# Additional integer routines for computing the two families of projected rays.
# All unbounded calculations below use ordinary Python ints.
BITS = 26
RADIX = 1 << BITS
UNIT = RADIX**2


def right_tables(U):
    """Apply each future product to all right generators in parallel."""
    n = 12 + 3 * (5 + DEPTH)
    # All generators use w(1) at coordinate zero, including the first ray.
    # Final entries are nonnegative. Compute a strict digit bound before packing.
    norm = max(sum(abs(a) for j, a in stencil(e, i)) for e in range(32)
               for i in range(n - 3))
    weight = max(5 * w(i) for i in range(1, n))
    bound = weight * norm**(5 + DEPTH) * H * B**DEPTH
    size = (bound.bit_length() + 7) // 8
    unit = 1 << (8 * size)
    rep = (unit**n - 1) // (unit - 1)
    generators = [w(1) * rep]
    for i in range(1, n):
        generators.append(5 * w(i) * (rep - (unit**i - 1) // (unit - 1)))

    def act(e, x):
        return [sum(a * x[j] for j, a in stencil(e, i)) for i in range(len(x) - 3)]

    def start(term):
        # The last four bits of term are fixed. Its first bit is t_j.
        known = term & 15
        p = P.numerator
        d = P.denominator
        v = []
        blocks = {}
        for s in range(32):
            parents = (s >> 4) + (term >> 4)
            dry = (d - p)**parents * d**(2 - parents)
            r = [0] * (n - 15)
            for bit, mass in enumerate((dry, H - dry)):
                if not mass:
                    continue
                word = 32 * (s & 15) + 16 * bit + known
                if word not in blocks:
                    x = generators
                    for pos in range(5):
                        x = act((word >> pos) & 31, x)
                    blocks[word] = x
                for i, val in enumerate(blocks[word]):
                    r[i] += val * mass
            v.append(r)
        return v

    def prior(v, table, memo):
        rows = []
        for moves in table:
            y = [0] * (len(v[0]) - 3)
            for f, e, q in moves:
                if (f, e) not in memo:
                    memo[f, e] = act(e, v[f])
                for i, val in enumerate(memo[f, e]):
                    y[i] += q * val
            rows.append(y)
        return rows

    def unpack(block):
        check(len(block) == 32 and all(len(v) == 12 for v in block), "width")
        seq = []
        for row in block:
            for value in row:
                data = value.to_bytes(n * size, "little")
                seq.append([int.from_bytes(data[j:j+size], "little")
                            for j in range(0, n * size, size)])
        # Columns may each be rescaled by any positive factor.
        low = []
        lost = []
        for y in zip(*seq, strict=True):
            top = max(max(y), 1)
            pairs = [divmod(a * UNIT, top) for a in y]
            low.append([u for u, r in pairs])
            lost.append([int(r != 0) for u, r in pairs])
        return np.array(low, np.int64).T, np.array(lost, np.int64).T

    tables = np.empty((2 << DEPTH, 384, 32 * n), dtype=np.int64)
    missed = np.empty_like(tables)
    for term in range(32):
        initial = start(term)
        states = [initial, initial]
        for k in range(1, DEPTH + 1):
            prev = states
            caches = [{} for _ in prev]
            states = []
            for ctx in range(2 << k):
                j = ctx % len(prev)
                states.append(prior(prev[j], U[ctx >> (k - 1)], caches[j]))
        for ctx, block in enumerate(states):
            sl = slice(term * n, (term + 1) * n)
            tables[ctx, :, sl], missed[ctx, :, sl] = unpack(block)
    return tables, missed


def rays(m):
    yield [row[0] for row in m]
    v = [row[0] * w(1) for row in m]
    for j in range(1, len(m[0])):
        weight = 5 * w(j)
        v = [a + row[j] * weight for a, row in zip(v, m, strict=True)]
        yield v


def project(prefix, rows, depth):
    if depth == 0:
        yield from rays(rows)
    else:
        for e in (prefix, prefix + 16):
            new = [extend(row, e) for row in rows]
            yield from project(e >> 1, new, depth - 1)


def left_table(prefix, depth):
    eye = [[int(i == j) for j in range(12)] for i in range(12)]
    low = []
    lost = []
    for x in project(prefix, eye, depth):
        check(len(x) == 12 and min(x) >= 0, "left images")
        d = max(max(x), 1)
        pairs = [divmod(a * UNIT, d) for a in x]
        low.append([u for u, r in pairs])
        lost.append([int(r != 0) for u, r in pairs])
    check(len(low) == (12 + 3 * depth) * (1 << depth), "left coverage")
    return np.array(low, np.int64), np.array(lost, np.int64)


def residual_floor(line):
    check(len(line) == 32, "states")
    rows = [[v for matrix in line for v in matrix[i]] for i in range(12)]
    check(all(len(row) == 384 for row in rows), "residual")
    d = max(1, max(max(map(abs, row)) for row in rows))
    return np.array([[v * UNIT // d for v in row] for row in rows], np.int64)


def lower_image(a, y, y_lost):
    # Floor((a @ y + min(a,0) @ y_lost) / UNIT), without wide products.
    h = a >> BITS
    l = a & (RADIX - 1)
    u = y >> BITS
    v = y & (RADIX - 1)
    dot = lambda x, y: np.einsum("ij,jk->ik", x, y)
    offset = dot(np.minimum(a, 0), y_lost)
    tail = (dot(l, v) + offset) >> BITS
    return dot(h, u) + ((dot(h, v) + dot(l, u) + tail) >> BITS)


def verify_columns(tree, z, who):
    for x, missed in tree[:-1]:
        z = z[:, np.any(coarse_signs(x, missed, z) < 0, axis=0)]
        if z.shape[1] == 0:
            return 0
    x, missed = tree[-1]
    lower = coarse_signs(x, missed, z)
    ii, jj = np.nonzero(lower < 0)
    for i, j in zip(ii, jj, strict=True):
        col = z[:, j].tolist()
        xx = x[i].tolist()
        lost = missed[i].tolist()
        check(sum(a * b + d * min(0, b) for a, b, d in zip(xx, col, lost, strict=True)) >= 0,
              ("sign", who, int(i), int(j)))
    return len(ii)


def coarse_signs(x, missed, z):
    # Test coarse lower bounds in batches. Recheck all doubtful results
    # in unbounded integers, starting from the finer lower bounds.
    small = x >> 23
    excess = np.logical_or(missed, x & ((1 << 23) - 1)).astype(np.int64)
    divisor = 1 + (np.max(np.abs(z), axis=0) >> 29)
    coarse = z // divisor
    return (np.einsum("ij,jk->ik", small, coarse) +
            np.einsum("ij,jk->ik", excess, np.minimum(coarse, 0)))


def survival():
    validate_operators()
    U, pi = channel()
    y, lost = right_tables(U)
    count = 0
    fallback = 0
    for prefix, initial in corners(U, pi):
        if prefix % 16 == 0:
            tree = [left_table(prefix >> 4, d) for d in (0, 3, 5, LEFT)]
        a = residual_floor(initial)
        for extra in range(1 << DEPTH):
            word = (prefix << DEPTH) + extra
            ctx = word % (2 << DEPTH)
            z = lower_image(a, y[ctx], lost[ctx])
            fallback += verify_columns(tree, z, word)
            count += 32
    check(count == 32 * (256 << DEPTH), "coverage")
    print(count, "terminal matrices checked,", fallback, "refined pairs", file=sys.stderr)

    num, den = seed_bound(18)
    claimed = Fraction(16517, 50000)
    check(num * claimed.denominator > den * claimed.numerator, "18-step survival")
    print("18-step survival exceeds", claimed, file=sys.stderr)


def seed_bound(steps):
    """E[max(1 - q(A), 1 - q(reflection of A))] after a finite start."""
    a, d = P.numerator, P.denominator
    dry = (d*d, d*(d-a), (d-a)**2)
    mass, den = [0, 1], 1
    for m in range(1, steps+1):
        mass.extend([0] * len(mass))
        for i in range(m, -1, -1):
            t = 1 << i
            for b in range(0, len(mass), 2*t):
                for v in range(b, b+t):
                    j = int(bool(v & (t >> 1)))
                    x, y = mass[v], mass[v+t]
                    z = x*dry[j] + y*dry[j+1]
                    mass[v], mass[v+t] = z, (x+y)*H - z
            den *= H
        check(sum(mass) == den and min(mass) >= 0, "row mass")
    width = steps + 1
    n = width + 4
    k = n // 2

    @cache
    def loss(bits):
        row = [0] * 6
        for i in range(k):
            e = (bits >> (k-i-1)) & 31
            row = extend(row, e)
            for j in range(6):
                row[j] += S**i * R[0] * CORE[e][0][j]
        return row

    @cache
    def suffix(bits):
        v = [1]
        for j in range(n-k):
            e = (bits >> j) & 31
            v = [sum(a*v[t] for t, a in stencil(e, i) if t < len(v))
                 for i in range(max(9, len(v)+3))]
        return v

    top = S**n
    values = []
    for u in range(len(mass)):
        prefix = loss(u >> (width-k))
        tail = suffix((u & ((1 << (width-k+4))-1)) << 4)
        gain = top - S**k*sum(tail) + sum(x*y for x, y in zip(prefix, tail))
        values.append(gain)
    check(values[0] == 0 and max(values) <= top, "seed")
    total = sum(v*max(values[i], values[int(format(i, f"0{width}b")[::-1], 2)])
                for i, v in enumerate(mass))
    return total, den*top



# Signed little-endian int64 values. First BASE in context, state, row,
# column order. Then OFFSET in context, row, column order.
# The 1,152 blocks contain 36 little-endian signed 64-bit integers each.
DATA = (
    b"{Wp48S^xk9=GL@E0stWa761SMbT8$j;@4U4|6Kq8VE^jdMBz{|HP)hC<(_^@Vosy<(gb!1p%Ks|X3kfhNb9hFNxyvKiOi%ERRi`tfplXwbl)s9Q+"
    b"iOpA}IFVNb{I+Y(9pTPPpNUSaml@1wIxYo;Xy(#jjSBceI}F(a-%M3q<@(LH&I<e$dJlXT8c-3QlK=o*@(Jo*+ohcjHk_U^Q4Bu9Ha+YA$VtWR~O"
    b"sZfe)CX^;RU3C71yEh}x5w=iyM6NAJ)khNBJNe&zoY7z{druDA-{0XLChCt!tctWv8%Llfz`b{LGYeDsnqCXRw=i;S(6Oy<eSf+A-N!rTI|LE}Q0"
    b"`zo~Cx!g(HtTNz4-TeQqC2d=ee@2dxy%1tTUDC;2ovZ!g4uK^e@?v2+jKjl;7NTQjVQP#wrrCQ=N=xknmg1%Vy2HWxkLejb+Q_dQu~b&UC#)#Sms"
    b"!GueC$RNOxgv!Xu<Ku4RObdYOMk$xHw4j=a>k*5ec%3K={8R(4>Aj2ieb;F94n6H?SIn&lsZgBy}KPQ>a!L0JK;zLYyX5+rj4=LzQhH*qgZLTN9R"
    b"zkYf4bz%PuLfm`7>4n7ou0vb_mf9&B)rv0Q4|k81*bJq;EHVI(ac#`i*?Z-1(X>bt$Wavfg7CpNOo|;Y9-XAa*UX+Vog{K5=_63#O{df3Hn#PR4^"
    b"TIL9CY@UGoKk^5Q%IPQ6~Q)TXJd8eJSOOO_NOXu?o@!F~(WlvaGKEDfjeHPH{#zmWiGTsYoLL^R}VX_n}=f0B~MAl?_V<zIkCH{C)F>0^BOpqGSy"
    b"qeN+(3<Hq{QlX2s`WxEzTt@!1q`+sE6bCXtPEhRsDP&8>q*YYK#7vGGOw;4803iUsB><lR33%*VncprJ38Mr0CYkA66VvC}UKhvnJd*<$`3M`fgD"
    b"gdlff78H({lF?)y@A!3R57_V#Zt@=Z)AkBm|S-|R6c?;`DkHQ=pPuKdh`)8KT+)%G|yDEy|e|1Z~SJgPv{&bFTmfg9$G2-|H|~T238_MdJ4fYS<y"
    b"|*s$MoM1-y8-%xpqr1EitTl-2-7l5yac<^m9^4e-ypFu^xd@L|ULGHEow%1y0uIEiuv0#;T!hkf^(pR2j(ll{r+s9j#fzEt!(od`qNROTNPIc)I8"
    b")x<2@mNZ}CeXa*E8%7wC9ap%zJ^^>d;H6BQJe^z$wyIMhSAJh53{OLl;$aqOCTDPB+VpaiJy?fNblg%J-NB-!I>A1)8Pwg<f!NCca}yx8M$8<Dv-"
    b"eXUr6~%leBm~qcz>yOr=`N+MQ*t&6clB3<fZPi+$yN_2a`M?;`A_6pM_<#0=hYuC=L;JPM`HDqv0#;t0o!(Hy1n@VaU9D{9sr-O7wJH@*g@f8X;S"
    b"-2MygcFRdXKxQEWzg~bP9Nk!v_VO^VIK_($kr?q@!eCM70IMLj}2&CtMUIlhGzzO2zD`Mx6vT$a}8SCZ*G#p8D;~r09wk=>*{Z3zryuE91mN+wgR"
    b"-_|;2I)xJ_ou9Z1uT>tA=by;F-@lK3^=}v9B#abeT*L~6j5r*6HeUO({mS$+1f;b&}Jr=GnkLqNU0BW=RU<=15Je37Emz2U<Vq;q+7boQUayn`Y$"
    b"rtr12X*fD#}S`=FI2e8hQx3thwe`m_<U_Cs_+Ki`6G1nP|DI$XbAe!ydiYEqe>8+wqiL)y<hTO)#|x}+gL`!b5%>j;A`vg_42NrrH7CXQ(M_XIAR"
    b"WCv<_NV7QImB=+yBv;5x4eSU!I-pc^yF2gV>bgEn-ZV%(G3%OH$0u}#KGTN9jAOs3c1YKwTD@SEVv54S#(eACQkg)R-T=pz^48XYA{=_h@f2-Mf7"
    b"NcW=ltmGNQLqhp~G;pnUVl!uvFn94`T8KCUV01mCbxJK2N-+*DHxTFb6>jMNDX=?es%N0>cwSMNb>s45IQn8gc}`+cWc#AMx-PVl+|2cm`|R#Y)1"
    b"IaFDUC7PeW@istFxjrEck<IeecVGbOielzPrMP$6O0>xgro5Yjjot*{5SV>PIc)^&cEeZs1U^!=zQ#ygbFRpVAO=tT~rVZPo)B$qxHjG&Wwh{G7v"
    b"acFA78)AAs5`&D+YtV)Q&_ND(a-D>v#RwuHKzD8JAgcS?r!1U*pC}Y7JsEH`ObU+BC$3d(rUFfAI#3Z73*V*P@6JL1o*g-Dpn4ale$bxX`9;Egf?"
    b"0(HeL8S69-;tQzfiujDX$T$!n?nJ>JTg80)uZFbC$b@mr5|c4}<0Ob4E}hZ_t-dYy`VlE$Hj)ku-*JLBeDDQcT`@gY#|H+S(k^{`3ggDtYDE@r$a"
    b"zX9U<yHgNgAO%ERDzfaq=(hTU0^sshH^YH>XgN8e8U6SB{oRhhNUf+FELc0*k>}f+kuO)a7L%1L7XG!AE|ZMytk0-o6IZ6FGd~NLdjmFPu3g_orN"
    b"<RO7K%JjHv(|~!j=?xPMMA2q`(U*z@1C#_xEunZrNY?a`N(ijlP9Nu(tBbwBVh-GAn2Fn#w+?%awGfuquq6*OUoMlfENm?)Ias<iF5-tJ5K>Y7it"
    b">oBD2gOoCD&1iaH++T0Q^<PA6SjAS)3L3ckGzK;yqI;MU>d5CI}ii;?RJ-{Pq!b$YKjHk9eJ^qa*Y4CgyFlFkGuPhn)?HT3!qRWSkR^gvD(M+E}`"
    b"KGU90001P<ye}^ndb5l9ZzyOszaWlw)$7)MV6`Qg>wiv+w~OQTalV0XY=TzCz$eYF(9Vur_19$nqF*<;{8l<h2QsOVF#6T#X(digij_53Gtzfa1-"
    b"IWmKz8Zxk{J_&&NzB-oS2X46p`xbe=STI%#}rziBCF7AAqjN{_B-2$<)VMGWID-s2+mwd-mD?5R@r+AE+RfI(h>i~M9^K_6PX^=kO&#@*A`mnjck"
    b"4-x4*m}%fkP)0u{TmZ4LXxIZ`0#_aGFYi0PiC{=Ptoi)#E}1W11WuRpVslp*aMcXZW|vPpNR3R%>}^697O?il$i-;*QsJ{Ew4i#yF|pf5t@Ph4`0"
    b"1cLD~NP#-<{7&+2`kpnzu}RNPmX=V|N^1^v0==tr!Q){*RBkYe;mg_``p+VmD?<V=DH5Q%XIJZf}KFZ3T#(k###d#APwSXDauI0V;-AGL${NkY=S"
    b"B4)4z}^p>73vim~&NXMETzr5)_)r+vG{=!E|!bA24hK(<PiqL_0uE$K-0!S+I2qM$pGB5}PT4*>Yc$!OMg#g49#2kT8j?|J43YBvgzQ8|cufC#CC"
    b"-zUl^kF;KZQ7ugS;}sEmsfJRD?-tkDS}80flsP8al2K6Iwh-w=|mSZ*7og|qRAmJmlD6EfVY{r=P&)-iY%1~e8u{0D4gh9WDER*{umo-*L4^uPzZ"
    b"=4*G(`;D<7uV-oW3FNugMkia$Jiyxd+Qk7B9sLjaCJ!JF-z(EGatXXM|a%@vX>sfkkDjpggx&YYM!sw?uL&Qfz>r(Z&ijimd&{=i${yLlaG9n-mX"
    b"wx<{mF$MGxf`sBmO@!o9$r244npkn$g-~`siG5Uhea;bq%~#`&H4WeEOX$`kbe~mCl#{^<#oOnboZh$?Q7%$TzK|R@6E6A*U>qyo#E8C8n?A(+GB"
    b"2#aeyd9+Ljk!Yykbv0Km>j3Cf6f&-8<pY7~`Fg-`v<%_Q`vNS}*S9gF28@f`O%D6Q#?Dh!O)<Cyce_m<vS+H^)VacPCVs?;!Zzw-GoCdN-*Jku)F"
    b"F9OzuSP}!hK!4B~rTdq{^2C;${ht=taC47c}M2jOH6oc~_eLcX|TR!I+@bD0HRh6zmYGWoR;ycokElr<BWih)tdR_+PV5>V9>zMem+^7=?=PlF&9"
    b"sS|d0NYF+D9rW%g0u^jYCK|bf;)F<go)Zg&)&32;0R5j0Ye7;=7+B#dA?f&I{yb_|MIHt1{X5*rcy_?ChdH+!)M~D7pIq#pT7*(0yBgDQ_OTyBxr"
    b"rngRegh9Lv?8vW_@VTxtsb^_|?_DB=ZUN#TNMY63+YH(x#Ni>cr5Xbx_*bj8kmRP+x&FC5FpxI`?|IXr`0t{WZjeG?1kZMGG}WPrE$=d0OKtdv#g"
    b"29$dL84P#Y&!JW#M)C*q&cf^wzKi~9NCoO-dJg~k?ueV+be6OJiL)yokmA|sbkLpYf|t7{OU8#FbMZm=b2#nKu``@C{Xh)xEv~WhK2B?&pd|WQm>"
    b"rl&6xK<B7=tjRo0Ev#06abH(h#Z;2NHs>uW8G_o;CEdJx&JIe2#F6r!ZYs^!V5}bmUs5!NdI-(C}9qf!S=R&J<4b3o-0b5P9tabb;v;K^3V&)dq#"
    b"0-QSow$U}7{o-F!4xA7N90a40cNH3S)@J>>nUq**2hG#9-krF8oc>*f7a6HIiYJ5+$19PzLx5p+1Vl6`e+0C(HTDx29M3Tx*ZQcZm#wZ9dMS~#<A"
    b"<Ic_27Ir_u+Fb|2wo60u&fODplQa#X-`NUw+r?uE_;$-B5R2-qjO2p9}8ivgpfv%!l!X0{lh5{4_zu_lAfJ=BiX+dDJip2!qaZ*e#kMhtzts0V_a"
    b"Z!qHDgOsx6gS)g=@jRZ6b%MiojwAu#2H7E|ve{=#dkC$Sj%3tt43(p6Y>5hBZYR~Oe`?UOd}YZ&yn<1mJ`k)*o;Rq}%%mQ4iI&4|`jl~R*k>B?@2"
    b"r3SC@*q3ffGy*V^B`I*{G!&kv95tT2WU+^);|mZ$;`38b@x$HJTNKyU1_azA#mBzqmkQXr=!(L{TdW?8eCUz5SdZGxm>0HVz52_l2e7NLjt4hZt4"
    b"_HsawCd+P!|`w6AtHU$#7EF50D({n8P>P(1YGKvX%MJqAy!lA&qvbF1jJ@5Xs)8SaRgah_0L7Z!bIkj=w2Ora6(yIwf(huZD1*%7(sF>A;#X)Ssi"
    b"jlus}6@{)tSuh#24Dc^C(E4$G-wLqn&K%R(uyid^*rGOiJNA!?~mGL2X2zjGAkZt4@@D)gbB93Ti=VF-4flk(eagoSDm{Le&*%*iS=+Luw3ATk9j"
    b"^_EndYO&7I#rWOG7L&g<9!J{eAQW2AMBrw22A~brZ}RRGo4kB_(8g>l1+UCi!1!bS=pPB_R;UB36945tx@xJUeil8E``Y=BSV8K7s;0=0>+t?W0N"
    b"f_TCD)J90dpWb}J;fWH?zjPxg%y!uV}B6tc;VO;Hc126;1{3}fl7QJ;$j0j9$tK~-6Y(n;%ysrnsHvp`*JmBkp!dah@~83(^cz(Jy5J342LuZZJW"
    b"aFRQT8~5@V^|LNk?oHwB+N?tLC+8MGvei)YI2X4pYR&vu>PmpWNKf()w}wW>w2r9aHZq%(CX`9;NhAC`14i!1Zp!m(E_9#K`N4m{bu8pAdANa!6<"
    b"MlFR>q5dxeck6Ri+Hn2=q65ny)<pemiA$^?nt3vIB-BENGVE65zbvPz}*I#a_HpkZ=^fcCR25qx}B#b9G@5Exq^6t^yB}uixUTRh$D|LBNv+mE(#"
    b"&1Sc(Yj&J?HD2IhbJI7xRHq~xHy><U+9y80bcD5Fa3&gmLgX_Xe37Co14?HtbXIfQ^R^^pf+#52#9+)55|LfU`57RqCL;+p?)6L)y04gV#v1SKX*"
    b"+52WzcanEk$NX^WH8G_Rs*@U)CfomRzZ<U>Tag-T3_~!WGIckZ4T}hmf2m(hUtH|&$wONw@Z~xNECMB-TaHk#AcGLrnpVBe2Fv86r*8Wf<3om1tD"
    b"Lk=xXcbe}q~BW0P1H>8DzeI9*<aW5K_u(Q*6|ZXdJ{b1+B04Np=Gxo4k5Rt<bj6~gU;0ggWlxrk0UFS*Z;lPEU|dV1YlT`QdMF&E-S@{^oZoE(7U"
    b"{Wdi+-oM=UKg-AWeg24JnFe?`g{sY87zjMqvA4*~ZJ!#Xy@T+Cf9I#d^5it)63gMKMyUx=1nK10cow7>;9nApYe7#p$g|DHpCWLxwN?%^J=i8AIf"
    b"rk=d>DK6Ox}MRXB|nhd$v7uqtdmJN!RBw3WEc!(|5Af&d{sj@|t<}f^^+^qKGc4JC+XvM7nRz+mf({mNI?psXf-20!=|5+$8`+R@G!pfiDmIFm{$"
    b"OBq`@CG!b7r*xY1XRueI>HQW)pVlrjb(G}ZD|2V=Be*YJn_JW~mC)8CJPo7=btae1s5751FQxjvyURDV-kFb1-q8B!<BT#CZ+q`_ApZu?EG_M)p_"
    b"8z{?u=AoL0k2MRo}LxNnHXv4kfASl7#O2<pXL{03R#@h?7YZ@U7^Mr1|G!^y4yb6^9A0UqhZE^mK-&eYy)nZfpih_Ws9BKm(idn3reYYKd`8X@S@"
    b"zyVWuFZSB{(6r!~V7Nl!%Gn4xTGK1|K=0C4VVIY5d@rv-aVGbSUw6W55gRcJdnl%97zg`{sXA3Wubu#msHd}<TZC9Q84Ua<JbaXSg#*!uo*w7=S{"
    b"%W@2^9Z7q^V{RoA3y!H)9u+dO(CI|1g2k(i&tijKW_E2E*%5(TttzaRiXNF^PQTg}b(F7*5X>vO%u|O*rjqFVYB}^YU;%v62#>&hBPbzER0=;r{;"
    b"Q64pgvvR4}iFFl@t8^i)WH~P;yfeY*!R?dA_{O(Sja*mk21zLI(F4LAUfqUy%Ie;g(|1MB?L3`j!@IeWib%<Mn;pG~XDXxkpfIfg33K0|bg5Fqt)"
    b"*npQzt!80G`%^kI7W64*niJf%(2%`X^<a7;k0U_I&3X2=>C*!>DmbgzZrwFgC)}}X0Zt(}YMKM<dfIOYeNT~$p06e(M%cKR_cKiH*5h@MY3rG&)8"
    b"u~_Py~=+V<#ac*we=2MzkV%<VddeC21VxtO_jexW0h)$&SPBLlvhW^EeTH<C<CjzYh-hR{|9E05*PQg7%k6sH+LJzqdLtUKCmjxm+9WEa$!C=u5v"
    b"EusGu<hYj-m@P7pDBN{18psLA(z^O)S3T=Xn0rw`j_W1HVlXe9?SlSGg%BkR@%1M2|Y=@7WDh-}6;leCT5&yO=z$6*wX6NURKmLX<q-CQ4n1N7Nd"
    b"OfDjk2r~HH!TO%7q#fwnPmlNV3m(=31dYc@nQ99Su|jVan7}(MD!eDoj-)YA!&%|qj&?!J)z&}k+xlVwfjmj^W^lwjDMcv~&vn48G9XJ?<a#Gr9w"
    b"OY`hE@^QR~B$EMUI7nZ}dFN0kc|6#--|S@sNSNR8n1==^#T$ybytKsqWk0zW{<ct)R!Tea4sGHZ6ta^Z&vtdI5HgI#a3e52*Fi&2wVChmM-wMeoB"
    b"83!un|ckA2!6PePpJ)C=(g)*Vvx-org?7e{XFR0e-(AtUcQ=eG?p%k;`Q#w|&x}Z`!LV*T1i<~_0ze;A);`1j2+v<>UKbKEQ3#P@;mC&|`jD$&S#"
    b"8nsvpz9@B25XuUb!3X<eDuBD9rf?6^w`K1f2_#Z$Bg={Qz{@(a5<b^0tSU%y1EAiwgpH6eac9%ewfUojfe`mnVe5_BO4>9Jp%8AT{LH-9?1i6+At"
    b"#!7N_7^vNX3&c&YLGcEzfC9fpz^^aiZdHLhJ$c;3-yazEA!(gJF#?50j$jFSrtzq1LW7DmwGA3>={=*S2IXz(HgY5UcNkJ24wueK7~5Oh@`pwF>a"
    b"To&iqL1i#Y^97RpM?I5N*=u+GpVexnJw_{t6h!O8W4)NMbjk<pK0A{0LYtd2!sOp%7a>;^-sbRRgM{(se~Q#3W10d4Hq$=Lo&}gr_Q6Y^B%EN52("
    b"MI1nYSBjC!xxBf7C?_WP5xZ)8GNSZ>!+n?~0EUtg)|5a<B_jL(u^3-HFDhDPRv8t$SH$xn>C0b>+jm;Ccf)fuW+6*M;JL(<aN%m+M1x7Y2D6WM?a"
    b"$Hk!E{Wh|kxXjdjUb~S^m|H;Y22qb=TcYhuuAUAU@tH(pE|MLBTvpclIU0!ot1t>?@rgrs(^n<FIWS^f3PnZd9oK3ZqJx8FMq3)}^<s7E+z83yye"
    b";6p>6X+Sq2>IOJ4h~E|qTrdH^T@VM1Qy9NuQ^0?IASLFpZZ_NdxfVERsZWRTLxJ-U=-wTd5{n25pIXGO1x@&ZAEL@w0;cBI-ckk?A;qS{-$dNu*v"
    b"i~qmK6TtP9pxG$ZS{(X$U66%Ud^3ZuoRja+x_u{g3%^5-N^!-;zAJum;)dTVQT3)B1m@;D1_H(b)shy~0{$Ws9yJX?jWfaw3Rw$<mSq<{RK_fbD2"
    b"KzLY?2&C%sUO78q);wc2^_R=6NKej>@O3l6Mv-;vP_g^b{G9MQs6agp-rLKO&eDWRDZH0ZUx!RL^1o1R3UV&)zr94naK5_bP9vEEKXzA`ZjI1)dg"
    b"fr;X9CITLp$X8rp{G&wKWW#tyQb9txJGUH%62gfc+li8Wm&SnG&c}?(vvW<yoerPqoJrQfU0F<I;)67xAktv#TjFISoXTS3N{}H@DdPFTVX4A6&w"
    b"q{>cueVs<afk?wwpiycyOZK^b=H%w=_^~*|YH5lLKjk3)k5*OW~{M@*fownMB+rAO_G_SW0K^-sW_0>#RkMYHIq~Hc$G=CBQWesCTB1*cv0I}kah"
    b"(ApKv!BTDNt0lfIha@r0;M~Tbb|_1N;JRfFS(!V%+cI(uQg-iC7#8cO0U#(J)r%0VUSgjs;R%=I4Qb1$9D>M&Z=|j;e>@24jigK3l6aKGqp`DkK?"
    b"+{o!YM2MjM^3WPD+MCO{G_e=+@bp)+Z~oD&@&C)j;mycNQY6t?F|$KCxK*&oX{0?6j8#Pa7v&3ZLDsaFKL8+`DJhE&D6OK|^=b4D2A_jFglS19CX"
    b"L4-9lL9<dMgL}gHVzg5jfx%H3VfdDJnU~mHISxLSK7wF6QZ4L~kc3U3Bb25Raj4>Do(O#yWHul<+Q!GHm@;3(*t|gjn2AYuqxPeo5w)O(ZY-8iu^"
    b"oq~h~w@uu^nFuq?0dm441^R%k~2|uz=Ih*01iNO5x1J>p6XV!`Tw4+AV=|zQDgX;}Bl@>9RlWE{1uZYb#+V(B0{UwY5!oom5%s_e&g{Tx#=9V+tN"
    b"(BYCVNOCoZj6Gs~W^L=?LTpv~T@H1v6igXU^rfKNp;qW&$&;L+cxMBLKoib37o1TzX5p9mzUzN-Yt`KeC=hgm~Q{e=qY#lNs|Lh}EiM9+|Xa~57="
    b"`ef0j=AQnJO^^HD>qQ7Jf>oGfpJoL)6IcdHmQ8cm5R{&kX9?+cmPm@)cd;lj*BU!(TgiX7+H-o8a@W?0^N1aHkv|_Wvy7*Ex_w;DWDBR<~b?I$K("
    b"0PCJ%*$=b}%G&<b8*nGN9UbF}mmvbKi~!oYCJJz`4Dr2sm%RhvZE{o<<7dNTduCRh{V2o!Rv;Q@l?KNlkDGpPQjpzD2%{`4<%&U9fcKoZv(;k!|q"
    b"Ntp}Go6wW`$+B6g&rR;OdyML_3b$d?Xl>|{uE-^LI#=o_@Gsu}@8M=Tmi)%ZWunW0nlcff^iqjP2#cr)i;+pTV%vEyZirsSgNwlJi8=iVKh4Xj&o"
    b"=6dBzM>6$FfIYs~zIo%k&SfoTp%j=uWZTfhd>lv>`o2EG?QN0&h+>=*{(TMSD*3Hqb2hf`jKxfXMWOFF%7`a@Cm`NebjQ{yl5GSZ4U^sp})lEF)!"
    b"_y613^l%!DaVT~hkm@Q}fbNfW7z8_KCQ!#hD><CVef7*cOXQMW7y3O?ar9_rht>`zpxe07`A0`AZ`oO?BA_e3dfu2rdfG>O>`Fd1cXpKaEDCPiV8"
    b"?#1ta1H)b$oGYD&$Fd*TN9#d&QeVRUOh=bf=6Rj<a#8fS`TmCuZ!UuJe&(A$r`wenHpORu=8Pr7#id7P(43s1<DC%hG%yCHw~D7^e}D`{y2h=hZg"
    b"aUSPF)aPzn)^_r~IsO73TPbUf@Q*&N#Y{IbB~O4F4ID#wEi0=I{xrv6ZjB63}J!LjyHd4IY(5e#2Ef`02Tlb^3lDyTC*KyeuL4+Fg>h;#?wtH^Cg"
    b"UO%nZSoe+e(XLlbHwx-$n5D$82l={J9A5PC%>D2-xMVO>5Yz<B5c@U<6RSFy&<0lWt25>wm$kQY3`ZNH_7^%ANdsM-k+gBNL_o97sgq`7^$qBUeI"
    b"WmRq79)xZC#$btp`k-zK^hEG4O@3jmKhFTP18W-9!}ds~o-k80y4C+dI>ZJYA=wxuM`_+TW`V5oi8o$ftVt77SoLf7|OC$;dYoeC3z~>{7H&ls5-"
    b"ctV=2J$FzE3%W&izTBUhAKL-=Un=y15-bkwqiFAIX7c}4Hqr(%dEiaY^sxZYyQ}Gc~R*Rj4axthQ)#K)sLb#9lg*Aq2<Qc^mAflBPP#m;yCk9n0b"
    b">#*c&!CT&Sk?txBbN&&X^^DK8Hf7x2Lqnk=mt&A?<?O%N##l=#Nvy?U`V5uAzx4jJl`bmtU0d`OZ_(;y&5`qKob)$EafR+M^uJNplcd^V>H~9rI5"
    b"vAeqke#TJ96AMNBVHOd;W*E==0DPnPd|ziJpsuY|WH>4Zqji%HtdER`P+VLOPTmNE37>wKRtPvg<)JWX@-dLa7=lk|Wil;zDKj`!r%pw|=|_D;E|"
    b"CG>vg*cZ@p;+iRbwX#HnR%3&CsS6~Cm;c3h+2;2)6ivpS^=nT^mq>2(am>~s@(Ob<$WmOK9n2K&2&9~*G*IJp?klg_w^&7nmu5>Vcnl<m34pl5@`"
    b"%UAs%#&zs^{aylmBTwF`DvlGxlEqq9`nUq--`4ZU@9vT88PC?BB_y5r$XF&wMikB#?|g`hdqg*j-VTCa|f|yt_rrdTiU9zq-Jy>WZ_C6F7fE=FL)"
    b"gS529s<WMp|ytl(GgtsVS;8$QJB%~x8v~4Ap-K`VqC9&3qLIQ`9^w$(`<#vLMUIuMa=eaz;>5!FjzMNw_qDIRx|3DcqUMX)9GJV>RvYqqWn(R6%W"
    b"wD5?rN~4~TEc9H@xoaVT3=WYG%biw{dM>6iUc(bo7L&<xU8OT4T2!VIUNLXC<26`g6i3T<Z55~aMlp0SILP;i+n2+>k3?>F$)Z&g_1C#h)5%f+<W"
    b"zvptz@}KM4%;!MiV4nzTuwGyseYnCCTJPafTIFMMgq4W>s$zOL=!36pIJa#f5ekU91_wJAJ8E+9REX-RR6XkWjz3F8gGN{0!KobR;@x(p=Z$RBDa"
    b"J;UER8wz==HC!+&iWJ|s{cTY){Am2bGA#cO;uTeV1<zT$f>hvW=XyG!53c6Sz}$)N+&O*e30#rDu=f{!jk84}pLA^HKUy@3rPsQqtKUe$-zZ34JV"
    b"bJ~R4EVxgzP&Dk6Ta6o<>9rFF?lCXk6wk`YNwPFud(xgcxKQuqump-?l98m!r2ALDridFv09dvl~SIXu0m!Bd*ZYOEJ_1Kq#n|o8ByvllS4J*T*%"
    b"ORiZu={z--%>v|5CJFI<xcdItO2FNJCxj8bK3=jpp2>=q*X@Kw|M#nWWN_K*+!x8_HP->>N%)PycBw+j+n=hr96S_bd<!zE~JAqv;XT-7RxpXpz^"
    b"K=!4Yu<%uDrevCy9Q;3SO2DPW@SE{tv)PyYX-!?WK%<Z6l?M3KMu{pcR*^03afd?HF!h-;qaW1W)<@zAolN{9k%Y~pN1#$cN(d>S{)Vm!j)<6bhe"
    b"Jp(pI4Zq`N24q<9m={faf7_?TO3%gy>l^$=y`@uGaIZ~{LAo^RU(Cw8b(O$g}nJiCIF{D~~J>+NqAF%%C1qMwL;z4!(1IOY0RdBob>*3O(yu*Fc9"
    b"y%hD@;!)9Q5&J;F6OhT2!=Rz54arXgti9K}I2@B<d2D}=Ptw(YM)h>e6p4s3D6893TouwPHQj@uDE1v(4Xxtp4BAckWBkeIL(;2vl64YwzHT7y2%"
    b"7`*FKZQFr4m;}58xO-pqfgPo;^@Pt_~W~EW8I@LM+${3z||SiPbYeWB*ZS3OADF-dS_re%CnNo$@Xmbjh*5<;n}HiZ~n6PL}oMQqKrVej|1j1(sB"
    b"N^KBbtb;U(gm=2{HHJ7<XXohX8Eq?im;Cwlox@I-rxkL|S%fVA@>>qtl(w`5ZbpFPD8bcA-3OL!v;@>7NPxSFrPC|{K&|j<H#5tV5KoIA{m=rM9J"
    b"DWc_Px<i}^w_A`D!tb<YEGS#u-_&2OP2Ic<Tkx9zM_W4_pJZo?Zi9n<e06;0bJ?Tue2-G`pD9}_DYbCC`F@G<*Wm?a+_ZVsskop_PSo^J3r>k{aA"
    b"PKR@j6^mC|}fz!Hy<cUjqFt)`^GGbx1~Qv_r++Wfi;mI|u+&bqR_)BavrZa8(SL(av2XR<zus9>d6X<-xlQnJdRhv5)PBc~n()<oTJBs}sf2o`y2"
    b"bsZ<EF5A>y?g{=_YOsxO<E{_Sh)x;7r{h48*QNttPbs%Rg>w=Di&A3y%Aee20NnAvhCw^`GQjZ(L27hTd>}9#Rgj;mTa^DAY}CZQH8mSp@I1S)aW"
    b"b%#1Iq8$>QNEj;c^`4*SWw=kvP9YIYmkTz0FfO<euT71hrzlmbVk2ailWJg3t9u$duMO=WC2KcgXP%M)0E+$%f*`BDVhR9ALquBzedqQxwvKq6a#"
    b">k!OUZONVru^1<-JpDTghM%-I<1l<i(Aa%)1>>Ze^ltM225n_pM&*PzP{*J@_ITMDQM^(T(^O@^sDsQ=K$5#fbJ7RA=sDjk-ys=;1epL=!@SN%g^"
    b"Ztfggg|d(idw+MfSJ6V{uqcT8Vk}{LH9F?A9}c(k~3f~adKbjTpK{qPv_G}pV2I#gxlwgTX31fU6drU<Q&f=G=;oHbNUSS%R}ao);3dY)(9jdXjU"
    b"Fvs%(5`_**TYrhilJ7j^JM`y%Ecp21T{|6*9U$)K+#Fk?^{Sbv2)N(SXjr0nUod#Gi-wFxObCAx0$G3_W+k!v$c5R*@yef!hi-%oy<V&EkO`oXt%"
    b"Pr7CdvcD)C!E30;iSHuIsSsWC3872nk*JHDE)xc5^BFZx|GAwwzK9I&?Z|dUQB3^E@`sM7XUI0+va}H=G`CaWToG)|<TBE@-SN2Et+oH$^SZh#Fg"
    b"fwVkv?7Bp!qFtdbsan9NPM4HR`C82Yc=?EgvFM`ZqZYH=l%LNSsILRpt{XgLJ4f{-@~v{d!{Bz|4cV0a-}LiQC+TpZU6R!0Y}DdYgAm9wGo!Pj0X"
    b"FzSxCL$Icvo&iMsr!7~>0BVPFAjiZ<PRRQt+S<ZDW=8D%d`rRa>KLOS@?UiErPSQCWC=<TuvY8DL3jP1^z8D}T=bIdFh8VoRY8z0)Tvqhq{y>s4a"
    b"A}g6HtCF@Q$4B`1YXEVIZfrX9vu4k{I)ee@Z7B6c*4R=Rf_CZqMcGwKZgY+STN?XNL#xVrWNZJoxS?}acx6Ufp1T%5aNc{`%W}9oRKAwaXm0k!fb"
    b"wQn$|&!^N;&s<GDNv*`*_uJA8Hf%t_+gMZ#rKqmQIlb}CaEGy{yRtj(sBGo;>+o5#h5`HB~++8I*aczV%eiIcD0GZR~s@p2hfHR&>${;pe9&<;;j"
    b"enA^qGhZ=olF`JlkQFkPozJ{o1^M|&qUH|cLj$Dw3<ClrnJ3h)p#@jDsY3oGNF!88_yuz^^QTtR(A$b>96w)a;`XwnUkOQbA^-KUi{)7~%`?GxEo"
    b"~Y@9hbg^00hSM>ArgI;P_$#aint{W`vc<$?WH&7kfv0HtdyOGNQF{FxLceNc5;6$b%sLL?6ji4=t4_!EK=&Dld$*g!GU-P`jb*+Og0+1gl>K6A<g"
    b"(wldKOYOW647A}fmNfa|D%p-)Q`KmJ`LBQGO46JSeZ()1tc9{~$d?JlFVRfs~xAvByAb!;l!E!^yeje;Bm#E$HN@HL1RwBfZp?!|d69X%zZy5LMG"
    b"#aa#oxR3Ej$@hOUl}5c^eV2PCB+S89X`rhqi8L0ey}v-auY~)CVJ8l@f&2;u00R8WERJz6G!Ra6XjbP8-NU@i+HLwUn=j2T1<e0(#l}6elM7SfN;"
    b"(?;RLZ(ZXro~UOEr?bfb<H+=DhVC+gNX(Vj!7`?6B3_Yn+dbfUQ^bY9Co_*ZXVNbE8xrJ!6&r-1yKpZH)RP|b?bBGrY84!upEOfoCz2I7Z2J+E5x"
    b">nUHiZnrE%F4D+X3TlzSADIdTkGof25FP~*4Y_v#{Wm)yMMGP`B1?!Zbw!}n?mQ`wEUb6gy5jkseOnM<$SxrA@`(iH3y6LM&GOYQj>ngKNe|i0js"
    b"C2=cl{r8h@wfcJqd?syoC!0f_7OHu1LhCphlgK*qUo~U?pH9ltq?<0JHgYKp65?<GR{rIZIxnXXlbOs8YYn=7h>zR@+#wRj>g24f(8v%}H4LKLYd"
    b"$Ss_<j!&kV}W@aRRB5A!`J~}=V^KQKoY)aBi+EP0mK5aqI^eJiV$kP-H>)5(Z0HMFAMtvxw|2@or#T+zi90TuRmD^gge`;XCZ#ftI{~6$bKv+|6X"
    b"-ipu9r-4!4%8BZHBXe<xyQaI#bT_4%h8jC$B#DNR_`_`h1~!b>{z2C{L830E6mT+6R7b48JyXx=pwN-981Ew&a~VsP0xgbGkb|(z~RC~NrV0?)xk"
    b"|?5rM;i`~xwFpl3cI>Jr}P(jG|g&`w9j75B_tXap%>V=S=`Ugl_wO&7G^=tVU$g1@t)9<LE^<p_pys|HsR&nIvX)RR)T`Hwx-`^Pl38R#<`8Cjqc"
    b"(rg&{{_aw&Y?=TZ&On5Ldbk0yjGk?RiquG*jF!?_HC9I?hb_cALvgmKz3K?^(}3Us&K^se>+R4Gj<w=rW+rrz^EVCzp>G^?je#k5mNjX^K@Vht_M"
    b"rpmr<&jWt~2Bii3-~PZl&$EnY_MNr?`OojGSR@mnB-lW-!-zrVv_q{1&q>7v(K^Z)9*DOp8vSbt!4r7K<p`d%L6q5sA573pPKg9^NNC=mHJ-%)d@"
    b"(6@t}EDIwJ7>2E>`p|k)a?oUMRtAGy73Jef&RT(E|V`L5P-MdK1M9J{MsbiDxZ~B+t`lgV!(lU#dFG)`ZJ|X0PAE-p=`v%`W#K?{;pIWfWaBJ|5L"
    b"C~d{hdUIxLHIb0!fpr>X^#!hOSK+7WRud9ybk2iUeliGxr-IWV>pz~D`uYr=~0(~fOUzgn=;dI@2pU#x<{U{HQINJz$Ag@BTt6K9J;0Zj~g>E4{c"
    b"3v7E@R=oKHtcg|+-Ekd>n6=8P~#&Vy%7L-A@7XEYZTHzvp0m40_2aA7eLCf|A{wgku<h-19<^{ZUDEmZvGXx&oja-%7w$+4_^9?<$PQMZlmz)8{`"
    b"lfMUfmIdV4@BXeh$%j6lASA&Wb)WQ9DgZLa&gsz!4$Xl20?Sa{EqTsT`KkRUloY@O-!E)jwKKjn`Vh4@AG4nGr_$QLeowP=2)p6iA3A3Job%CzQh"
    b"aV00AJB+8ubOR9Wto$_FzrKAY}!Szl4N^Gb#h{;LQaFZ1QmxAy^ZDC{CA1<Jrs0h!cBVw@f+iy`hboEm5nSGlNsx#}2)Cc>|cC0*C-oy_QOHXg4J"
    b"sx!?1s$EViOQe!CXBfulIU1I1tO+yXJh2xeWT8&rH0xld3=$u=wB+8eJ-OL2qd(Uvb;_>^TDqaR&ux5Ts#l6C|X7m$NRNB3~^12*7{h*VM*fjqlv"
    b"r{b`8b95rr<3%?02JRABOoNcNpET^DR-rXtHbe2mak82p-+muPJZ%ld%KB7akWLvalYF~otnH27KsCoC~2fBxnG<WRRmtrEEREBHRp0ZJBJRiYX>"
    b"%jQlZQyi$P_|q_xGgI%A8PT8O5XrdhZ5m^#&g%Qd4!>o~$h$yVYMDb-<Qu1>A2Io_Y}Ti-6FW1GymB%9-WR72ggH3|+J^$re}0&Srjz9_?O6jxTL"
    b"9zkvO#e@{5QgJD`toK%g`J~r*%I^YXFR+pv)P0^{{$Ntagq(Sk2+lJhDnt45g%XnmY<1b4*mo7}YamChIIkSwNkVPu;YQ)8l>H%GqW~JB;lbN#_m"
    b"jaWUo|q~98Sn75DmL;+7iahtuex`4Q5`_;wkJz^TH(}iSRRVLCs}=B=(wR(e)6EQuRjPcAHWR4T*pET1E~rUKFqSm*l*`h$z%IJa}RQQ$|Li=;>#"
    b"!hgo#;9BxUHf@EXLW>s9>$@z?Z2k1W-&$*zi$5Iidols^$z_vReJ0(8-CB$fRkf8p}JGY)<8u5FRh`bmg1K|uQNH*na2g@>cch6>9ak$LlGVFW*%"
    b"mI0;>#3Bi@@gvo0<D1ywvR)tGoL!yS6z0U&)TFS0a@I(DDg0+OF5?-khAWdR!DR2rI$vC!De)KPO%3JA*Tw8=BVYZ7rY_$mitLi!F*eIfG4^wUK#"
    b"dR$qtr!q7zvVoprc0d@c!|KbvSJgg8SlAE=g(75W}CQTV|4xVz!;2FElLIK_e9`M#^Zu)K83e_U<3A*qn!*OFV_T;F_6U^HZT$U3L=B>(p`kl|}^"
    b"gMJjMwjs0XVK@~;S5P3cg;hKr_Z`dcVKQEdxsb(f;!$SnXCg??0>SmJo5r?`N)eG?pzKQepwOX*`~lzLe}oJr$}K;JKk;r%YMTci{x|9KoCZQSvs"
    b"1#=cZg@rQXe9@S%YoZ;^8l3C}5Ukg+^lK;?n&#6(io~oNs>I;@WRsLg?;%DK=CnfTcUz8`%<XE4!-S+H1cNYGbFpmQhT}7`SuzFbt=C-)^`65QLE"
    b"0Rd`nIu;Mp3PJx4pg6lE8GmzP|cqs|W#rPEWS5vg<Gg6S(2?u4u`sb+MiYJv)Q6WE<+?t$a=X+fK5KpW8v--!{V~`?@SimTVynG_*8%b`XI4|QFU"
    b"X_P}i(qU!PTqAO-ho~O={=J4@jGL94UrE~^r6fM7eJSe*S<qXf@h#Z+{5GD-?5UvP&?a72lq2ds>_(vjey<TyM4o#+R`aHxh@4I6#CUTpho8(%P}"
    b"mjGKqTm05#HCpfGcj?^X|tu{lK0>>dACdbw{u_*;B!m$0vDsd#TNP{*vMQDr~z9CM8fI56nnh*x!Edetzs`1>YrR1ko#$wOOFH75<L?LV4<eFUtI"
    b"II<odn)!0Q`3|s&4>E3@OJ_4FZB*dVq!ZWy^(P}8e;+_(#cE}^?@Lg+ro({8&!hcF?>ZB*qOW~SUD=O03w;55Xg6u=H%~1Om}nIDv^p)?gT<DI)*"
    b">D>3*mWsE~u(uQ7n1GUwPH^RNygc#thbJl3`(zF+!Uk5W_KDqb_8={(iXU$#W;oLu&_e3{iIG3XkRdBy-KmD>~Kr-Y{YXtW-BsmHXlhM8ZbUxC<K"
    b"TW*XlTXs06yXfwA&=_wfY=bIX?NZ4%RG*^fB@vUHxc3^L2L7uic*(l}FlZKYTpy*HA%WuP}w5Tk<dik7F_+!4@wP*B4aNctB3?}}H^MyjPqQnWQt"
    b"7BxBS8WzP4UrGn=rD0w)p5DB9TYC?-lc{YiON^nmG!r8hN{1v2)`>IkFHuYQ%QCG(rG^=C_!&>BL&k*wcK&`ojF4E8~pF%fHg8oI0v~ueOCaN`e8"
    b"FMH7V4n6@e@|VEhn5Vd*pXz>di28gvrM^3}Jk!W=8o<cg2Wd(G~_hMpUIpZJhJ{)cnN0M@s=)*lt%OBJ5O212(EqvYa~o!ipJNgDe1d}BQi4c)7("
    b"FYsI8jz}CM2{GlBAnQF^XWIf<^=N;FH2)dDLlVpE;`VWz{|*Acv`GYJHgp)nirYrK$qCc5R)339v#H`8k1l<e!<0tny~XK`YaeY7HQGxlL%nnTiy"
    b"0AWU1yIwhByehI+@`4J*;9K9bLv^I(c12j;*BS#=Thoq|<|6lFWv9IC$i@Iv!m`h=5ZzQ3nRg`#}BYEqh=kJALg3dNMKEGlo`p=zcPHTu0`_u|c7"
    b"0zq#j5Vv@7jjX->DdTuJTyjDq4sv}JLYES|zV#6je1=s2o12Yp0!<8v;b@v0nIlZML%J>3Mbeu0zU?KHomTqaZAMm@fQv;7B&{utUwx{rVxv<)YG"
    b"!u@H|E2TR<_IrxVLRxYqdRXOKW|J|!&(<1muOreu|kJ06-Aqg!S6tCAUEmw4Oc?m+@Ai_JBX$0cnn--M^iV*R}3wSe>n*hC-+skRK5Vr6mdReG7@"
    b"y3_XCQEB7aCnP%CR6;c6QT^z_2i%h(6@<%Y+sSil~e7XC2z5M^6|DCf}?n>mh%2lP5<A&DO9lg|;M3A%2whuH-HO}78oc?jT%$!QHK>R$l~dsb;("
    b"tvued)hY3GX1H=W?8Ktt2WE^{A~10b5eO|&jYjkin4cyvBH&PI!rwi*&olqdfvxF&RugHQj>l#=w@{PGL06M(_&xnzZ_B%8Z|XICkb&CzirWvOR*"
    b"-hx!Z?aU!n2EI6W8vkHOb*S=P?MfT_G=+dhV{@5sB|UI1C-gB++=EjyHW(R<n07*KRK&--<LiY90S~!*}E;Fv@&hoZ-5G@X&GCJO2)38ovT^pd~F"
    b"7Ao&PJf8R2eX@s*J061H|+jv4_b2G)5daDo~^{$mE6J4MH2oHLLa*k!lwMU6xN99;rD{g0yx0zH9v)2F3pu3=%+Q8_%7l4Sws||owO=yC`e1>1(W"
    b"VLy#Z_Pf^yG?ZiX+fTStO-h;l@k-`%!?1@FaZW|TBv|!AZ`82ffyvB$Agls)^m_F2i{`O0!+fpv@F$1e06|!j(>a|xA$B_*kiEu!!ouBS^QaBex3"
    b"ONP4bjTZDO8`m92}fC!tE*5Rq8^?d&yea+MjkPCpJ6RD61rq+YO*zeedD^f9eHAMeAfGtWWzAL2D+-AQ-nudzuOUlvuxht_#wi>Sg%u%==dw@87k"
    b"309q!UPOUO#T7z%^!Y6qarFwkQa-GSKLZs@p1~F!(&#eUsc^N^wt7Q^^&tU%PH%tl4*>n@M^86oz;`8*-T~u%Wv>2CEjQcH(k)Yt3h80fFhdB$-?"
    b"k5LwJspvn=dy2Hq1|+P>Tbw1))<(yrVHU<1^UnXsi)s1Cx@TvmmK}+BIGqLMcW^nbEO6LC*277sg4iQL4RKkU*!RyaJ~5cuwsMR&RGISMqn0alKd"
    b"83+)Hnc&1vo(&r!xuxsR5!E{m;#<xz1%em=t7}F7mL4QFTy%m>rkA+Bi)>~E7p8$dT#Z^7<^sT_xzyvr7*qLXjI?mPQ8&A_gXtdt(yCw=?2%=BAj"
    b"_?P_d~)^mzo<poA<D0c6Gy~{-ost;sD&|!QqS66%-1E`Cb{gWxEZfcbM2(fG@r2NDhgWad@r<QW%7fW*sAdmDYl|<mPYpv?MJ5e+R5yxhC{cukp5"
    b"Bm`UCLZf(6xVKuyFL5lP+SwK<b#uTt&I^^rg#I4GwcgUHG(xh4E`oUs(K@>^lk{2Nft`Z9(uLSIjy_KxRC5n*`bVr>HZV}_8{6a|{c@n!%9(M=E@"
    b"C1vTJ4B!MI14k5X2<BmS-iTa02$rZkD(WbVl^H)n1!#cW+23)1=KCWs*ykBUrWoY7))Ubn%icokLw{YUy5%ff1fc-vK{qExU%o*mKIA?f5O25QU$"
    b"I7)@2megoUBzM#Tf*;F{Uv~<hwA-xE<d}-6YJoA^b9G1+RN_0vS7kAn%(|ZYoe9k<fZSMUXS<X8hDcF1SSXLx<wAK@)&RsLh?4hw3GW;elgPgnF*"
    b"fOh>V0-Afw8Ma4YvzmbwnsC%Z;Ja#$J*Ye52%;T6eLmj(t-~oUVa9(>v#iM-WE*WwjoKcx&aJf4%yw6U@U>6`sw*O#AaimF7&gBG=r}JwzDXnE72"
    b"0A)sl4Z4bS&PS+(~ISxAp5NUubw5oi4}f3pn=+TijK1sn)sc&Ttd^`P{Fpxvu*VhTU-)=n?A|@m;S1q&hJ~37<Woks~fw4(;vrCbPK8T5!0xe-d~"
    b"{_RB&{Z`}dKn^>LFS<^W0@_ThW<;&te~<fIr_1?bHT>+cOM&DIHRK4(h-dci$Y!?*8*p?VCXz#Dw+tV#5`%!u%6OOMde63IWe5{zxH5@o|@C~N&;"
    b"YL>OZLn~0?PX$~PtUb>(Nrth#J(Elk)g|oqcuY4>?gJv~LgBHUg8UL^98K%}_nE|@X{>D5pdfSNDpj7WjRCsfLl~dF(H{47>r0WJFnJVW7xc06H!"
    b"`G$=D`t6>Zf);Ck<pyV%*(!5ddh>;&hbY7CQS;Jt2v+(uNam`-r%G!xLVfZ9#r)fu6O7yd7{ox;$O2ZH)C-KC?L9f2BK=Q4209=)^-ro)^Z&VnJM"
    b"c!yQ1NJH$X-L4-t(I=2E{>oo9vQ8$p3d4mEKDF)EzCg&*6rKBkNpKk(@^-yHa^>4^W-ru2m?S3t6=Bm7F((?n8ZW7NLVlz3dF^*B58pjG{+>v#AK"
    b"E<mlNAMNSFMBPEHCo|lTk%U~VMosaLobKZk?BQc>R^^?L_AtW@wF@XH~-ry_q-nJ2E*sTK6$TIUR?LRZ>Ct@rXNvB5j=bYI#bQL-XMu3K<BN&1>%"
    b"r?%CEw9UQ-ax?T&(d$$=E7Cmlh>CPu%Ng6uV+*mP}d6>YQl)9e0mpr@Ixl3KzyeW?0|@MAcYPg=$v|2Ri|e7I$fsrr?G(l*B7q<jlwPkWGr2uTzc"
    b"8^=W2VRuint3IU*V3Yp0i|+@TZj3=ge~T6IJ(ecI&_wXIPm-?ovuPF&2Ah#-##jly3kZ$Bl+4eG!52<w{i3q6Ee?2+6x!oV#IB@CuO8KNqI&5qJ$"
    b"T%Fs?^7+UTfg*uMoIFlx8gHpugpj)qYeYVao_E6r;dP%V@1uj-*8=qpgt~C;lWavnpZwY{WsE*$u)|_cm(mnSC}8=B(5M=GX-ip6Ri^B27C%+Qc4"
    b"h{$7kd7MsE2BTKIL^1eTkaq{||`jg=%;Q^1@5ZrNvNPjxbD7VCu4_;)wB!&Vw^3uadoS&h67MW&UK8<zK-n%2Zeoq~)WJ{#c4^u?1H*z0~<KxNMg"
    b"MSwzt|8FiBKp6*)~F<MQAVQ#sM{WTeXxMH$uw8vtgv|m8(z!9^R%a$>r=Zvy&(d90QnfH-Yp9miZKMZf{hy`>JR+LI!vG8T0*I7Oh8V~z)`k0=-q"
    b"Jta|>@nBHI$Y=!pMBim?(Iekit)4VY%0X=(>tRpi`#yLJc|sDKThU1%O5vTl{Yr6Ho<SBl~mEI9$-^d11^b>~aF(jieSQqM3;l02o$beAxA_xuhh"
    b"`?9#nY|TM_@AqUjA!yn;TKn92g2ezmuHO5i%qKG0@ra-T;LtZr9RDPdhDVHG2TOO3o{eJGd6zPztD6o>1ncL(kn3l9Y*ID}M7Ye*FSTCz7uCzH<4"
    b"!>9o)uh>lOK3j)S<11ud0)hN1fZi7w(qDMW6tYw>QjCVx9H;N^NSWrumxPe73P%s)be6$nNx}3C=VH-`Yc;UKGb8dFB!%Tp0SF;clbEW{@}d!g$`"
    b"|2dKuhnV$I5kAyjRTp4MY<clGnH#b@LTl3x0Vw`du*f6tBJOGU6$0|4n$*n!nGIBG#Hh@Dg*TGp#>e4kKGKZuy4H}F_K!`20&L1b(+O;DbkL?MCH"
    b"ayox4Xs<9K%U;Ydf#nj`q*~^XOGmUT%j(yeitOrA<yeZ?zVJN;ye^a{I8OM4%9tS)Pi`G5?z{jIwOK{*l4UZk6L<v`-x`1Lg_4a+_05leFnydiwD"
    b"$8FyChReI1^NT8Qp#QMerr0O;so;ler^cyM5(6FoBOy5)7*97b!R<&@{F#?A@z6pi!osbUTEi~RVA%M`7GrF*|xR*I7!1s%=xAfo4du{iERH7uB$"
    b"slkT3yVkD^gd8})$^Wuj3ISyKI63mNHef;q?8EHZ1kSD(l{)mp<p8LV?lM(n82B$p`Kas-GvEVDf?K5WdP6#941<kPVrHk34lBgkhSb05t&e>v9-"
    b"5+8=v}2l(($2=k@yu$$*B)6en;LNZ)R?1C<-UWrj&ykVqRA4Bfh&U;D-ugqSkKGB4_!!v~Vdb|Jbb=P`-eZ%<(ydkT{_XNt~3e3||6_g3y$kR?-C"
    b"cqlWtK9{5wd-w`15e&f+j*wp(tt@NDzdrXw`niz&AF89R&-sTmnmvf$5FKW3G#sm?Fz{tpyR~JA%u*&u<S%m)O)TWJ);{e#iIi%rW%&*{7B%azOV"
    b"Ob`h_msz}t+O!c%~8Q^`_NrM^gID+e=d7JJYUjC7CFT#qL3gn&Dwx<WfLeW9SOXTcl&wHA<Tt@PS#;5Jmm~lzfFV)>K?YmMjSRUO+&ppfCCU2HuV"
    b"X9FVCA!G0ahD$7ZJ!9QtOI!z0DVrO!SQ+TQF|;a&h!APn}+qh#&DFF^twjZz1}>>RE(h-q8+4>W3r4RuPswB6HCKR5VCE`x1JlPv)OY$gphXwjC}"
    b"PHJehmzQHn_e^5hs37hFNJXDsf=ib-y0l4MwQ{8=M@hY@osGPF%V^OrI54Va5E1RCPqpNT;v+31fDpwjR=&dZDvHu@()o|LBn#cWq^F22-fVTs9W"
    b"uX#u|wASN*WF~U`0ZmYnfH6QTiBReg;)&tI>dxIdR2QDosrqKVUqsA?eY8cc``{(-1vi^kp{&J>1mEitfz04#%S%O90HD4b^0Y8|=>RKY0Qul8-1"
    b"VxYs7;Y`T|RLXuFWkcfpWkTCQfdjlz4BMRWjk`M;7EOn&|xxxMte2vSK>#Gk%n$W%I&@wFMf|2_bTO!a*X3ky~I9C;P293qxap;6+Hut6{Coh{a0"
    b"Q%h1fpkp8Yx^iqR=fM;jL~VKreNe#ZPIe5rmmZx0`+s_*Fgs4^AJ{PKE#RnbXYAddo~ccs|DI4)h8ot@*)oy_enL7$>i)pF{M_%RI*l~N~`>Vd_G"
    b"39uxawCkBIZn`S9j7D&TG3c*jx*4iE4F1tKQdx|6=9Nn#8{&sV=x3;$YO?q}+lfF!4Z5_jKh_!p;0ZIi}!fkSBk{N=>}Rs$3ZnN88q5|($hX~Dn>"
    b"-!%!J*XmX>e2Uu>412007$*S5Tz|D*^>7LcbWZjvQAX!joi{an*UQ4Z@hYUEGCyZaPdymV-h@xE?^3$GR!eQlJ@2K|kA2ouzA0#>E94O+LiCCXZ{"
    b"-k<F{74|c6T*z`Jk)98_+vLoL#(k)hQ-S-$PcmJ(IjB-VsXi%N&(33A;HV7A9TVkBh7<%1s!->DTsdg6EE9;y`Z?fb_vEH0)wTn+#FQ0yf@kImUv"
    b"9Edh@HOW4NyZTTm_fUMV#pjA!|1SMV8W2gGp1j=@9PAq-J4i=e$^MS!fK4r9G`Ur>NyXM$Oc?lBiVnLJp^*ojOU%7W0#aAY1UHX;e-0#b#m?U(L@"
    b"MPYk)=EIaa5N`q%9s>oLJ0Scb>DaC@M_%Z10uRfr2M=Whvi+TQ4zrMG3rI}Ztz4=8qx|}K7e>$K?gCw(LF$9@BZ<&D~wWs_IqQ(_rqhr51!+_?A&"
    b"y8HT`bne5<DM!b1d`#lNCiSY1eIu{l0um$)`SKmm61v-XG|0i_l1DBzeMcrW!X{lk2-otO!Y8;zjXLnmoysd6-U9++8@{dD1brgKXZqNfYoTF@tW"
    b")h$c@J>FKYLsd2lZLK0+>m8*x)vZ10Lm4IqippQyd$?9+dk#j*NW_tRS798o#<cKg+EhDZ=BF`edB#+5-SA2S8JQ$O-FeR={hs{3I<6hWmDlLJ*5"
    b"OO_XNVSaF~ytfQ;bi=-Li%W=TLnbzWh2a*=a~((aWw=zDvp7m*BH6%0LDEP>fA~upG(e)50d94v?zYx=e2&D0mAG<Q}2~W+81oN+Q3>e`7n%zRx2"
    b"XR&;f)1vygWPGq)+`D%6U#yggTY+X(?Swp;lPHl={Q2H|E)hftrHN`m4ji`_TngR)G7YTPEB>_R+icP8aAYJ-O;$NgA$1i~kVOWWt$R@{2Gfukq("
    b"7d^oL_ZhO3|@Td-UQnSX>`Ez*_&4PcvX&fsGJrWS5s4At8U$hQ~a6u^Td3z$d6HPb3T1&R{w~Wz%k}sW@48gRGJ|Vz3(w}%WyERmc8R0N*$~o`2Y"
    b"kY`$sjm{rF$&k4C^2)1$!vea{t)!6rJ*?1tn09y{{b@~FlWE7)lguJXgQ>WA&@(4BO81h;nwrjx19EN6@|^ZKX@HJU%oDW0~y;j?(l;AlJpCaT>|"
    b"*@9<&RIs55dN+ieF84&vSZh1DG%wh9vo_AvJ|0#5sGn=6(b$(&0&RemO$Iveaaq)$XuB<RRwO@PIH(T(8||=@!qBg0=oWdNg`az7o8nnkZe7}<eF"
    b")-}i0=_w*Yte6dZnI%Z~DH7H{|Tx^<gVTsBdZ9!C}r$Rf5)88sejKa^;`h+2}Y%$E>b<4U=@4j=<A<AdY$zfO4wop@OpokWG%nQ`UlR0S6msyM`="
    b"=KZB4thd**-BOH@!#f&~J_2>}kWheJ%vcRm&&oWLc6wXA349{MT@fE?MizVYbN>?Cm*HDhs?W+IsGgEq$0K1{#TOG$MHK;|7HDk~ky~7kuO3oJ*d"
    b"LHMq_i|{gxA-ElXw^IMfrenQ8U3l>4_ts_qwz)I7tUKH8mz^(Ask!we2<{4DAIgVbb65thm5go<ewN{WtW{2+mOP|9Bg!HX1)G*F3Y0|b6zGoyLE"
    b"33+%p>Ikq$S&9l1hkZkbTBn>$6-cYDdojh5JKojID&NWqiINWu$*C1ZdWO8Ydy-x3TQOK<QsAooQsPRLB7Zlv9H;<BCUsgOO{G{;x}p+3!p`E=r;"
    b"k#=&=m!07*<<7TmMW4mh&0(kP<OVhs>$&8~7sU}?%Xq<GKJnZ&wO+ZWfwdp(1I$YIR#4@VUSm`de5e*fIrYm}JFA>5iv}c8W4n}osGiZ+Sy;!>Ql"
    b"ek~R_0-X|I(gNmRKeKtTIjI^Ywe?uHrV^1!d3^Fnb%m?a%cVR7(E^Lr82*12!40u{m=Pw4`YM6=iU4v$Cp%XI~qOousG{&0fV0e4%#~2C0~`G;1_"
    b"91gD`1b9Z*-Q%c|vrshpcOeRhUsrQk-q#F5Uu3KKw1ULK@zzq0RsdQq{pB&*0GyfT7zQmL;G#Tb)u2IA)j!w(+ugRst?11l?9}bW)9SSZ~Xueo&&"
    b"1dDpAN*WhUl&(DpqOc*aq~GKE1X(Xs;?-Nm^&6;>y^fF2l8)IQ!c3RMqD)kN%#x)eB&Cq8YKQasD8f@lH~2Z9h9q+oK#uUH?iL6fBI2Zp%520&BC"
    b"c&o1B43>mwas0`o)3=Gjs}&J${F+pz%MJ>nT#h3|!%yB?rU!)L8Pu+{d9#)r%SVh~VL{4pe%lz}FDJp|w{`WQ~H2M%uN7CXY)6dFv|6_Dr6#ndH~"
    b"YyKQBl6mBOZj6tMJcp}hIbiJe&{br$v3aM&+}&JtgSr@OR#7LT{pgO$Vo^WkkTCEadWv*Gvg$~NbYR;pj<AP77s7z^T3Ue-INOy!dpBH*ecs&8q!"
    b"mtQdxa7XnPWU}Ku7N9ayV^-d$!z4s*cWLa+Kt?PGo#Sm2kEnhM`#+?7Eq~&#z<P4c;@<jz4TR0dA>;e5t)CT)EAsh;wiWt*}Z65D~nzF2r-r_f6n"
    b"AhQErBijwbme*JNRljOS6{Pjmfh7`^=%Y`kruKpuO{&Oa$t$%oP1RVIw04SwChi~7^mG3$5IphMq;Yy|WOmVIKiWYMs$A&$J0f;d^i2P{B(2rv_?"
    b";mqaS`O@j;q@KPS~{zik%$?Q0aGWlomgMvao1^qIt(Nlm;tqH<xp~3xlB4)&td>+O+-vlMI(2H6vMk}yw7G|6F?p@+k);U*yTWfNl!LIr-5P*Ejy"
    b"qL2`0q1XZzi`Q!H+wou^&qgOlN>%??rq{$&*lN2`(k_e~YZ#Znzw;%v&q-~_jwZ+k=l=2=I9SEJAb#j6Br$lOouGB^YF5U?h1R>&C7nC1idZT@e;"
    b"IpG@(N|~nuO<RJpt_;cnR`CZZDMyW;3$<W)d9vNy<7RC}Lrlh_*j7k*frAEs{Sg<~0LT;J7|$c==qv`WBL6dtE2Z8ceG*V!I>tuOyxh@zm#v?@UP"
    b"Qck#HN~`XN%GDVON`)YUjld86<6~L;+OWAcZIua<?jmhg;};J+Q)II^5aKxT*)t=BSE49-6!i?A=v`{d@)I2<rhKR3wg25_Zqsw95Zn-AH5}k0wF"
    b"s3GFz9afcvin&U+mbF8mHa>z&0#H=C^C2DlpBTxn(76tT!bEFC4a;ox-$4T2K`p68pPTFzZdtC&*BTFZ6LH7_noQQ0-a9G&Ji?u3yC=0SS!=-#FG"
    b"!a0Us{frtsV3fwT*1)lJjL~~ZkqbJ-*qfuCAa<i#7&rYb|(v|+6bfQzfWxC&JJLeA*fPy6S{oh+Mh^&4yPo2&~jLQKmfR27l7$=jY0F+iA~rp{|Z"
    b"{<5g)_K%Fe@3u4n|lmT|^M$474Xde&XAQ<_>)7->6X`cJ=+#3v9U$R^H;5I$3c*H(lD9inBhNad&|FpDY!s6+!!AC!tV(p{f#Cv_j5BhrZ9W%bm_"
    b"yA<+8J5-hte0%zSB|R=Q{Sa5k(0&0RZBcVC8`9-?wAcs152Oja@~1*``-(?=DXSe12;V-hvp928gBIGJb?+DU$q}msh#_514EYtEYqD>9XW5W`#{"
    b"eMo8F#Qo;&)R&XvOEeM+hfB;VVUh9eY^6xZ_#6OLD8_(aI902GuVAp4Nj7)^G~8mj`q1-M2M#%{k#dGT0R6Mle34U+aUQCmNk@`ONc1PoT|rIcK2"
    b"sAKUc3T5*P8p*a7Dryuc|RfNU_9@49>D<&J3du=WawHlHXMzEEfFmpknu8#su#Bf{7C5#;mn8gEQc!M|rzB}+mq8|v`=hojODitVEr?+|Mu^k`^+"
    b"6x74l!MP`Pyma2E>->2D14fsb|IyhRkMreCUAmD9Z&ZBUAL4$<>}us=7tWQBs)evxrvtcNe)0C%QGF?(=lO;%(E;d^?SHj=weGvw0$fN%OkB^Dp^"
    b"L*kxwnE2<T%CZ4s+0KcNSeq)+xixtDC(ARYjTT}y}}b)1VIg^*{nO{CuU6{v<pxb_V$%U3z3oh~!DFe*h6n{Ea<I@Fp_3Nw|1g1b_XJTN=TMYUhg"
    b"zN3_S&;wtVLnS(o@y?;UhB=PM;z7CN-?JjW%*8EJ<zGkSo6VP3-BFxy`(d+L<&*+PCgN>OSV%&;+78+~{gnC`91-{%=x8|+Sa2?$Ca?bn7H9@@Vu"
    b"v!Xp57F%z$n=!aGxXk`4NNpa-xsTG%K<u&=EHzPl`m+-<xNL-WEhu7$HI5Mpoic9M_kV3*2!r%QQvcrq%~P?q~SPP<g`stzhl?h@e%0WMPu7c`6q"
    b"z;u0{oYbhl|u>OkBHm|oJx%11sPxo$Q%aTWdIr{lY82{jx{It;~_(?S1(JBRU8=oTx?Ri=c5Q}BRg;+v#T1W)Q=FZR_bUe(!1Z;}mC8yTqzfcML!"
    b"kr`7m-2)$T2TbDu#PR3TPXG(pIC1jL9b%Zm3nmihM3c1)ox#H3r)v;@#6T`(+A{nIetI2N!#<~y?;c-I2`&U;-U<`d*e=%y~w)O*}Ane6Z~^l_K!"
    b"i-Ndm__RLvo^5)97I`}l`e`<yOLEIr$gVuow#6NbJPZBg=AWYNu}Nv0;cd7>8J+fQ~z@!a+gq(f~4FtAQWrm6gq((bQr$q-2a!ai&R)Vg=Rk5=hc"
    b"<CXqD#59fBf?rcih;-y=MVo4z><<XlGGYH=5%x@$VJce563u)j+;y1F@cjo*=wR{FAK$Z&JOSP?Ej8u;S2+J`dW{N_q-p!fX#vgedX->UbZxH~t@"
    b"u%0jKF0LRD0;O4&l|9M?E?Q7RBKx&*;kzT>zoSd7bY_Ev?q)yfH9tv_DKaf<R0Ui7xNVom=LZ!UyU?ut1T;e<3d+xx!HKt?KQQN7d*|)bc=B#(Us"
    b"HMc+O}7Co%f;Rz*qBtLjYNcyB~HS5#*^DO3$A);l%m&8`Oj4R08z4>Z<dNfJa;{Wh&Cm8$#PE-&Px+qQIu)YJq;x>wGSfMtw!JR7xd2-?&uRr}g_"
    b"9}{~(xiy97(pFvmfSA`ccP}XS`#W7n1aBfGG7H4f0EBMBzHWvcj=8Nu?!asrkkLzA=0+fkM6m@NG%H60Ua(v4vhQeMcwODG8iyO{Sd8=M!WAJGUP"
    b"#NL#?=uTA$*%lu7;v$y$A}jJ4MRZq*N?)NeM`Ad%;YV&xJ)7Y@0*2&42k?IE}N$URv$2JUIyDqV|9i$|!olQvDawbVA^TjgvrGUev3%BtVoN&%LV"
    b"6n^2$^%@aRFD+dbqG%nbl-P&9>16A2g=MrXv49dlVv<-9(cu<9Po%#%flA(jsIIb@0%qdsBdG8qB0I5o$IMpL8k)Ux5dwaS?$3K)!8x+gq6~Oy%;"
    b"`0iS$QV}U(4}Z79fh!fAuc{=(aeZ^-eJ+rMxIy2ILXNFGnDgY-sopUh~=Zz%Ua~t6o~mKn`t7t4O`eC_1_P&*v;VI+$C8>4H=2(?{NPEAM8x{D$$"
    b"VxEW>7m;ZV;w)U1Xp{ou(YtBqpUR;NZO^U6(K>4yqN23peaX1KX3~ZA3qtoQ>)T1L5X9Sbui7^lJCyZvw>-g3+8xI(kq%YmJoZYrUv+6Jocsc(#j"
    b"^IKBh0le%=t2jb725m$F#v#j?0a=Fi7V1N4huFqjKJNgd^#UnY`m~DH<hY&X>qKi?;@<>_+v*^L%xPurJzP-MW<x1=_xWn4P0x92Y~9vdfMY)_mR"
    b"T`D>1s@o#*U{6nb*o<9$u7am5a>8r|8YdF7@;>h9cAjMVCam(=K-2%#h}Iw4o1`&Zg1<A92c|1XY$m-<RYLR@La2zdHkK#gXkJ3KzTvo1E5lZyot"
    b"zGV5;VKl5vgk^e~+eHiD+dg*}=%E7zpBM~_Y{*cNXE%1Rp0uMrNti!wl0i`slWOAo5y}MmfY}&qE|C9GAqMi1WwFitARjzm_Cei2f?QtsQe2pJ8f"
    b"Zt<1DCgG=-3!OvKEO$-+}oc6_D$6@cStkwTn!<>OqrwfKSVF+m%5EZDZ+z6NZfDSoB5R*7_<m9G&?ubGGD2C22f~cvP4rb!8#s;KKyZX-5|<xw=2"
    b"GDvcx>CO7S)d$b;Vm3|mmHn^3Wn};i*xdB6s;;xILsVR`il*sgIrTqulW*y3?sn4K5UAmsxHy^gdUl*@-j2?W8E$8u|;aJT2vw{(Mbe93_KIg9}`"
    b"Y{lt%t=#Q@~PF#)TRGrxws{grtuhUdKggJ%i5(O{0d@6&q&+AtyNRDu%-6y@IzR#k~A1m(kO)uScx|WpX%8k@hQCH&6F0tin@56+&&g=_=)B>^Qp"
    b"P<HNx@;Uz|F0RWhg9+f;8Wy(Nu@VvRp%s7D4ry{C=%<GB;<TOZy~3KfD>eU`y3!l=1dwqfpO4f95D;~iwJIW|G(bTy-B#svecuDe=iG>X04`e8M{"
    b"u6P4I>Id#&Wh~58_PM7`0Dk5UL5w92J+M9a<!Rljo%TG}RNP*1>zx*yy{vu3H#x8B$8NbI34+nC2-$@Yc<;62t3rUHH|=xQ9o3{vl{l02F(kv>Li"
    b"OOz^tb<!2)X6~P1WtZ0B@$19D&y{?5s})iT>ouX#r~kIvDZ++42lU@bqx(2(0~6q>z*@v%RSR(e@PNVKhycsW;`Z_uov;eY>_+U~J>GJ2EaYGhAQ"
    b"5E$MX)+buNYOdaPI=R@l%H9_FP(yCRYu+1jI5;0eR%xX7>uh2|%bV<NRw|Q{kD<E2!&q}j1+QhVq*&~5ZOn~Q4T^pK01r70U1j$K|sE592rR?{7f"
    b"7|j3f2UBvc#C^la$YJqVeecmK*|Z8<!nznS|?^SO5SptnRCN?I;}<e2P?V6n`4}CXy;;be8n~`zDb6-$NYn;NtC1kvS>X`<S8*?uc2b|DfX$7jcs"
    b"Y~X8o*GHel~)-p-_{%2<8Fc!Evzj8RquN<;u_{+F<8<6I^i78&SlMuth@r5;m5(aN1A?bvT{jevffmAp4w0iLX9nG#o7s>Hp7a;l<$?5^1r5rEg<"
    b"nL3$fnSch6C5^wEYJoeMIiM$4<v3ewAI7Yzaj6y_qIHpSB;o{0k{#~*xY{Ot{J9G4k-@1Ol*(LlDBoQBQ#Gyj)3^gBwtr>wO80>Nuowk0mt4ObjZ"
    b"nd(XVsIQYZWNQvPp0sh7V2Bu!^o57kpp>q@*df3eIu4l4woW9<s@H$G)rU$u<PJyNifOLB5gw7pa<+`z6a3y?c|{3rt2TP#*Cs4}<V;NqK=Sc{R7"
    b"E9|U@XOQ6o(Y*2R|716VzCixqcQtUtIkR(fo${Sx%Zm^J_J^RGfa;aC_g{k>V-{4&bOAvjo*m93DW@t0QfVBO_?F)p&<_m#w;jUJl4ENlL_xQl<`"
    b"~bcJzDnxGjlc~QhE-D@;gJUf&-u_}?UnYU3%gX_eIS)dlK=nPhDKi()c_<kh<kv!R}^NDy{ff9p5h-efrk8HWqUoP(2X+MA<5A1*n^JljAs3%Mc{"
    b"RpiiDKy+#}ArX`AM2i(?p5FO45)D%4osk}<j{T#v^^bY(oW@3X@<6}pCh{J85T^ro{|`c9zVH$LmUzHo6r{e!SbrMi`P8{z!z`C`a1akOfX0^jhm"
    b"3I#pa(1q{-1dpMC=)@*L1fVdr107bj;S>o?Dg_fDVtqen5`}p+m6vrf3zNVLNdYo1zoN0=>G}tK52<7o`bn2hliQIe?fDnSlyE8QH)T4Jd}S|Ck0"
    b"hyxISNuyU9z%X`#sr*h8ffibWqeKpVTv-f>6tMJ0x~8FTVeAN8Tw$f6l9{gL7>Y;feXwOQ!}dpD`_qBgul}<h>y>2Rx{WwVUSQ)HNtgcEL79{Phu"
    b"Z1*)QIqav-Ui4n&VXW1ru4Z?slV=kTtdOc!M$=|SLv1|0YrJAX@k^M&P!Gox{Er?B!=qKmx5;OWsNdv|lUMrAg{)vk%L2<_K6Fbk_3R9l;VZqrIc"
    b"$u9Fby5l-_?bqxKe6!4blO+my7GDVaAQhPU$zm|MlXTvLFUjQ(witLm+W3hGP!p_{sI`Mj?H&}X|<MTYU0NfgwWp5|8(#)$n)uc><+73Ew4)du%d"
    b"Cg7L;4%EdP`pJL&G3uG_4*dkg#qi6PQA@{xjD-2=66J4R1`3?eJZZ*#Vf|Hm;S&UEXHooN?5o-M-k4J{!>ABS0p8(k95MY2jVP4C6`jOx9Q@U}pP"
    b"L~Ek3QVE0LUm~{RQk&?<8a(|bG8Z@Om_x7Bv8l_6nVA5xNo3Bu6g46D!G5^fk%x7TiyRkqdnx`L2M3;|ctf|J0Wrf7|MYA$8wA9RH?WOLH7E;C$e"
    b"wki*vMCWIo<qexDK3#Tlv54rC8i;;h)5JVmQyU>iI_l)rH^%M+e5VG(qwk(B`-IR5M3m8c3iI9WenOOs2&zeApz81ePrtbYj&{PydzHX`DklYnc>"
    b"y?qR(d@{;`nMnb5k)K6JYbyp|R`fD=0`Q|1)BE02$DwQsHa{&frCZ>+yF%&0PGid41Jj|+lfTRvhz&lLzVGK*A@GL_wQ6|?hU^=Y>?=QW7FAu>~&"
    b"bVJv2HI0BuLgWMkr8c%*l&fkX4>lRZ3OKwH1nM{J4%8QjI7{}neB<$zEk@TtmJ0ub$hM$S%RhmD=IZJ67KSjIQ%x*hp$8C1%JB5<4qIF*h8*J2Br"
    b"z4iz<@J)yx3vLergU^3YKsPJM5~d}Rs3G5WHkPPJd9Fdf1aW7||%k6}Us){J3T2V*Asu6C#6f61w*sY^hm=^Ml}8_)*qb%f=?HFsO~r|6J)+KX_L"
    b"R`c#dAi8tn9$$#b6uS&Yv|rsA?k2wNyP;EE-ISDG9Iu;*9t!x)FV&p42VhB_%$KvRch}z?0%Oec4h1C&bQQJefQh*ZTJm|dqy(?uIDv`QyZA=6w)"
    b"eNeVFs<F)3^0iVsw|d7kl8V?l>w2^``2zL4j%tVU@6q!DmU{+WM@|=4&YmhB0%N7nx$E;ILGg<}-^kc!8|Kg)^S4FDyf4g8bu#tzulLfCGK|6N{~"
    b"dAo5fXOf;au6$l9T5a-Y`L;|SnxxTx;jfk}<Ajt*b_z9S&Fg!1LFPhLwbE7gx{ymK@@?-THuz%*|lOLX-FDXsCwH+HD4OHg}E#x<5xiq&NNexD&V"
    b"#7tTFcD?5OWme_(Nj6!dJG$tQ2000fS0GhUEgBm6kzd<#~uzRSM<eS(Cj!-^j#s1PKP6m{fxXb5Lg#s+_e|ArSEqiJlg6~aA>FgYAVOYL|3<!cl3"
    b"*1dXr#WKm7<9Ex-Nb<O8bt4vYq1y7bErY@1f!k~R%Zyq<qMcz4+>t{E(D$9~CZ8<lC2jtt~Ibn~~CP=v7wGGvH$<snTRSzA=&f4!zH$wNrm_0PoC"
    b"m~|1-ac&ZUCPK5ft$RSqu2O*z3)sZp^=K^%%X<OHRU)W&J^8Ed4ko6FnX7Vp5aJokFWDf8x*Y;Cj0?;MTNt72OLq*ZEQ6mzaM@#(=@@=(8h=#ik`"
    b"k$IqQbxn(O%9iD9Dk`Vl$TGV>n%91Yq+@17z1u*cGx3pL!zzFEe9eC7ARHZtQ5L8vi#(ot3p6NoS-phV1AFWko}DhA8Gosyv^@9;1)ouHi!E2#i&"
    b"`^c?e=LWh?&d=A3}nIj@$S_Rs>jN8(W=BwgF(abdis(*NF-RlfpQW<vWmN4(QSZhxOmj(5e5(kATf57cwE8t<8x39=Hz>$Q>$OYxjwI0b{v`RC?%"
    b"Eb<fwOWuBq(sl9SwsUH|1`NG{<mJwoUuP=)Vp#{V9|Pyn4m<diG;l=UNw&43KF%EKk2<y)8H9;H$en`x@|iKFkLXg4h+>D-(E_GR<3c4PKH`F=5<"
    b"Vo3s#6!_)q`lh0nx5CAYwcEqTd*efCwQIA4fbW1t*P4Qf3AB=w;Oi&p!7!P+Ot7zS5f(fp_7HAB^MjW_4{g2|6i3<y)x<pvwCo-~zXv)AO<ntmNn"
    b"7+u1LK0OiHXTKKz>2JK4WWEb(tp^~K%Axc1^)>N86i6Bu{us|ME=6Ank%Zs)!XN4>2Zj`Soga=8h${5Pp<8A00t{&Qp#0v9S{3s}TWnkhb1?ey>q"
    b"|4N>8r25Qk!Uy$O)289l~1p0C8U`NgRR_bNFJdIXx;l%X=gCnG4~D+`hSX%AA&Q(7T4Jn>A7}<kxDa>eF-`vEEO&yUcurj;zvMic@LBv@2SqHL0e"
    b"A5?q6~){;aBhq>Xo=(!vMa2{?j@j%aTeZENB&rBz7n^67TxLN0vtC3c77K>pJeSEf~7C<x%I*%9>e{3j^5lXh;(wB%pZAa?J&+V5j)d<=3aE4Ew?"
    b"w1p8dA_)TplF_`aLYMrtx^yOb1kZ|g>YTaSv)lK*EEoGf%krOGm@1F5S&xWXeO$aRLaskJiNUcU=W-AH!^w=Awz%I<3uG7TdlUiRAYD7JPER&>Fg"
    b"C2lWDEau<;4o8@F=Ig$XXyo~1s+lnZbz$99R%Yn9A#RQYCOQ!k(`1_HB)TRZ<Rp+g$rkBcx8@*)N9EW$>`@*L~J>O~e35^k41<V*UgkHE=eZeqI_"
    b"*~hy9b)v~sTbDxPe4v-wl_%fB-bV=I#q;OA+QbJwI2TX7!kDhBe{s{wqq?3e*CP<pj;jaLy8h)bHn_ONv-($ctO5yTQtx5lA^hcNws2!b97YH$>U"
    b"0E+mU;->)jE{c`rPPxJWPA<S&hHAq=B&^d$`>fDtxmLH4&zoQIl4FiC<@72>ZOboS8p}&%J{BKzW{y$E}JpK}Th!cdXIQXVy6HgyAmGeXgI?TWG*"
    b"OVb=^M^o>^r11i+lZ^g5yNQ)cRVQesCmCguM28n!=3pd*-49(P8S%1{r3a|Dj5Vya4$2&UuOS+e($-rW}<dDQ3q{AAU`V3u-MpR3Y%?prhw`QYVl"
    b"V@I^F|8C<(^j}mVwBws2zg(3-rz!X%EoQiX}AqMM9tZ5GPvp?6)2C%z@n(nQXS%p9<qOSf#JjffuIc7=M1D+#H;^lS7YK~(e?{$Q9QwbbK#PW*LP"
    b"KQzLMY&i|}P*>O-%*L;DyaO{zI@G~y$cO<Z!Xxj*LAnQ9tz``j6ij!(+Vt>YH&UxyGW;ORl4&d|@`cxlsob`}B#Mcf$Os<81j2tR*eN6ZyVk{^)p"
    b"H&-H*DpWs%+kUc_uDe~2(CN6?2X2)YG7{D@FXs$V`yunImD(;-XnDxg-2pJ;GBhsWI)K;@cL*q0wI|IYTZQjYsl>;@2-a|XmQ@YnPFWlcQo^Gbib"
    b"LR0OHzZiUMe_|nvR1f>h7=|V$13!I6h(K2b*Z5Lph7WU|-YGG!<-AXBV`tU|1y`%2rFbNI~SdQ23=h(+HJ|t_Iujbx*C$wv~Z>mK*+QSF57*NJyW"
    b"5#g+;VO{Nx*M|2kc{9!wgkeg+&f@du<=>0nOh?d;THOIMQ##Ps0@QS`hkcK0H(u)Yb;O)n4%86>EFr*^Kjb}=Xg<H8X)k-o)b39T>UJJ=dx_}v3F"
    b"h}TAWm$v;@nk83kHBtv!ZswJ%<J=>c_Cf>=iR!uuA$1hq*j1s3t=Z;_a_v8RVT0Rom~HnrN}a5ziyj_gU%kQ4hU6j(FCNH?<$pYXw$33uyZ=w5;c"
    b">3G@C>wQS#_teo87x`!OLW?V*Z{W68ilNate#`|Hcy;%vCYFEA_5Zr-Yg6SZE!K`h>`TSxkLLHQHikNfZ$#P1TNJlsBdJ6B@*`0`z)p-bn@e9^!I"
    b"#*hcy@KV7tBU#J9RpAV`8b&IjXTtn#e!(DfvS{npFg$4(es|#>Djj*lTtHHWehx;PwXna)7+*jMmj>))ZO-~{cUlEIPdI^Vh}i72&&7`{N?02l9f"
    b"+N<-baj&X}S2p(pB`Bhk>>HTA_mgRjf3ZcTIs(+yFUt*wcj`z~inOJKk3^YQD%1PIkKy>6*$K$gzF;aZkOFs5m6yIuod$RaZks7H>Zr#yb{L?sH1"
    b"iy|A{~0`!Qsg0BDwn)&4R_+5>N{cp4v4p%#5Xbv^Bg>3(dIP@F+?;#ywS!XfmG-41zV;&c8-ZTd&b}aQWy^%F?iw3&Z>nP3Dg@@gXJBS<9JXuk&e"
    b"1c=^yXvj<`L^pmMIvcWatwH>Y*b`4PsbsG;#>6)=A18u+HojsywH;BJ$E`&GX&2Ua4^8aFPg_B0~xXxCqQVVU~J^7x<xhs!lC<2dS!QD4F*5OGj$"
    b"+*SblTJ4KH+gDVWCbPxl`F>hT<gbhf31nn_0yuf6v#nEl#4)*l9$ET;H2SN{DBkwNgyBGXUW=X@feIPU&eEo-$9?gLzTB)Zj$;ex`-jC^kkmia7~"
    b"e!Zd7rxxzOUlH4;DI%sQX(;53IzRYHF<j$N_;%j7?fPKza9@Jh03-I?YEAOLlIC2xj->)RN!Be!yNazNcAecbf4<%}TmG?9)}Pg+zx-hi%yEH>8f"
    b"{9F5KF%<V|Eiw!jzFSZJ~=JahTxU#O7R6jUPg0p)nRA<+jTyvdzml47&#hJktl*CbXF-SX!+nK^T-(yX0T3RFBs~aX7|tdo}fq*J>&?#?3>S>Ybp"
    b"(?%^}@fVi$}M=YC{36pU`FvK5oJi%Ap?tL~3(FhiDvRtbW9uc(Pc%wxw9s&21l$|F0>NoaTf9lHEhj73(0klvOXPyM~(y0?(*6)#CjbzG>1mLr(0"
    b"p2rkP5CO;>Cu#+dbJ~`5&ePg2~uV)+8o}TNDwCqFrzWCe%z9#k#FjTqXQV`qiISc>9IDX?ob!H+Q3UK;tNX31R08Dlv7yh@}OZvlb;-#&OzI=eBN"
    b"dxE(v^<Q;6Nlx@9l%2Q&sUJ9U`v{Y$E*z=vDtTb@HB{yK`jf&~(%cdSiK;=H@WxLwn#{b5ATJM0bprko0vItXiD-PxTJdnf9p_&m=LRn3;D-blQU"
    b"X291fWITf%CnwHz3ZIXBLt`Rqx+#ABB<~9P89uH8qG&(+zwk)~do!aSAF{=czM?MewLY=O(>ae(6r=B0Q}eFV68SKO@PJTOZfCE&Z(o)Fc>&|lmd"
    b"&?>w3&xwo;c6IGR*JsUAa3F!lt67oXED7UqIcs6MWXjD&vFdM*6o=78!(8rBP=mK<blA*g*rfy7Eq;ncXr*Li#P|x`jrFSP}cN3SYeBq3eYFiSR<"
    b"F@`M<a&`IT4eW4~HmIhmwkDd7Sk?;3lGruN$j6Au-iKs@NbisM*UTPFn?$Pm<;WlZX68YK5x|u0|<KE#qC21gs<MLttF8cnks(Y2;5oqRB^p4qNN"
    b"5F%Cb_Rw-;$Y0ya$9e22ZYI7E40jE7>mMIIUDQ4^&9G-3-D2{r_*8yP${cS!>h8oez)bNMTQkR;(E;sj36Df@mb}TD@2mom8F0EEM(U^Z>T54l2s"
    b"a4aQiIcs;s^0E*<97UxgTlj6vCo$?<4|4)idH<2I+F@>nwnG`$&dB9}=aR{4=9B$KpT?NQnGwBo}F3=Oo>3IctGz5<yjP~>$X?>a${*5Pxjl8j<y"
    b")+OMz%7~9n<%m!0q7s!*;OxKip1rFv%z>`5R8|yXlg%>c*dE|uNP)_-x}|<EF@g#NSFLa)3eX1y9NE8>jwuk8?y=!+m4JsJ>P=HMQX==p$d4V^JM"
    b"*xKcL;c6SDqH#bTd6Mk>C1+l10wH5<8+auQ7nxL53WL4xh`?!Rhg1x%i9;r(#8l7*|k&i45M5*zaji@>B2D*;;m61ydFcoR%13nzevS@&h5O0JTu"
    b"AY$_mu-9L3Su)=kdj#aAGIWvZsZNYi22^909tJc$KL!Rhct>g=t=6qzg=7zWpTyC=KA{Y_D`zXXX(1m*B!}lAs)qZ~LeLCif3NmI7<q(;)WMywwq"
    b"45TJtM4e)F8$pok`i{tU^oJfn}Uhz`{pwhw-!<@&=T`s%Bkd5Sh3)bXNg971<mJCNXE;)klT%b*0@DAs}7}lw%vYVEkFh)udh%f){%;eKkR$D=yp"
    b"N=7`o7{3|6@Ov=iK**$TsOS1Id2wXyBxtFj&u%jptTQd8%&s%Xog7;8k-bw<+@rXed)bdTh#myytP<q>N?A%9(noYQU4nqSch;pa4zUL5qcl(W(%"
    b"$9MO2LW#QO^)CPGHS5xTEUm-xP3o6mwnz9If&FoRo7K@O>*`QxbjHo2L_tp-`ZpS?3!9@3LmBe^#oc3E!_c#vapC+{GlVc$g24l3QVhPedAMdLSG"
    b"ZRLS#prfpINfaX;hd;=d9_Dzv45%kcoZy-*S@<_q{;rTW_JN04Sp-7tu_*ED}*h@Bm;Kvl}53{xZyL85XR~$O3A_6whp6mNlqqY-LO3XFV5NZEi@"
    b"rRpg$4*@i0p!$Qr4UL_c*K3i^iD;ELMsnVE^2%J4pMRP{qQVlNqwOx&O=n*;7I(9%O)(njw61MbgC0+1K(mt``-eE0#{Vm~(l~|ni>31!j$0wSEZ"
    b"kU+lG2UI8)Qfzp%0ENC<wOm^hmLMU(&qs~xF;%^bA6OZ+HNL5Wih}L|KyRR3(E+DJ;ryXhy37a=Jtwn58kl)p`BVvi|QwJzgeRwJr2ww30kc-evc"
    b"DxCh3<%689TB2@v^+3;=#*-KU50X|xhT_|UejjojDIx#M9#TS709T$z4D<r?k+s??F>Nm{Bfa8?lbJ>}Zx$aWybV_Ya<L0LHFNveaVJpwsiuS!ph"
    b"qH!dKlkldXr*K!Wqzr%=TdUK0$8Y%aXk_}K)akIYy=~Z`mSKG2yj|3ztO&P-W|G$i@KSo+-|?c|Zrf&O-b$K{@1j>8NY@v}#vu7ydO>#Sb;YPkSk"
    b"-{#&71P#j$&Kd_XAd(cZYBOt16z)UII?3cxC3ZAGYq<85noo0);x@94OhZu~Mcx7G3|Bl7(JqJc4)@vw#x&^HlBhLJEB<)=Cva>`W1+Cr~1wnlc<"
    b"-#0T|6yP$Se26EkqGKuosF1hM!X*z(ldYDu;;M&ibvUXzebFVyiDGE)Z@tKRiW58b;z7TSMvgjfWTl%ub<mOMmtyIJ=g%?*V{s@QqA^v{<R&#N6a"
    b")Y0I@9eWNh(YjNgwi|{k0+<05ULD5?Hiv0fv*+>xB=z4Far)Z2svZ(qlcd4BI|Jh0@d_f{R4<E`FbBCyWu&oz&8SRV3_b}7g|Sy3SwM_a=(<WfRf"
    b"6D^o2^^%HyqEL19qaSD`5Vl=774RtJ-Y88rF#pQp_>_h%)DR~&A}G0zJovBKAk0fudY9B2a0+D6{@!VRkpJqi5LOnq$JD76Am)}Qy&&>B4<0KfPF"
    b"^}y|j8$@^}A~10Dj0}uvFlR*>Y{MbU9_06p8^f{K0Jvnj{$@buWX7<baQSU9)KzYct31Lf>-=#5{++LNi5LAa-~}AS0FGD2PM4q&U7Wg|o<MDgp7"
    b"{B=B)djGFJ7~Dg+~ta@;3_udNV)BX7zop;f2IZET)qaTFD)_@s<mq(*DOZuh6v@<l~YP{*J{sIK!J2b`8bI_~RV&k&hby<s-GRvYT!SVkWe^W5p1"
    b"h+#Tz{VxcZ1TxUwLlZ!xHJFNYjih-ffN(trMZMD`od4D0(?5kZa%L_Sn{fv1=cFq<<)=Eq_jz{usoT@-B9)a<{?}(CM)USHq-G&eYq{&op#~%2Y("
    b"baE!sbj8E$UA^l{2UEyve7iQ51>c!u;U!Tjhb8IsYB=>6=$3tm4O-3ju)I*o`hJo48fANk!m9N*y&7J^(ii+QY%<2n>w=y)i>SNV#r{^F+)Pil`)"
    b"M4^%tyX62*!!D8etb3W9bNZFE_&kcyz9e#fu9p**r|RF~Q&>|WT9Oo2q<Ur@TUhUTsrbh3gT*3AGwT<D^-E1wdDYktts_sQkMeM%8gZ(;#~H_Epf"
    b"!wA59`90?HkEh2S^8ke)kv%Qy&_g#eMMCB1YdpX%YD&kRW4P&Wj4Efrcxt}Z<8z5zQ2^<>{v-H=u&nC`FbvPq$cWK4Rd)P?upwIt`3FEwtZI6~yE"
    b"&z-F~eT`J+HODoEkx<e$xbanD*w1D!56J`zTk{yCTR)ex)l->t0vY?%t5E*P7ELM*jvHII_RZECr@XlIX?b?#>dELKh<OaD7IC%onIY7v#kgP0Gp"
    b"Fb@?tR_6Q;PhGEDHvx+v3q<M^&SX*O-;6ly{@P}pUZ$*zs>Bfg7xs+)SQQT7>P*0F%dRR^nBouD(EM44uP<iT}Ztx+6W_7E)%`;1?C=Jy*YqmS?H"
    b"dODvLXTzhUtH3M1UlL+F~~g~_c6{UnZEk}W8J6MRn*k@+dSv!OMYj<6>COn>Te(A(jXhmr}|aRjr4URWZUZ>v$eR!Qln+^`aQ<`;az-mb{1JGSx)"
    b"AA{URJI@4hhE-QJ@UY>XnSp3vF@LnFH*S&bVou~hRAxMl3*vj79-PXhnFs<nzq9RjtN$+vKcajGeOudMVEJJ?_E`XW@{iJ;2AMYREQid&@YSZXUs"
    b"`$^@d)XF>iCAQb1bhB&31Y;C{VtF4(h#_VhAoT=3nDM_$VJ_@~?E3@A<(mD`a=9-!8(If788DC(&<2E-N!c5WD{ZXPR+q_e7MRC!0@|S-xJUxb=K"
    b"|WDb{{&TiY6{LnSTKrTyv*b7cVhryK<3BTNB;r0&p7*ebB8}&!c%mHb<Z!ctAWtYy`@3#Yw`sdxKM`b_d3<z-TvZ?z>wJ;bjN`oB7a(H9<1j<#$?"
    b"g(OEYaTw`l5@1AYMVF)!`LKxr9qG5~6l`2;?ENb0zEBC~k@CM~rnrER05e9Qb0w|Q}XsjnUy(p&;F$<dK38oM}l%jZ@Mfl9JjpVE89RYCG%?KVn-"
    b">?MG8WWz#K5Hw^lkjh57G7-y5i3#Bc|D7b1`p4d=Hs>**jd`WRRjn#h6d8j-*wD1;(*8^yIFlv#q8C_rae7a8x;!7_TTOpRy&fyER5erp(HO@AHg"
    b"?LO(ixpcHSHSR}jXq?O712g`ZFQ2$PMmEE5c;Hu00?-zQG=Q7jo|MoSq4#p<mliCSi{367NWes;u~IsUCPRFp9)hta*4=6sH(ZoCY%>NJX45FH9V"
    b"cAPbfx^2m0Rb(LhODEcC%a?KKMlS!-F?mDQ8W1l=EWzNQvd60f1M$u<+r&w>F4LwIWZTLA@NV;d;qYGzRynz>(qxTXf8DeLdV$k|ntGU%u0^wA!("
    b"7U^A(`0{+pfL89L%a#D6+0}{646w1%e+@+NB*5)w|GoVNf~CtmIW{*aPKF6gFO%JzOKGxgl8977J2ZiuF=T`;?uIpo%_!VRy8OIy}bJ!65xvZG96"
    b"j5=I#wQ}fuSvbanTtsZ1>(B2Xu&wnSuQ<7AVacFR4J;S3<vCb>_eC{g47T+&&)rSI6KqS@Rp@He6u-=h<lM(!dY~a%Tcw#$^+Js(hvSon@3T^u!L"
    b"w5eUoz9%@+m^NlV~dCS-;bBk*-nGRXO4Cbap!)k4@!fwEqcMEK<_&?zZ;=J>fe}c$9WJcPUZ?^9~&Nq6YB~CTBzTdKj#R$<L+tNLnxH{uJ|a}uEK"
    b"UhZET1sFfM6iRF`$2<?ha<Wb7WvxKnflYCBEV-eA#qU48P>1ZP+mpSVhe6Z67kbjpI+TmK__Q4XM&F7{Z1R&+=uQ7K}OSjwLr2DdiOfnJtsl4Npm"
    b"y$iK*9C;AD$RywwG;20t-LA0DF=9cI$fHu$8a;CGzL5I96@dT4=ed5<qafy27q9zsv-_vAZL|(5<8DXow!)=)IJOhDU@}niK(;`OrWb;h7jh~&d1"
    b"RouYVm^L+?eT>yoKlas&fXfWi(h{HF{s+Q#GECPmx4D!H%CfQ(cC%Au`PQN&f<|R0R2R*KQO-hKopV>y>51I(X<?cEha7V8s<W5|Ez)OJ5dS#}$@"
    b"aOv6z%uI_MK6)4ofKKAW5q`i}dYVivTAR_}&q4M6c(lC~tW|m|sGMH!dG;?>mkZL9}e^`;Yr{(<`FGo<U92lmIiRnlT78y8)S(OyOAq7*e60@Cs9"
    b"ss>%xL3LJjIgC<-Q%*Amq=~Fe1e;0sA{D9J3`S@7O=0ComCfVf?hxIIlz`yA@F=;$(@pau&#J_3G5pq6%Y}vlApK8ua5RShHseB+L*q_hbF9{W*<"
    b"w%*z%V9k+FwsKF5Oi4y;{V-aPBX^6uCplJyI;5-jh6Ei}*@<mL1PqM#l`@?dumfJqu%<`iz^K|Y{ZmJ_rPKK09A3R-S~?4>ns3%JxWkVo&C;Qyqj"
    b"aFf1TYr%qtcw|v)5(lx?BsNhUJzoV&V}guSwMN|Bwiv(ZQ0uo=`>?gSf)cSeaP<L@t56<q^3udEQnxUuAr-%QeyYNVnO{c?8F*F7&9HDtk?m#1)g"
    b"WQqs{tM1TS^SL0{6|2JhP;w2iR_aXf>U5gI`&Mqwx^@D7l|Y%ATW%>*emxIN0$CWHd<(PKSwMJEl*A66V6d`?6q$)9NJbJMbe*#;*|sv<5k}w;9-"
    b"0yo9*lIMG4}`QY8>*(We#A+~neB}1e7Si8<Qm4`7VSiUI<l%pM_({h#hExXB_VXb6L)OYYF&lA!@)jaYODQYo)RkF7|?u4$6E;owew1s>*GT7Csh"
    b"9Q^EVmfhGd(Tk~`n&_e3e2Rz7s&S3zxVF;oWv!Mqy)*m%B+TTy_no<K|fd#N|AB!7yrAqVXW|%O-r43Km4KINnrZs&Yd%pr`EaTu*!=7Ox3E7?>M"
    b"n;{4n!JMP+bg$KbTxl`{>@2C?Yg{554?h*!Hoew&8;<@w>+PeSyoQg9d2acp~))s|*0w?+*Yg8P;{4)r?iZmpNJ3(OLK8m0sHA=*2n-)yktM6E3D"
    b"Yz^`R)6F=-C0xe$OlANQh-MHwY+a)^@$BJcjs4yL1Fzr0B@^0KSsPC{#rogrEtyqv*xhc3s4+Pe$qL8>Jzwc3j}YWHupF1beKcPR-yMeV<Oi-dcL"
    b"&i~+E&($&;d%%pKp;(6#LfEm2cEAqTCUSu)fMCv=-S#s1jrurKj`IB>1qKxGVFozpv?gpm@|F>&ERln$>Yvfp8m*ZCX*VkGF+UQ0GzyCH?sfxDV%"
    b"qiOHRyuqF;NifocryLQC55m9lft)cKzi)K+f<W=%NED8{8{eCCE^=jI!b1)ul3rn;RIJ7E^n*LdK1Nn_8?dsTzOwC0FB61tZZPR6bQeF;r&G&5Cq"
    b"piLy>23`*#wx%prHd~`%=V2rVpq7oJ7Cq-Ss)-woyRGHF38bGK&B}qCCnCW{vE7%M?F2UHs}*;aUu6uVp#X3*~T30PIb}ZqvaShr&Gt*s6=3k`Ci"
    b"%clQ6EoKtHitB@1veWe^uk3w?$cki7Eb!L4-kO2@lP>pxG#z#V+ka>%7j2ueXRZ8eYumIo4sklW>L>Xwn_28%4OZkXIWIsbzO_<2Q1Og~-LRpA6U"
    b"@}`s>O0^c$QZ5r-qsRX&2}A#tvtBL56w>%iO0lb7MVnAyw^W!8KiX#do=y-ju&W;rI~MvCx+>V|hYO<t83~~T2BR7`E!a9)eLC}}0?H0>jsZ0M)5"
    b"qR!YMN4T2k5CL|Mitpe#a{OM>j0xa!H2rH2k*5CLBlx?I7DrhvBokj>>VXvzf&xQ5Kjw289~QVowuq5$}-StWO^8!LL&~a|S<B+5Cj2?3K?!bf2;"
    b"n6Mt@?ITUYyJsgQ%YvG0Gr$J0gkaBuF^7OZkDgEfhOL!VYd=LSGLNSu3KLXF&ewB&dcfa~8GmM<4_$v|Nyi>>Fy-JBKDQc1_el5<WYS|eRcsNGnW"
    b"RFjtmd*%!ADOVp+o$OL2Xb}@>syQatNK=2z+o9vAC1>t4pXr;(RCvaddjT9CXGwGNV3B$oe6E0feueD;SxznH3YAUrpq6JJ1C*=`ViMR-LFDhCse"
    b"92xQv^l$VU#}fG>BFHMQq&2+`xnWN5?Ah;k*E^m<V+UL6gyz)PZ#%HZ<ZP>dsaGh8Y6cm{6Rehl|&X?)%WNN+$s;v9`}1%3EFjY&VI*><vssjEV{"
    b"+~bF2JP%eQuD%t%Pso$tkWi{ccfy~jz!-W;-!)Tgi3Ef`uDwUGoM3{02>5ww@dixxB+iMYuST)2G)FfGs7Vp%7@l@VoMPvbwk#+2$Y}fK*@W%PKA"
    b"D~}KqZGF2RUxfdLQZzu5@7Bl2wxXQ%d0b_lWQ_f3kH5$HOo{inhP&%pXDOMKoraw~x-|y3qrAWoDC($<jRJnpNTk=vr2($jqTA#MD+_tJP+NrU#I"
    b")Mf60idrT+sGGEJ21UBM-hyffy)hkfgz|%ToHvf34RsMFy>Bt?sp=LuQ;top-mS9oRjmBb~s+OCP1Qb*_UCJrJ{iOwD*4~au6_Ai^;h5P$oX!I>T"
    b"g|U+CVoX&TZlP)9wShK5=lGm-)C?HT5<zikVdjO$4f+{_id=*Q7`S;sH}`Yf&K2Xguei|WMo7d6bWF!`ZHwVMjpii@GN<$O<0{^R1IRI^gH$Z>O8"
    b"{c=3L!M3ufzpm7>xMp2OyE)&Q2d=f1S9*Qs>E4ni+68dqlH&k6b~Y_|xZI&rE25FXF_JdCi;IO{Z5PDNTiCrE58<fjcD&N`oFrPCVuv&QX>wgely"
    b"iKRs?>BHb;xdk|_^pZq}WMDd|7)`H(^%uiDKC_p0a!<)3Ehob)ihw~ABZ}v>cZdRzq>0b}OTR}Yl#katw25Q+&Qu_FnAe&>&7461$y*oj>5Q`XLp"
    b"pFm>t0Z_oPrvxzN3LM*~o6?%v%{ey7mXQM&-DtF#Lr~BEW1k(Mg{DcGWEVHpkY%M0r{I=ReS=qw@8K?{akUA}ds=e~7cv1+AfstCpkvl_+;uc>Xm"
    b"0NDKSepBEH(?ysSsn7*tbrjI49gcX#17-<)QLXIh4zQ@>#w8usU^VSS!&4#4pgr~))pXQL-cZVhnVfE#A3c?bxmT^Z$U7-r@;A>gxj4Lx_pr>ft6"
    b"^=49Sfp`u#N!u{LmJx+O|Gb!@T=%*A_$;<XNy)YpBgC+M`sM2e*QL2*^y#Z*bltX=Zno^fV?4(Q8COPr2roNv_`Ve)AZv-+9S#27j0_T9!4dyZ9%"
    b"|fbhxLaV<A3HS1<4b27)ccciJa0;Fm6NS9ok*hYNwK4AU?Q^RXI6ww9<{(+y)KqO&RA@7HNp`vj@|4~15_SosveMR>+3alYMMY++G&b5Ax{NAKcv"
    b"NU5&L8D;)Q9gh1)$J7q-|JVO;4`HZ3Y2TMx)-*XtGVQI89;qVd{d_(l!ZOQg(8X1Wg@&+U3L&?ab*{IreV}5KXjK>%M|NfiEHK5~F8%2gFWtK#Qb"
    b"RB<r`1f=o_fDGn0|A1#;cX51PVQWD~0serOMA8Y7hXnwYAk~gG4ZlcQDFHP~^HY!<#O!Gs35EnY*w2Z;%q-Y_kI#<zLuhMp*~Jh}xW0-v+2|vZoi"
    b"rakKt+u%(@b=>S|*D40iE-Yb#&83i=*OcaDZmp|B$x>5X_5bJ@15|Pqy*9hI<6((e|feAAXpmZPJce;02m?7SQ_GpOaR{#5wOr|ev%9iwKhJ4mqd"
    b"AzQ`(z~hVabH7Q>yYxV;<nw}(+1OfNhS{OBw`nq$xcF>S~8jVG79z9yol=?w-}5kN>qJ<xM96qU7es(m<LpDcj|wI*cMx@pOW0^e3FwzL_M5vZi1"
    b"C`SShmv^hp>Ya}nQ_Zkxa9j1<I}{_&m#T6Taj5B~|JPwzaSB8q);oGsfV3V0FXE)o%YEe$=mm&;+rC4s1Fic#~FL~`z4_QU;^GoKi1WjaE<NpYz2"
    b"8aTy$Ic>Mx7fr`4tzqbHcZGunQ+PJ}QcCNk^>=J?zH<D?WVsyXYe**>Ar7Krr1sb{YxZPOI^_MgVy>V^+|)vaQC5bk8|=|97bZZsHt_a7?dg6~Xi"
    b"U}=ltviGlmp|@9%v6L6vyOYMspnX7ASFpcXeS?@EjzaVNL~6xXeu-cA|&`S}KdRQln$fB%huWb&Fj^xvx=<qLuGiZDJ;zdO~sqkYug!l{i7w={<e"
    b"=sPNvd*63iL_6598pHaKkPAF#$M~?}zHiKG~>9Fu}E~m6gVdH8oGb^N8)rGJdPLcEnpCI*sm|(jb`u5W3#>J{p>;Fw}%?LCYZI+XA<4%RSl1Rdkk"
    b"Q~XP(Z3F(X?T<D^Z1+HmkQ&W^pk0jBfE{hQ|dG9RV8Cd*Y{P;q(<LX_5ew3ovCmY!8AmK$jZmgXZTy)(T~M<<1ZcV&jK3B<Hv)*eK1KbW5wSB1yN"
    b"-tS!CPtOZ7t0@Q4Ikx=|&f&?s*YE3nuJ5*e$H=)Y&>#J-)>-Uvg8mUi{?1aZFleM(9viXGI=wK-tHpA>l;wglv0&flhZ!xFy+BBNa&A99Rgey+B^"
    b"3th2u@qADUfEi_vv}_VEd)~}k0=hn(G|I<IxP0pk$7K$4mvDb4K9qza_Re9wRSq32aG_v-*t`Pi9FZtL4A3sC3-6Xv2{D>6o<|TaW`jHZX!5BnVN"
    b"PTb_s`57-gvA`=;Y)^i=4Pi?cCX`x|0P8DnxG#(sf!V9tW)q-yihDDv(;lD`oxXl<!x0;QyevAPjz_-78G6#HcUKWzaNUWwfOLhrWz^E*%sqd+8("
    b"Y!DtTcC1Qca7aMmT@`;4)Z&k$c8L*DGJ2Px*jF^`Q*#_*IZk45|H$^muqIx5rfJJ&Nf`P|w^$Bj-k{`pC)&EaA?aFu?`VXkl{2`#YyAd_pN7b+kl"
    b";c+?XtD=U+{7q#w;igda4(4ZA!W4gdi8BH7m}g11ekIn=4}|OJ&5engL8SS5P~+f@#O%nrWavQZT@$`?&J+v78~ID_nXVPfJYj>XMz^MAzd5iP76"
    b"28$9%lsZ*3#29!y+&UK&d?L~uCc1Rl!_2QsAcEgfKuAK&Z^2EokgzLTO?kp>)SlZPJNvD5vw&ul<J@|eY5o_Y~w?Nl6^--n%`&_iw`?h1tik8l6H"
    b"DZRlj3b&eSg*ycU;hv>S1`G6R$r+o?OUIv1Lj*2yOHOT|b1wWHL7z+zLUL)K4K7J1-JNI}ILzbcZ#PxI2rxmbLNkMzmW55fO_f_|lT}o{Djm4%(7"
    b"b1Af$IB`&^qu#OUpJn(kQ^2sX=D13kduXbfq{o#*T}TOC`@QzBP*h0!xh_IFri!$RkHAtV>!&mRdk~JTzDbIJ&xipjFFfQXj_VsHjbrI$YRum@CM"
    b"k3ZB+)Qm9cW5mlR0Br~mC(7PzKi%mRFP}w?mc)=tSY1tU4?lU7Dm5^*IpLu%qxOd>;o3G#KBu3~<Nn5TxFb`-nuM%ZKQCz+8m22qls9zRgMDl{+!"
    b"qDshY6yq|u^i!71=#$D_`_K<CpwF=$A)0l5xGNATxD><Diro|(315GJ?6Rkvn}keXRb#v?`|{^d#`=WGbxoA`XriGI@hkFQTAf|g;5?<=rb+=Z3k"
    b"%?hf5YP0=M_uZUy7qUPIeP$TJBKb*<j6OnXJoEtOW41xLL!vpShh@@hFTxI|C%JG>t0C;W{OL20@kCrf<I7DWP^P9Ls>MSG3F@q<0fg9o=q4&ijc"
    b"bT4U3Pelt40a_mSy|q5jLxp8zW#dDqWtOnR<vDDz)nGI<hZw1?Kl9AaI%!-p((M!8RlC+!H!Q%PG2uW}qI*P9M#R{_M9u}r%M0&ga78ONirm-U(v"
    b"c*gZj!hi55s_Hg4E}W<tKaJ=+#I_>s_ioD%4Ey<k3ys%y0S$<raahkn&Kn;etlS?Q)pEC0}IHSs5=lG@;8hc>Fg>Su1Jlys&l5BA>=#Gspe%ZAUC"
    b"7;X-{ds->t?>{m1%(`o<GWmtKMs|>4P3AUc|<SRmukoafeYB|wO8d17bt5MX*(MfvIe76$i*cz&0HRcBzFryRS%W&ptgW{pse0mnm-?KkTF{P@hK"
    b"T7>Bn`a1zMR*`$lcls!{+aychr1~gK7Q~_qn8aeJv!v`)Jn>GCIPUzN2_>iyXJ?gBJ<w0-h@@<wrzOu<d?W6+s6j+6j>p3d|(CEfcBnal5;r6_XL"
    b"wOi6G`TRdH270ZUqie}o?h(C9nu(h>>K3GoyYkMXaB{Pp)|mx0-(^H*wyg(dWyqxyF>-!vOz?`8e0P*H+}8M?OS$b<j86}lwwTA=huuryUcNrTBH"
    b"(8np<J4yg1{tKx38NBs}#kHiW^#R}HzxN0?tw8%$qajRdq_uf)65*q~MZA*PjQV6_$^ut(nQ$D}IX@-TRV4)(MO`V?LtN(aTSkT2*`N>Pala4Hg8"
    b"maz4dHDaPKEf-)-pFiD&cMGc6NC?>wE^aq0A3u_-*qJeY!<b&vU(C#A^}uH;u%VI`YRq)u1+qwKJmfYe5SwDGCTwaJ5ER6fZ<pC=Xb?UGqHUqv9A"
    b"aNoGaFmNBswFTiF?#zpNjs51vpp62g*l)p3Ooaz@`)=@{nRQ$rse26&U6F!%le8wlVw)t%3SYjd5&GQjC%qd<qt}<xrHPEb8GJ|h{`B&2>cqD~i<"
    b"PV!g(wpeQI-|?DpK9EO(T_5_u*iCW#Ih!u`GC|F$U#6z_w`b_bePRN;qq(vNX1@)K^`7d;(&x1>b@snb+!5u(5t8@>e?uv4ZT|;Ji1`Xvy@oDq=m"
    b"`&X-_x#u8@ymY|)f+*ok`lKmwLD3O`2IFW)*(UJI0PboP{ce&oZT?INnKHRtFaJ!_?9-wZLL71G71BmFA+lvX|#atXMT+VKUCacT>nTGA)~oF#B7"
    b"a5#BJG+B%`wC!og9yN&x0d#`)tGvj0(%?GO2!rBSE~lBFt6~1L6Gn$ZH~lx8r*1imP@_|+;>c=J{2&NA0!=e+e#0lLe-m+6W*m$K(c!PVn-3vq2C"
    b"ViB2gqHU8(UH<g|=VGXOT-(h^l2zsPI%<O;a*Gx{>Heh^D4zkt^8(>WW;1Ij^bP47ggMwG{|OY*X8fS|FK6XV}{o0ayd#FsZc>HM!RthbFQZbUc^"
    b"cWL`W?>TeFVnz}^^pmOwFm;gvg^-6Y#EsP?G01X~twT)pBOmngxJ70Qd<HSrvtFYU=9M9;Llf}Zp^sX`AS9cu!wLoBU3pT9<qow+xje(|u{N@K>X"
    b"SZ;woBu`5HnG7?Uy{QPGEKy+{b<jh5*%+CdDNn&ATGojNC9tOJL3CPG|H;%-%-R=EObbgP?Vf^^|;1dXW^GuH1@-sbf%saQ{*vgVD~??SI+Z*#nR"
    b"tgJoE`GaKi8t7}~ypvB0D4AFy)==ddm|=_Y>op|!Bqd^wMPfKR=2J6(7IEBKS8x<+P0DDI?uqtl>de%KFG&5>!7$&AiYsdUYwicU~hwlZm}r?X<I"
    b"Y_%B#R@~yNFd5yS&-~k*)gN0aJyubO4j#vI?_$?p04<pnu8;{En%%MvsaK6XmN(vWaxyqMVG#-`TajrEA&IFa+*Cq_<nk>y+gg(8Vqoiw<e>v4e}"
    b"X_)p?2P_W|1dO33}`=2QxX3s=k3NlzKf{D4j>Tw;{+|U<L;pCH|wdm}dQd1XB*X?0M}!a;LJuJin4Z%|XBZ*k^6)$UmWkM&{)VlpsrS^t+^Y4HN*"
    b"XEKnhTgy7O}U)wt2__-lhJN;SrmkWq9H`xyg|GgonntN*bn>oU)0)yvOt?|&4y~eO#vg=X%YnuvL@-L%E4pI%vBjQT!TL+z0Q&Sfkl+}QdY*3G6v"
    b"OHmyBT7RnF8gL5-Y~zA4g!~}#Fy9_-e)uXH5;*0&pxuECz&*V_YI&P0Ry%E*du${J?dM60;q(FYNz_vCTR*Wt<X&b`H^HI0TF|62WExApDr%bH|3"
    b"B&w}IWbN!KnJ8%&*Op@P0Fc0(_a7o7tkdFe4Ee>GghY*JWBW!8*6NcdnU>CX{IIGH(ZKYW8bUt5lvMm95x8_fANc4}}rgz5cK$@gg%#HTlf-bK~m"
    b";~mISax<iH6Br9T%foD028nMyBaW_Ys;9>9L4|56x&;c{wGP7<mhhSlCP?3(+R@rorvzwc@3@3bpcAJC`yt#!7KH~hUgaTHTaYB_+(0*r>*M03jN"
    b"(4-W9S&L#@|jp0zdNufAQpXl+<FD1}OcDDs}=>FjnI^=3qI|7%>R`(ok7#!l*)UUp(OEM>z-N8Y;rWRq%e}2{t_5B1B&{ccLxQJ&*jKH~+&2{UVU"
    b"R>6kT{E63@qbJ5{qjWlQNn#-4bnzZT*TXC}{9Ko8HgU2V*oAd%VGi19@dY!<iVo9w?ftAz#?ZJr3?V?eQDxcV!H}jk8+EWS|69#22|HCa^nI-b&{"
    b"qg^*4I~lo-;;vB$m9VPSv!Hb8N!B+UCU9BmTKN_T@T|rv<bQ<uOkZ}Y^}svjXiGllJuXuiz8Rf-&NB{+$w_SmTjI<PlJ{w`$Ra;E5XjQ9+T2MXsv"
    b"mLvtma^d(59frp1*5U4<NCk&Va>A?iMi3t<WiHkA<tVP~oxAQ1hTII^rGE?I5ldA4U!dVPbP-fm-4$WovOJAwl4v-<5-*IL*q@wexRq_HKQ1c72Q"
    b"w0N_dGHq)PCN;^375rZZ>4<GMERfgE8x}Ms=+%@4W_UTLkqM-#uo`9@BnlsKMk{-3<P%u)&OO?q8-wk_VrOjheMWlqZ3rYf{^~MjQ7;puz@gpf&Q"
    b"Dqu)^4c}>JwttXZbf*4`@p=zmAA@&-UFeDI@t4=``LYX`S3GW?{MdsjwY-BG{dovHiC|LT%+A;JGcogz7>?=jzWdFFdI@dI>Q)2hwK1F}CgYK;%u"
    b"YifDI9qB&%X2J_PP7I-Up@#mFK7SYkHq7m<R1F#USiuUZ4h&%btU5+!@LYmwxR+B(cpy4!6d`F-ms^T_1?wwzI(6^QHQd4}Tuj}XP2caC*c7~_1_"
    b"JxOPrF+Vw!Fj(qw@8*|QHJLhSMB1JyX1fGp?;SPOt=g3SPCI#M(8=HJ>wkIFaLhEt}%GMLJb*7{GhY}q!w^6?!$mt(;3fOt|8)*Y-gU7?GW0jxH_"
    b"V7m8Jdxq~v|*2N<hfVPvQP3^A~CCdOm^Rq_<%^lV~)7t)Qg{C?oWs{7E>X2NL$e5+XlC))1+?Oq{Cv5WS9>oF-mT(w`)+sN+1g!f+=?JrgW4$N@#"
    b"Ax6X|E=fr$^Iw-HJ^34xt^HMQRi}}_Y$?D<I@T=ILQZu5U!hv8bNdn{1TPUX<70NY%}HAR-)($`tm&-VjI;$1f=9=ss%6jQMdq+GQMY2!W2IjvI#"
    b"LLlvqz-snI1B#1`uhQ!ujutF~Z*U<(e#_pfd5K{#Z+jfa?YrlD)+SdQQ5~GxZ5_kh?hu>AQupeZ!{eTc{_xz^hujH}xl#v}y{|J5Y5Z&EcVLS8dn"
    b"aUq2daa#}-HLbdn27b|0+-^DM7C%1P#N@BC~lI<T_59?TF)o&D25>=e!tP%fA2WaA}%TZ%5LaR3(BBEKLF=^yl<Hg8Ft3ow%+6{J2Z(-DV`ek6?X"
    b"Y*e2JR%PSX`|)Ef(F1fIw1jPkT6)E>Vl>?MaEDei=RVz^(+`TIQPKHjk3rZ(PUR1!}Y{4d=yoS!mKX|`FBAq<jgD2OyFWdb4xJ_LMz!SVh-li!a%"
    b"qsjbg}Ib=<%54c)15R`Pknv*Vi6Zo1_J2ERXdTDvn>T6Cx-mPbKG=pe^D-kF;{I4fv`2*@<y<h<w;V-)$L)v~i#vr(dDCI-?cC079)mv;N>@_Y%3"
    b"CO66C#3g2fL#sWdsbol;D<mi8;I*;HoK2fxxcd}349Fr1!L9XVa8lIHpc-O}z&*7-pj<KJQ9qtb6K5=LrW-4BwK-yKi`QZ11JOCX8er2H7C(1=Ua"
    b"P-H_F<?JJH0l=h*q=>ONxtd$^A;yw@>okl_vtMz;13OyAMn1J*;D*lTHkQ((6%uqqB*)08X4XdR8yl?-%eRk5^ri9$M(iDf76VQtM0uA{@K?CCwX"
    b"k=g^OcRU8*<PfgR5+P2@J?{`Xu=-hd8-R5rm*Y6a}+d}#%7^3FB*MnpY9_B%KsVx2us^D!<QJZZjpb~Kp^SAZ5qwY4J#iZ3-{M=95&$};sGcoBXQ"
    b"wT4d2PiFxk?HP?gLb&u%f!u>xO>(p6y=H~I8mh<B=e6ZcRn>FfmN#SE7J@#HA9s^(?{COP&H8y=`YL3lq%sBC|!(+v77v{CGq@X79mJwZ~ZB5!$="
    b"#=W&pAvWpdJ$P<^@Kvv)8`cR|_B4T0i>s8dMnDs&6deboO`%vNb@y_4~P4-Ykpl(xuG6Gg*NCpK-Kg`PsU6y?1~GEfXlvRCfI+PN?VG?~2Y>AXhZ"
    b"^rdaSspy`f%_h+tkLqB1QG=NkYOQg;giNC1*KQYu^|GXd6UtH-U*c%o>sD3N^3PZ39Sn0z$n~cO)*4HnfDwzO6EJ#0taiagECvRnUr-=hszlHOEv"
    b"7fj|N1M+2B|3p#Rd>OilrImuYSb>-#5{SzF$!EEg^d5n+rL|Jc#tP9Yu=NIlEYP1Ie=x$>#s}YAw(=xSp!+q5t;L@6(~|RTM-bV58-k$zi)?@DkS"
    b"Dx9<W{&S}?~x=`X{z#%iQ4#@I6BibU(5IRRqxE5|%ZtiiWK5pdOIj`D@(5V|i+wYMf&D>R?F`_@;xrNN}lR-rpt<*c&o(1ahh~ur>q(8t%*6J);;"
    b"A<{d0@j!{u%cXsLf;kv792Ptyk~XxP`Pegk7hT$eor439LWHVj7C?jhlnw*`K|z1=18~rxBW>hM1A~s9jR=CWHl&PlgPz0kM=Jq<40tuWGLy|Q~+"
    b"D!d(d?n6h7$R$K6-(?!x@?A-BxhCKGSp3WR4ik^pVNA(MnStPxl7l9khDM#o$!+=Q!BB(83Du_`AaU~=C41*1EK-c?1IwZg(1{%wa@sC`zBi;f!b"
    b"Z|ts<hR|L6cSl1}o{IUBxPJ|)qD?Vg=AiEGnN^{^a`LUPe=_tvQ-!g3>{6o`f)imsG&qNaH^%OXn{*&H2`KM<=0oPQk}5a-uw45&!AkEKcQnXBAs"
    b"LT-x5nxh4*bxQl@UF7E^v$j9%3Lp4Ty^HyTt<-*mHEZtQ-k)@PQno8qoCeqVIZ>i?Vm{mz)~NprQAIR|5-M8aPT=^yhY8X*r|Y8ZPd%E;xNTfm^Y"
    b"KoX9Yq=#r+>RXp!wzJo(;7JEMZi@(d*3iHpYcXiTtu4-(z=h=CfDRNd43~jgb10!da<o}v&u?8c7dwo-=Cy1Eb`M0dMDU1=A>{5Dr0c3(cIZ<#7o"
    b"3w54_MYuDlytsg`uO$BdYHbzVD*O$vOgD5XeQx#B#*)%q39=$O4I1uzeINS>f9%o*{@b#I>Uy2;#tPQI-rfCL}pl($-7ml3!{&Fs0JOO<SzpM_vc"
    b"jdGnRJxeLQC8;QAf(;Ggq)4~%1}&bBl9er}rdjT<{Mr-e2P{e%^UpS0kxRatf<)u6EVo7)@u8%7-N?h)seD|jiTJubls(0x-d+XBS)V~!gHn2b<~"
    b"!iZv$AU^%ZB_62UGEx)9KKpY08E>3Cz}?j4;_cHpb|Oz0b@L3QiHfRjJgu*?PO`IA!Mox4*nqCXwT+}lI7WP?l&h5gqM6(IVLi_&_Ho16fKBc5T2"
    b"Ie|Q*Fc@`TG|OR+>y7hnsx%xP@y1s<X2?r;Zxa*q{a5GHFK(lc6Bk2x)dT6#r4ZSMqXF`jXvzt^{Ju!<Hu2MU(7^Zz6zbo<lPFm$9c{5PtF~JOAg"
    b"?&o~kb5#aZJ;`|8A-JnpI;FJ2?Zg(ChnI!QHZcTSXrYq@PyJt4z9$2y_aNQyxdDM{OTPq+_XKAoD{`x7E3$2-7g2s;0S)@u$3=Rl?eX_XQh(N<(f"
    b"qw@8$~pCJ!-2TikIP`b+IBrM)ZNE-UYn1|=h;B@iZLSoX}CU7vxKg*kFvn6GGaOVS}DN-Cr*f?i1m!ix^;6@HguK0)3p{JKq$3>pN2^?ezc(^I^v"
    b"N%=TgUA;2T7{vay<wi+M8TGUtABuDc{;XEDNq%~aPYny1|sk%`=sym+Ui_l1|CmL-L@u7aV_bE6GQ86Tpg6P>uo!ofye#zVDthr8pst^`(0zd~s="
    b"J+=(7d4jC8cd!A-jsgk-|8}*hEwH{_ABLaf!0q=THKc2|?7y86+zVX89GAr8aTiPBs?h+Py!<I5yA9^)SZe$~e5d-+hvmqMqn3uJ)!{*j!pDv5d3"
    b"h)r<4!}+4!e>mw-o0u@w>}$AKt@{t#-5{Ip$E7+kYGL8yki9Kb)IS#s-taFh>}2PFlGP@aCds5}wlZ(?QfFK43OE4(t~SI$BfKezgY0{Nb+caBNB"
    b">2N;V=fvg8lhyU!FwI*AdVL2YbB@)1Kp#L3V_zGCzM+0Y75v<QC!>g!;C0|{-I&W)bFrewfq$x3Rwdrm>1(JP`*Y}m@TDqt;NF?9Yf*x<S#z534h"
    b"AWXk%jimi&Q%Pc&iY(U^5u(|L<D1vD)cijcYU)hqhcfHe|km}%)y!e3YRVC9wx%YLaaLJhhY+55n0lDlhgTEGld3FMbi5d<Cu=ef$?0kdX`RvoV3"
    b"T%CCM6->^A$-`dg_<!P?_>I#^xR@q<f~4Qp4rG0vG(q`v4LSKgas;<U|^bBBhE7E3ZnnVo{NJWq?C=%UG|Qc!wr<#dYS4+y|-;5RLX8p<_EC4?Xf"
    b"A`Y58(Jxa@gmsYb@+x9O<v%Ptg?`JIgQAs&^x)kbrO4?W?O5}AkczA1gb#A~^V#wuj_lCD91S3y)?p&%*W73)bSUhM*MZtcb62vWV`Btim;~H&>h"
    b"DG;Cry6NJyHSwB@dA^J5YWJtTNh7M45za<WGr$_(;kzLYncR>NJjCr=^hzwF!T9TSoZnXEBfv#FAmoOXH$k!J=DBjd%(>0bPgLCAee|g%q#Bf2pP"
    b"7z=gW{5b^D4@6`M5+J4iZm14I{=?@xnom(B2DdRb>e#<{1xD^`Q9m|e;ALss7>kMgX10YJCR#XYS-~u4wolW1x!n)nyDmQ~qE+lqaGO700G$vX}8"
    b"nf3u9Y$~jwB&~>qT!(2p&DgM*`8WaL|el_Kq@eA2J0(gPUBO>w&t-TL9RZE`md<x;9`q)<J=j?a|d06SUV$$ML51gfUC(mo)U083yf+?IkxSi>Ft"
    b"oV2L`37-zH&!E#QBsR5U~;cZxPTmR(A^6hlpH5y2(cN;-U*gzUfOQg$oHO3%7(OEwq@X^1sT+?BuzcJ62At4x_g=31EY`@!`3(9_@$K9%FzfgYtE"
    b"e%K?q9cD{)!2@~8V|tBwBYuY&b`glmkZ<Y7hiR8noo^C5ybc8t0)k8HUOz8$FVwbIkV+2o{i_KF#?@y*MXDTpe~~eUd!c8T!Qs0jIz4zb10+Qb&!"
    b"bt{4W|eP+o5dBpa?w0skD?wMESR&Yl5Lxmh|E2!PlNDcds2p70&4p2^8T}fanP(XZdR7#cR@``U_stF6z*>M5lXl;$kfgin}J=CmHR)Lo%t60U3k"
    b"n8a5*DB~*?fHTpi7=#GSNEEtmbNfwNu+Jt_Pgq)DZC0u#Z8T|LcIj3DB?uEP}M@cn2WY~6Ba(#!<=pe#vN_Ph3R;oXh5eX!SyU-(LQ)8}jJ~|1Ou"
    b"G~EX*Q~92@qJ|z?gU@)1IjK#0^N6Nc#`Fz&FdNLPQ(np&9uxxVCq##0T(-tDf!<E7SCktUS0yezCC&T;h)~7G&z)^?G-K@{AH2n6nmH$@TayxOLh"
    b"j>|Cba=0MzzA+`Pj*gzAkOH5uTci>%OY!hyoUdbG8m%27RzS8rI+VxhgH=%)<Mbkz7xNM&_)>)f~mZq7vLP)D?jK(Q+n<NBjDz=)V5fcWknAk4Ch"
    b"#(5XZn|Zt)VpwOJaX$9?_U?T$R=jH?20l8cA{<_)nt6r!an&k$hEvyK>oWiTT1WbcY>oa5`7&aY!%gXVAmF-SEbFqZC!0&T9UfsE+IwE~f)=Ott{"
    b"oD6cVgmkLN~o&{~$%faH@=<uMDA;wfg->Un5h<?ft6x;x-{Zit%0b$cp*1D$Qf<VN=bkYO}rJFOSjT$tQ6{B6&iJDGbnqiXpqCNcmb044Y-P-d`^"
    b"1leya;uM-c%Frwr^N9Nv4eIb%_TR*R9sSHmj6r29u)XNEtyqoaR8kfb1rqY2uD9ZJtBxHOam}B1^A3s`UG@mq*y6u5rUb9ImIA$iyR(D=vulS72J"
    b"GS(;chu1k2o(+a8QH^%;3Tg^HMaR!!w~+|ItAQI*gqc}wNM|Br>u(^d;jw<T)cSpPigeJ;1_eU9=I7W---|*9rQx0Z-0GiD20JGjrIv3YBtYU+WH"
    b"pql))|yy501(m&?>~mH<{2NfkzED1_~ma0G=M)@Wfj%{e4<SM6l@PQ{A7!}{7>fR%dIk$(j7G*^UTfR<TI+eL-RC!)Ws75jKV(PTQhA;RCSH|qc="
    b"9?bNEEk#{rodc6v;5)cTgN~IWVJmy^+FVKzLIp;FUW1l(>x0iVHEI|8;&*1&C;79OXh(v`(gU?{PF;j!6^NDRke~)Pl*uxsD)jAuhXVRHX?b8s6h"
    b"&6QkSrpTx%>P&9^w7FEa2<VFzxJx2zwbdl_%s^{?@@J-M=5>#M|e<<t4&ODm#Qs44eTf4g5z=_Af6Eq+vq1BxoaNWB?yX_^cB0W)X8BV=nDCYNEb"
    b"OLU`5f4mdb)3vKu#LfOnaq=dF-0mur4XQCTyf_e(%euoABE2_R<5|++{jD;KsN0CNvtAmYTNH2eWZ#;%({SX?{I7|g)a?v120izz=O_Tv?uUkIQ&"
    b")ax%ZLvg%O6|a<0v$U~j>?Qa$@%K{yb3e`lefq~Ht0j9$GBVaO>EqlotZ=ImE2U32fLze_sYsxq|Q<Mf*xgfwldBmRYVssYVS~ia~POlQ4{>Saj4"
    b"NF)|qQXzsemo@VI_{7jsg(<)A^T6vk@7Sx*L9{GEwzCSa0_unerr0AAa|n^oKCJhHLOY!g6!+Lo-Y0X)CyI5)kAF@O&9jN-MLC0Lr{KbGSRqG~2`"
    b"<Bo#fa5Fi0p51X(3?oY%@;!Vfrv5*>8qj;zYcN5;3;tTEFx_lWhCy-HF|xs77!b*)3Tg9U12EXCmsv+(mpn<}|MGSJ#f;TY`z=_N@2voekl*2|_M"
    b"z<XsNW$x^bm&~dKm0Cu^0Kcm8Z=YYS{r<*Iz4EMT|1%Q}&+i$Dw>Ds2M0r=P`I7rORK+TqwN6Vw0nU4d-iAys>bv9aU1`gwr~#uO8ec1X>a@udqS"
    b"&te2;1<)hg1HqnzI#`BAw`>J<KT_0pGf^b|7Z%_Sa2~vN9h0l{HAw|_sX`zp|hm5mWP@>ztgj^e6;mzvFb`t6lI|pk}ZsY`1s(Voeq3(UC8wcv|+"
    b"qWV+JGi<Lvktm}lg2JPLAlu6QDhuCjqhWyF!R+xDB@RM($ZGmjZCg~MN@Jd=`*Bbx4XTI!b*ea44X`dCn(N?#M}AM*BJ{4Aw;R6_tMJYQ6<b0P-F"
    b"X)W+zqjdH42BE_X^e_CPF?ljoQMrZpJ_9*x@oG~4pFD`~8swu;3mw95?PRhNRGpqIMIik(yJEp9QxPz1aD^yFR?bLJofp`$1>wit~0Ua+sVX>)~8"
    b"BNQRxIxKsnRj097u6@E%#*m8@vX1YEKt=wZD2LD*nm9}K;gezI7M~hr^bW42v8wZ530kU+o6_AQ;p7B>r=p$p;wO5P_Q{X|oa2Mpx6q7yR;`7GY7"
    b"xG7@c?)ymYCmz>Xl$1<8KEqxfzT@5<$UfZ-|o>Vf%7ZEn5f#rc~qefe%H6Wk;-%J)$-X8r32Ux1$8p+wTr<a*T%7sDL)d$KU%u+zTk$HJcsre|w}"
    b"zx9d|662)@Vqaj^WA0E!6*jpSks+7<wH3-JF-?8#J6f#&9!>JY~?p@nTPoOn2N>Zeb;(#hWzu@4au{SL03<CJi3rJ}+JchQU`~t}nY+Iji1eMszv"
    b"%dureY!@>?=HUz%8RNyBXm`uVtgi)B_e0feZmDtB80H&_#^pqu>n(Eo(HDPcoi^8K!u-aX1>yr&eS+9D*5hh+>WD;@kq&?HGO{R2yMu{^!OU)<?R"
    b"EfUTJKa68i;%F00&|M-L!98AfXHBBaZ*10p}u!clm5k6uL%=hO3d2l4S!%R?P|To~&NPP5g5Aq-GQp!s2W>mqBvW@FA+j<6Z#o;Q5-20(?3Q!#jN"
    b";2K)T98fRWhjV*p{?UAE=Mi^U+vV!OUG}F#RL*MwU#HIIZmIx>DjcT=ThruL*nzcSmQEno_`mX&f!mk+<9NksR-byb@ZNFtTr=bN9rZgA7GmBb++"
    b"$jwss|xVEEIG>Bu4d=QNMQzPyMgemsI$)b|ODenh$ElMp!SaoXjr2M)2F7VvC}hl(fOS<(x_<zR<eGm7r-G=i0-Y4(J>2W9y*pAgGy*YFCjABZ7l"
    b"q(iXX>BfiH>p+B?BDMBkn;a=a51P^zbj`QRs4+#Qvq>s8!HD%%Oht9Pjz0KfA4xTvkgoEDEl^JC{#=+3Qm8utx<(v2zrV%yF_Kjoe0ODhIUxb>Si"
    b"h*-?Hr0^>M)hs-oG_|TFGMaF^%fwESmsaXz=0a}v7k)hBWcIy-z6peWb4Mo6qAQlt8?#-&x8c<nlxds4|K@4i#{f#FZ5+eVT%AQg+&h#dN&#q0SB"
    b"0p@kDi~7Qw{}w=}KD?<)<7zmJB+#n1G+my!@9(?RMY(mTL<4NQ4M1R@}$+zr)<RS268s%mlM)@K_;3I7(zf~}lfG20H;YM(ji1F8oznsszP<<qg;"
    b"znPOfLyQZpu9WSw`|hithHzte7LOlrq+}!WYJJ!po10zbGSFv;>{;e<C13S$eCtEOc8ShDF_K2>us)*8T!4>2Lc)r$Af84kd9N<I88x7SQ~<Hhdv"
    b"uUU&}x;87WR%GJyd*g%q}@y{U$uVNF7n$_j^LIOIY?k{``XWg~5aS%1B&dEn2Y!;QBnxmcVo0ceIV#Ou0JKwFkJdMndlzinCvx7`&L$RlQgB&u~?"
    b"*GQWb77JGZ8NEg^67HPEa@Jew<jdw`&I|JszadlAE&zrJD)vo7@uaEu(qj-vN$^%Q+(Qhr`mdSaCo!Wyo8^2eIIO}T=Q^SuY&@K?3Zb)q!JCXAiB"
    b"{na|+*3;;L@)xWH#bs-gGh2RiK+6e8Uxg#>U|;gPq#6gkbD2U?xxsJpIK1Kp-r}FAs$Ur;r2SX#gUd@4g;q@M)av1YwbK|B^8bo%37S^>;bUp$M1"
    b"=%^~Pl*LVKBiLd;c_BTLvm+WRpo8Z{aOEaRV%+T6iTnEkGoB$5S%zcmDJ9o9%AyatNRm`V>gt6RtxPIY(@7e$ixxhn@sS;kES+-qp)@1z~p2z{wg"
    b"#OV=0zAOFWDM@^OD@Rkw+XlX<te4Lpb#K_Ta9BM~L@B*41jnWaj%T^r^HcWaG<!?)hj_y1g%-8cxtUp&IwK>~Ps1E$dl+OgD3@_=?0)48x%7pN!C"
    b"Ghi4<Mj!l*?>Rulx3(67fF2Zo^G!rzh}Y<lXPqWYlGFzF19Cq+T6*soX}zF+L7NPT%<)t*f>YxrV<-HGa(v5uXIzKukm<SCRcsrgKgU+;#uYN8wt"
    b"O<DG#8u`PP?2<K0r`$Klxjcqw{d=Ko5Z)?>g<|?eIBB-E=PiXRRcB?4+>c=>IN6MwjMaZ@uB`{ZT>h>fC=c%@bbDW*)C*C=rZM^>5<_rABndV=XD"
    b"K7OPaW;dpUag6dTW89HG_1c{1ETCwwSDP@Gy`hNoXCqiPCI`IBAdm1j161!H>;-JMxA%_Y4B7(KLYp|)I4kzZ<>iVG3Ry24mwecpB`cNh4#eBx_7"
    b"M~JVeZ{ZsOgR;Hi%G>9GF>{rswMuMqYBJWu<)9531?9G^Ub&o~mqRSm0Dd`x_Sn@8kGRgsOqOOi&QQ+B@HDVe4;F@_kWlQ~7behG)&?qrIDG^B$Y"
    b"xL|d<Gr>Ai+53s)QD*@L&d9_^_^gNk5lqwJ4D&c_wR_^hwEM1R1nbD>g>EX%y(lg<w&O+*cRLTR7zZ79fD#`+P1*n#*EO8v1-uJq{KfQJPa|{)r4"
    b"zAiF__NTve}!lcdtJVX$9sPuxoCz5ugx1v@n(A!x7ef@xna3ab(BB_T>d{HEAHF6a8vpa15TiR{GI_h|X)F-io=(u(QFsBnqjP$D!OCsl3oHfx?X"
    b"@1XL#LstdZhJfxvW*^Q?1yeb0nd`n#%L|T9$ju}EzTvjv-q-IGTj)(h)r3M?bdPSEe`z_y@HWBS=5RRz5oY(xE$7Vq+A9pPmskmr6w12THEmsZK*"
    b"EPbgm4<<qC&%nWT!++SY^G%eRoT7BX!#JU*k(IV;0(;0oas_N$hNb>LDJIvvlxA;wOd~u7&y<w{JLmrxRc&Wm2U$3g{UItSzH?jyP0IdDu_>yKW5"
    b"oRZ<jZRTr>f?lVPQ`y#ZgWxxMvr($U#{#Q4mwzC)Rp6^`<k`cwH||1XdiVhO;(tq9>fg_!j1)wP}-wZaNnc|u3W*y5A%2@v;?P?{rjT}+}ZPN*3!"
    b"gh3E5a!YqSSW6qDf00gIs#N<65q*F|K+#>JFj;8xT*`TX;wZdM_nF6y#F|s+5|l{5s_C&p^!=Y&pE^`w3es%9$xgJ*D7pb`G3jFhWuWw&pmIIgOj"
    b"%J-<@lAGK4|PN;gKQepR5BuswQ8z|L%Vq3r9*_=0K+;XPF73a_U=E1O$2`(By>U*z=brDn5UgOkYcT$(vta_gI0WB3sgM+_G1g<_=TtkgC8hG7OJ"
    b"B?Td=~5$VHkkl@y&g+HsY`0VeGgxfi*8az0rN@v4DmJ^beO4Dfn3z2?|K<z+JhA+y3pIqEc<U@_U|A_8j!Lib!bpr?%ngWM8sDIF#<ux1J#&P-a@"
    b"+$!(jhal0j<>~#kmDgi8;qI9mqNnA*pO&W3+bhN#71pAN021Kl0|5+rxDvW63d1s>=#=CN#PI4yKIV`97(ZHErdFznG)!!JSCJ`CJ`7SPXrnkE;s"
    b"b7z9=dF3YIy-9=ogNzvIPrp;z%Qk3y=YQCcS)D4F0u9vN2>qXE6NRU}CgGi>6WR|R#28{QleFJD~O$Pc&FZjXl0iWpot3>0!Zej>@Cw|AiZ<2{<n"
    b"3>9TEP0WuSZn{MrN3_|~`xwk~0#u!to~Ml!qMFtjK9{rx#a`Ws#2}k%J(YlI*=m1>3Ah^liHCMyW6WC*Lqr>`wT9|Jw`WY4m}p(0bB^ZD*Q+7E6A"
    b"W@O)%u(s;M<etWT}LC+oHD%yP@TINx+S)<yqZIL<KZHrDiwnXc>!>zBax;WHhXv*ELS^r44Z4_1C7s92l{)cdR6b8o{rA)Y?Za0Kke*nN9JPqA8{"
    b"!0J%_OVL;u}y0uqfoU(F)sn8UzSQn?|B`XgDIi_v+@>n%7>*m5ku`ZHsm$F|mAMSd5@7`Dq)BT5#`Nti|^UKvB?I^bGh&ls%eYH}3vcQ&+;v8cjL"
    b"U$fqk}h-F6I%PX+Jv%F4(IwIPp*Vr5yt+xqqopi{YtlNs%EI%1cwBrh=8TIA1Zrs<&wPQ1V2Pvu$(-?#Q>B_=Yx%zH6kD;+|Kf}!6O~zb$nu9s^0"
    b"}`i|OBg2dv4eO4@Y^SWO`ogz0RO1_w#?Ivb&;yyG!8WC)&NS$nZ#*FC;2rUK)G${`=gJeRkbFZ=`KzkdLBP>xZUs)L9D;0$=5_7k)*Z3?ssURbq6"
    b"#Dol1lu!fb!~AO!iq^GxU}P<GCJE=x#mCI<P1E)08kZaBAIVe!or-L_Z{JqlTb^l?x@a|4yay{lCT)<NIT+LFrTRdqeLh!t<T(*qy?By4=-ja%*z"
    b"*^uKA8p{*Oz7V3?a48`3YM;W}1`Dtf>>70I%*wdF{;um&t)}k`8uHoFg<(oB+Dg%WipQ_@1t>>Scj%`F}VDHNSmUDyE(IES@3>GlafWnKs1-m#Ar"
    b"`17l&I5k}}_72j6dJ4T1~R6k<akozv2t1?CnqyilYDuar*m7TT_;1|Igu?4I|Zi`q-0Ih{AwKC3rVfR^Y<k3jSQydDy&Ju`Uoopp9<q*|2JAJ4(O"
    b"R)Iuj`fou-lZ|d<%K5|+rM8L2r{>p4X3qp&mwC}&3~O?X|N2GWiQs$>ttGaGhS|iq<0-sIt~8j6o|j}KRFBL5AT-tAF>MTxn^+79}{L9S-wvU1jS"
    b"Nv^xa-`0q^ju+yB^4<uCS)W1=egf3K4F>!l5ob^T**o;?{GKBW&I8SOSr!7LI%*cPaJXh{IZkuzddOVwz2%C-S-|J+I1o{vJ4qk`@#;c$F!qVPPI"
    b"J;Dv`0|ALoGiwgGA_xG~^QU;DXMf``IG$gp#x;;=@le0kJOjTKV_%nJML&Nrn)WpL2-dEPD=3Kt^8-cx=g|F~0{P37M5hv}TPCPCbFujr{Kem{f)"
    b"EM9?-*=AonYV00NDXFdtX*2iR?D0V0G^n6>ZMl#g8(jg!6p(F3b$j6>(Wrt9Kxu7Q^H63_A=HV^GvF;E=S6RFLg1Jp}*KJj3)nz`>W!dY8B8^`Q4"
    b"^naNBy#mFkf<_e7c3ohendRn<t|Ka2No2t@sxKH4$p&q@{2jF2F78JzhZ8bVA?FNj!&(Ip&`>0V+brQ16lXZDGP@9rAzX88n%Cg*PrrKU}jVoI8U"
    b"=k>1N<oGe5-Z=f<;4O=gGa{c#i)(cP7Yj*ac=MlM94V)@81JPvZ3UrygU@~eceV(cM%jm*WG4P9_X+D1~)y+suI;rR58t<D+SYih>n}*yA=$$Z<Z"
    b"V+R7Wtd%=wDoyy^O4^Me1u6Y>W6-`u3CXKFRSeBUD1+m#mBdStmff_oK67Ye4xyBpBStudk>QVfYp=ieWGReG0>Up94rn|U6IoKIvsyu(!xz76t@"
    b"*m~#2u6mAoroySmO>mSxQ2*a}3e&khQlG+x@%`=Z(aEjoyz`@-ca`1-9E6nL7u-A<fu-|t!WZ??uc^Vo8DxyV*;JoM=|6RiE%wO<i9WzqQXS1NPX"
    b"Vs)yLFsga2bE0W$T=iaTG4wec5J@hrg(wM#(1_+`(WcUNmfpechP=uw6bQ)Vbe%k|M>b{(Z~1ulG((%MW(Mnk-3B_#dO#Glw0*t(OCt$hRBn>1G7"
    b"H*OUBu3%Te9CLeh~FQLtf4FWe4wqAU*;|BTubFFF@Dh)fMXQJ0i^Y0sHM^t8NqI|QAs2~BKs!L1kZkh;$mmEd`@SzG|PSERN@JEki(eIMt(r<Q6R"
    b"Sf{pxy;%n0y^p8Dvj)W^B9icv0}hS&wB=@(DfGfvnmAj-w$DC(gy>N9uqy`#VOhJY5!k@E=Rb)5T}3S5Zp`e_$cE^u7EIaq~WL`yO$qrka0aKFk-"
    b"Dlkm-AB0(htu9Qx1NQGXiT=ruS_cQd24J(KgF|AXG-6*iZHNdmke*n-r!A*x%nWUm^Me5&rC!CeD-bO1|_K<sCYvxS_pBu}<Ueq0VX0p3dyRM4Cj"
    b"q70%hq}OEC!FL)Q;g4~nd+1U(L;3+r7-xla9E2lJ4%G(MobKY5l<2>lstQ+BdA~;0^5$q_%OEuEzCgS<q=18pdJgY39=Vu_K4S%S5(^Fu>_6v|ga"
    b"2Shw*Kv6)yqdFk?GLw(+H@^E*X_ezBCEx2$9(%=K)j4LRWfL_YoHox_iUf8p~OG37DvKor6#e{6G}DW_g+=p#~?c<xf1!A+&hY+{Ga_&_d_6`|o-"
    b"9zQ@GNjTZX?Ne&8>vExZr!N2MdZgFR=TIn{j*HH0?w@8$>F@;^mIdV(WYTleiq6eK*U5bYvDz9w%Sd?t%fEUSMv?{74<*0N;#E>PchQ3Isq5rMv2"
    b"5_fATLo()X|>pmoHCyupMrsIihcW&-l{dx7RS?;350#~>aw*4miZ*(z>T#(g8~Z<cZa&4pYk=|YxPoe%044j1n$)MC?&#$z^NHyYN3e*BT5BgEz}"
    b"{lu{-g)-7EGh%wfPU5B*|JvbbnQD?9Kev)EwTi&))(ZK5mdt{7=dr$!h?{5v_8I(sHEX=7u)`l7N=b6Ag%Ah%JNU{0v@4S7@B&xhQMa7IafWGruR"
    b"bLeszu=8;y#S78}IdGu?pT!h(HxZb3n%rMgDO}=A2sUo{d{s^HFR0n6(?B`Q+;VfIW{o+LxD9ak+NgwBSNaKU`%SHnHQ@pV{`Kf6*O6Il47I2p7|"
    b"Q@OaBw|Zj4#h5b0=~sTy4k|m`YK}LP%q>QNV_5rM!W)kn++t^fCukM$uH}@NHI)a?2RF2KoAFF30)+DeQNPh`Sx53c=fcv0rkpaK~ptZzo1ZoCVP"
    b"hPdCJ}11Y@K+~GgmTncTy-nJ$uy(su2tEK>4MuCR9<aF-fw_&dHrG!U#svJh3>M(qa<^Wx`olpI3XQ&uZkBScV-nhCn0i|PqSKW>#kHV@#mvo$`U"
    b"BR#4h__I&tJfJ^3yXH7m67khbxcNbM8$Oht%s%P#{?*9{$9PWuRq$4EKelvbfkjWs?@|vUMc&)Tod=VnU_3wDY&Q9*i_8P$l5IXJT7l-eAbEoI&z"
    b"nt=nZf27!3+}Z>B-yACHGRCB{!9?n_gl^R1njRHx`L39Nq5(<5INdwHhXiT{bT51y$Kbvy_6%W&=3kxq_XHyewM1DnWN{(ao-b;-oYT-Ojn1v1;o"
    b"$h3~OQvky_={|qwc<Qd%$rqZUl-D+UNMVEP{shzHa4T{Zg)v_yT`yb;xHma~4`8$P8GN?0Er0I^y}O*-2?sNgx(5HJ$r_qAsKflOs5R9+XCkNKTl"
    b"~`UV!s!l!Eq5tav~OqL;D!8bNeyACi|;%U;62oLO%-MNEKqLxOz9S-Xm}nFrYt2h@b)`_ndFgiN_PQI-n>=fft>yAGBwx<rXAw+$+0+84wz}aMmg"
    b"zaNQi>Qz^W+>j!4LV=13t()d#5ivoQx)nuPH=i&a?!_regLs@3)!Dz3QEqNI-<IZ_s<F$JfGkA2Tyk+iYOEJK%t+3iLmM%)xx!EN{)YASVZ{8Q#x"
    b"~sefx$+Bq|0LwAd0^R<u$SpHo7|Ca?N=N<Yl40mA~Oy~#HdHgE-&e%jRp@uEeJWp?zBR1vn|MLx?Xaks*z#JLO=cK9zYq}x&{dnj8zOZTz11U(}="
    b")R15boxbLF}(>Gs98_~E1ym=(k`AkCQj&0=ZRfoxiM!u0#PG3-fkl)qs!?MU2zwXM8w%!`F3{F~Ilyxwi4Ig;1dhgE3S(uZQKAOmLX)kY_$V1@Qa"
    b"6n}evlQ)d_FCS9sVe4_T9iuWX3;YjMLoqUZyp+S&tziepx9vG-oTo;Bg<xbqUT4hU+1g7iMv{Ye+c8+}_~2&VbJhGY#rfO`BXD-03};=HL!qZIk4"
    b";X=8oK-I^?gr`Tgl!YE6VIkxV@A^-w6$#oT>uy=E@@Jt6O4{b9{@N5Tmr?1^cNCKPU<)=z&QWbO?jqO?k!Cep+<1U5J{9*{BU;^-fueTv6cP`|CK"
    b"FOe6N*-}4}szSDt#bd4>o7OBmN&Up=iSQycPDVBpbc5^a6ro22Tc&z2k-#X@{R8u8VVm+Glw-yyD`nN`g?6iN~dSpabR0wITr1m`c(f<Sie(p3u@"
    b"S$K4)X){8P{e&Ti(zuq2&_kFUky<F1Yfn+bVZJJB*!<=x!ok(h(Y_`je&K#@NBC$0Cm-&kF<;#w4R@jav<z+(14lf*7I=LsN19uEiea=Y4Kh&Qf&"
    b"Eew1c<NpFAz2+FWl!AaZfrrpMwu&E7u3(zn^@%&;`ZaEAK-!S{c-HkSCf1}aZBe4cIR{@n%Zi~>8dVqd&%+@lCVq>5`ydd8gA{hTJiFTM~W8I6^%"
    b"YID5jUjnHg5l82^pXId`V!lol80DT<HRDLVi=ex{T6bZblpUw}EBn!Ah0GoZ7S8x;W?AyfHXf54P9kb`4Y@_=x@i9dsIK8dc?vG~YMkgwTvGqNqh"
    b"{5Mu=-=rBrKh*%y&o^NFj}fFq(^A6o}xTmaivE(mC}(w)f1vTRzb~L%g%89Dn)D0@<*6v^1?1UpTW*WQq1(QbFLR25YllUkSx*i0V&>){ASXp~6x"
    b"r)vHa+(?$Ec+sqr@YP8zGUjFdab0+RabG_ai2A^x%MeC>842qwV;Xi*<D@W=xUtJ%3T{KnVA;YZ_f+0-*U3*_SMG+%^SHJ~qDCOo2SaOKJOn4Cmq"
    b"2b38PP-v1wsmdo1O!O!G5I9=`i`}bGfgSq?fv$B_yGqDciH&Y7b|A@aHmX!S%Y`po6FHY25#nFkXEyFQTTvM5_bV3p?7a&S9(&u_Z;E^@3ho|<7u"
    b"6-BUP)kDDL{=?<~!R<@N4?5Pxwj=&fcL%!=|0Wk+P>wgVKI(IIEv!^?JC7Y5Z^HhM}`)e@7u(=)>G7NY=DCPZDNA1#>UQ^Oi!PYuvxO6Y2d;b5!@"
    b"ZN+JY-9?wj3PF7YOEhJWZnE?m)gy^4BvgnHnF6oV1K#ZT-A0D@RRTrAxb=CZqG|(hJ=+ny3p=3p#PC(weveQIJQwoeBs#=JRH~AyeWy3UmCK{cwV"
    b"Tf+0YZu#Qg3%cA<IVy#|Kp3&iEVZO`F*+@Xd7a!aChGYj*EJ8!&??QPU}HOC5aj@z{(cXHl1e(Y9L~&VZIW!H)0g)JWp0Rfp-^jww=ha~^U>*^+A"
    b"T_t$SGRyFT(^dc+|CrZ)*7;`intR`gnD<F-rikw$It)P{7Caj|G5`L{fY8SG4_3jrpGwZb1#M@sd$k<*+I|E5c=mT`pt7&PJx+{X=&|RYZ!|q7LF"
    b";lJ2T^?2}Gkm>iQ$RFI|Ad9FpMf4cQ|N;prBKkG8OJ@9qi=|P+Zapr*Ed`g01y1N5*y4$?qjR_s{+$WY+F1JYFg^6Z8f1NQSf>&iVRxzn4Wxb90u"
    b"NdR6ICam_P1+zU@H!F^<~vfe280YN?>PE!!gh()Z-5)K=AKtruIn+z#JI_S3uq|J?z#QMRRTEo<n324*dW-lv}d5HO*ia@?^}A{;UUJhh%p)qX%w"
    b"+raHO(cb7aDl%Z8Ku(CET<mvHH!Ax7VkR5RI9hJ#(ce0|1n1@2IRL~eVOL-6pS%Yuka1Unh}_1is$GCA2ATLMn8EsMlGkz@(i6zrM4Nq2DIX&Wpy"
    b"M*#)cLC-Rbl(zhvP!<oqR8&U+&wlv^n?2I(@?{g;>bS4Qw3HE)LLJEglh8We|n*^6Q_2AX<AdM(IfXGfg~EoPNs=32vtsk6i{U?Crb$fY_gG4j{@"
    b"`XZaQ~@+FR_6)>Hf8-OF#HY71R>|<t1AG&4@!bsfR0wJ^EEGIYSd_Ojj2wTWeDC?vnj2Jd;fUvY#o(a}j@g;G7dZ>2&#53-6ah;;ya@G}YeFk=%$"
    b"4QC<-<CR}X0D~jCQ~5tX<PqgR`I}aFIV?=6-WflFr*zKLM06|7fi{opq+N~CMOR(U)7w8-q4be&-)wffD7N-_KiVE6W3o-JeuyHLHciVfxJyRSG!"
    b"g!H-*@vZ;g?J*#OmkCRSge@*z)u&FQY<4oq;ro%8!qCUv*~glmbvGg*;!ILd*E5&iBvl@u+nr+dw31y;nsfWq{~cFu;)3(om@ZGeyErbm17K>QFJ"
    b")ah{&0KT|)Zj-T%w@{UayqJx?2Ypm*?do*lhnciNyTKm6N(W{M6tQxDkz(kXcs{l+G(nvSB&6akNz!<2=XW0rk;_xjaV$K?X4g$rKL)H)1l(M?O+"
    b"P3q_c_<}=Kn<51m#5GKpvxJc;zsiNbjyzNT8-K0_1Rg)s${&$l-Bi(!!yNLe?`*90+E+M*H5oMdPbJrBEra2_uEztACg#mDS(VFe&yP&m*|bPU{a"
    b"lfSxO9m!;9QzxxnJM5=b%_6epD=Co7O9HFSjI%3xWP%2z;z79{489zkT3r@~jMr}0#_YQO-LUej=y0>8dVqLn!#<CC7MCx9jnlV!nIyX-?gkA(B0"
    b"0C=MlLe`l3F5EO<BG}~Rm;xq(%%XQa763}zm=j?0kz3y##&Jn#n85>95s;Hv1(<gL@EI1b4qw~DZPQxjS#xIzUBUhE+`Ro(LBaW$nb+chHTOJ*0f"
    b"9{h!_`kaR4%A2hgO4li#20x7*U<gpq36V+N4J(WA+*`Dt<~5`wh%A_Yg(dBix=!RyQy)oLqOJ>qf}7sW@)Mbbv6_P}*5)f}7ZK4)JezpELKN}x3T"
    b"nOS+-xW3I{pJBpAU~?)3Ua8K$WDK!A86`9`tRp-*k%}U0&7`L+Wg19uy6_lH^+q)GNVOjgxVsYZ$SiS+1jLnhv%zk`+>wS?aLHpBTk4z*+)4%E9r"
    b"BjwYDV6joOe9=@lJ%8H?PF_z^u%O3r%Uhtkf_jzL6pe$Eopi#f|K96o`(T1;fZ>dwcoSStiUT)y3**I7O6cVGsZuSlRMUGpP8z@ROcS4BMS={9p%"
    b"Q5a6GE2>nr!OYZ=f&su^y00I_bx?Vq~Z5$!4&L{AL?ueURFDaj+w+)M)boCY8mKB#p|6##rpuc@Mz7m#GTeqqlT<67H4c(tBu5Iwf-YKI1UlW>jl"
    b"P=v8@KnuRV6kjJP!`+;g*e3J&_PQpHbaT`@n{*V__#R;uxLT(FPOL2d}QUz5{Hr0ZWW0P@t4N+0jVJx1C!6y1(9AgZwT5V%sIm5mye1Ib4#X4I67"
    b"j&<4G@iXdl$noEN-~WP%aQG)U^kE0kZDlE4vYL%%Og?9dUvZr$vM*iz=4SR;F<UZ9yUa2jzS09Fgvpj^`NT6q_|-Z1t-GnV--Wo5QH+rejR=VC70"
    b"qkTZg^W=O_y8r|WXT$R!v`w|w2`U;0u1Zo#s$bK7%~XBdcqoByLcJe1FnE{QFM`F_r~y}?Tk^se?r7bdOgOOOrh<h!wyh`E;6!mmQu_WCkXc$Bn#"
    b"Y{fNsxbu4O{e%IgNorCP#9`O}#s?=gE7Kb*>!<rPTM9(q0^3X)vEi7ViaA4@-><vZMckZ#kG{xCu+SJ-5)mP*($~vDv%vC|uu+C1fLJ<PfNrBtwU"
    b"(^}*?jq8-5neRl<0d`x`TLqx{4j)e+<VHFco(*ueZt0}JZ3=m?6D7ndTvO>fSZ6TBGh>f9Mp|Ti&5rMTtn3`KQovdF}kH{>-5o%z9m*+2J_gnC#T"
    b"gcD;+(ot3cj01RJ*w%3w7D>1-j~|Z%aH*u+Ts!wI24Fk=TDQn^oY(TGI$izP+t%pt?M!^CP6WXqP_ee%&rpoRs_*lR{T6^I}=YLtXD~+sX~5>-v7"
    b"!IHh_U+Z5?^F@DyuSPQxZU2>#4r8+^EZjj1?u29A?~ceo!dI6NSKVY#rAb0SImJSSPB&@wss=@;?1ho+*Z%HUKyZ3Q{u6%&ubr05h*#LwPc9g${K"
    b"bx-<+@JT<uRGHfiTqK0NMn7b!Fn5ea6AhpDf%_21Nrwbgx@6lp27ZT);c6{H!$Po3EspkJOC)6Mw$zZ@J_Ap@7DbfWQ*u{=*w&LqMne^4;*3??Lh"
    b"5YFKKgprOIxr|Won(pj8C%NvpV0!NzsC{9SkNM;KxCWAjIzGBd*EPfk=7-NfzHJ-)l}}bmew+zXjtMqUz{8j$z6hpTb(p^NSJYKGZX<Q0dLu>MM<"
    b"j30ZZiK34VCD?xAH*R>)K@TxQD@);^K?a|(X&ZaoRdUp7Ixodufp7HfDLsEKUTL~!zc+@Jp7TXoJ&b@S)E@iJI@n#!JXDyUp5_p0frHJ#$P8Sl5L"
    b"%_Y#5#P;BJIIu>0X4tDyIp>-5FSYwp>pBYks)h@oMw6-%c;!k{>HCSM3Cp2@2O=I%)e8}Ma%4Ez=!d#6PGWulAKR#<w<G`aY$E0S!%rThCj)<Fi^"
    b"B4Qz*c=EL==FShMx$a^9ow&)JLeTiT(HK{MUW><w(RzF*iSh-u(C+>kB`5+I$0*eq$xB~_>#FC`^t8I1lsRQ`B@)v;r|GY_1}*aG7t@8Zc_JNakS"
    b"z(iJrhB-rC5jhwBPfXp&w@aay$y>o1Jp5@R>_+`}8<>`*h2QL0c#>v?Qk~>*xcp?;gTX&T<HIgGs?m}JIh=9UiUBGl0&l_vHU=vu{jUF=j=WIiqO"
    b"h+&nvFKg?D#qB2`)QIz|TO=1f*RJxioHnq?0kiqdSUT5WG7MyeO&?`QnrU*QltU8JTx7^O;ArUEinu>YoK_d{|k#o-Z_cv2kH$N2Vd?U3P=12~e9"
    b"mb(UE!UCIN1x&IMWh48Lo<n$W`LUz0I3mglXA|I1%9{5mQwIO4T%-B_dJ*f_`NF|obqKS&8Vt<y4hP{2MDG0j{=n+vzOYPrW3ur4ujB3w<)^YYji"
    b"4yvIR==QqE)lyKe~d8<wv+ngUXVk*eX!+~7t(yrxPt79f+ywcm7c2~XZ8tjO&9^aB@o3kkyBX`qF1}&X_*JGV04}PcUt}p;QJ6WU<e0dw^^gMbr("
    b"wNaR=8MT)iX8)Q*-cz-5{sR+Q1cGXUI}${a$0hnONkR*VwtjZsw9Wv+Dx#U>C1+Tb;x!N$NWxS=PX6!lI+E|~r)k3Y-gS4Q~EKw_jq=>x?3V~v`-"
    b"rY<YI#rd|qG7X!1Lbtmus)O)mZle_AfcST5`|}lIaN`@ktVvVDBqxCn^2N&u18rRMW<9X@cnut!UUYn?oC1#qd>rc<ao#Q8TMCeqdqo^ZPRLY;iy"
    b"RCqO1(bB@$Ldu1S-#pWLB68A=sn{m<8GRjQsgd41WV4h~~Co^PmZ}OtGZozQZ9(Ui@V@15WtN#6@CLY5{+@a60kjIWcK%YgjV{zB0H7j&wbg15sc"
    b"S{Dmqs5TG5>21y6s>f%j0OCb#~GQ<(LhCJ1@5z2W|ikXLjZaWz-5IR{MOZRUXE{0Hu)1pUR@5no$d8Z#oT1u#QnkfN=f@p4Z{!f;(@B6d5PTl_vr"
    b"ad~+y>Q7a@L^*#vR?z>C7*%l8%yftlq_S>O)U`hR_Vd8_yrO$<si?54QXtTh?PbO`uE=L=9`dxK)<$v{?^csiD9bMpeEj=Q5gI|eNKbWt?P#8bK>"
    b"Ox#h#`LGJ`y@5*m-C6=BdCg)Gd~VM3?R{NX@Yu{6$N=E0=K9^9|LdJr+f+!r3)b?N-MPyVABs>kG;VB)gzbH5hHS0Piy^hE9|Q50HzB$duY3C|Q?"
    b"A8_e-@C2lUGptDm&o#N~Fe1SjNNGDBu})I5i;hmbQsYN7#X5MQhdQzYy_8p}p1)o>Y1*BVw%yWVWH#$vI9q#@#JJW7AZbi^;Ei#%iQ>TTbM3DP-g"
    b"a;TsXh)d06GBX0z_H1`bS&2Jvy2II26jce-<Ct&Z&n4n;9b=Xc><%<(IGG>lwv#-7}Tn$~m60Z;FKS@|ad>hONllI$o_{q^(Zi;+(zcg2FfeKZ?f"
    b"digp2a-UZrh{eTuk%rW$xUnn>_)=;uWvS=<~&-Qrq1sPR^vukr7-2H!AAi|qj^2gWY`drP91myt-_7jQ5)G%xXtQW9Vu-sd+l!+#Pk)SBK%iXs<8"
    b"kYhg3Uuj?m&HgUY1dlFfS2h_^M`)y*lqg{K_0i&kfe=bBuE_xBJy%|Ww6F_nPzWe-m*}$n2exW<G#dJ;=VkTAj!1&cwGZ28<F%G;YIDvpnsDY+v&"
    b"9-uVC4HsF<OoES)bCVfZ}0qngj%vvwO>rLEJGeYdu6Rp+0P0A;8sTXyoX%l-6a+8hW<(U~IV?maeecmJ^xF~&EE?>3x4WC4A5o4hzT%z<V<_<e3x"
    b"M5L?C{O9;{vtMEYTM1G|r?^+!(I*Mt4#p=kF&~?z$a^JN<}NguK|gTABWS)RkE;Ct!LXmVYTRJHa)S`)V6Eeww+0S!hvd+pGj^^owH)vMmxhKF8`"
    b"n%=g1!$9Z+0AI4sv}v_82IZ$zr*W?%b|P>Jstdsa0iQ9CJQ?>bO{3b#E`-PIpxd{2x$;$;K62vqg4PLKgYR-KrfM>z!p2+rrp-SEwbe)q$Q9=^cV"
    b"yH9HsXlc|>KEYmp~j?Bj|OFsXJ^wc%mq-?u9baIs*KN}$w=(uvXsI6vyBG~3?!BV+bqjr4lw^MmUz#be`XXHiuVao&A8?HWnd3V0~e)z#*#c*Yaa"
    b"`u=!6!h|55@;KqD?gv|+!IS$ip|tN>k#Q8JrBV@7j7Yx1n=D}&~Vtz53?sFbL?&e`CaB*a3Jf|VI4?eb3IJebTdLnc~P<QIh*GuQr2TdSyzm6X}W"
    b"K>chxL9%X7xGgm|pJ=?4rpWSqrKH?nG_=)dO4q>8a$kcb!{;SxifA(arN<9~N~W$Juy(co#?aZdGY*i^=lZoJhGeUO*7-`N4DOXZtMWr`c#B<<66"
    b"vu-g?*#B1Ky*#(f<Celv!N{s$MfBbMOB{36Y8m|)F8dz+cWS$A&^XFoxB)djN*H4?d?PI!BHVmwOJ`D%`5Ud!cOp%1O1)d-cbfOA4SDcvq~Efh!I"
    b"XeuQ2sAfZrtxF<_pV=ZEP$g<%L|*B_{%W02l7SC1rW}EH^d;&qQ6~4oP}d-|A(rDT)8j=1{O@Vn5|IM4S_6Xs4_OCfs!WLwN~b8{7vkzSN}=+5*U"
    b"6OLfr}2`;I*RjYe=NT}+uDyDlsW#}CuZTYO9&&2HxOGnkoHwqhgq}!V`TAcSD%6=H_VdR;q;i*sb7ThF51VCq^TA?H0CR_rt4;r056-H%c3D7_%)"
    b"`l~;7Y$k&_Bb_0WWk+8LH{LaTa2JVa?SA#IA!1{I!3XAVN(w8+mvbx>J0=9_@u)_0DeEiQQ|A@Q>0q19ol_9JS1LVf+L^#sjL&ZJyc-|1SeRve5b"
    b"#8!W6EdDp;6@?S)nl1NTN%?HD9Ek}4{%@BW)$KSr-sjWgF?!*rM02d^ZDQN*27M$d<D8X#R`!<PVI{*MIBEtd->?Q0Fj^?R||lLf46ct_c6tNs{!"
    b"5rA;1QKgsgHiL$Y{8c`CU_~gB`Ng_!p~zZT5vNY!S&f3=++Nu!1JgB0E1>epl1ch(#pQW1VUp|=qy~hz%nvWEtz+P7_+<%{HAz*ylhC!%AkPYUN;"
    b"B10CBJtgaU*tM9v!XG5M(f9fu~3^mDmIrC3L7`Kk5@dJtycKv>v(FS{&w)|BsP+rN#=l96sgn5$64nWk6$IrHDzqY8_j_rgcb_irZZRb}CXezNhM"
    b"h0CB0VeDy_r0A1=3+`Qaiuz2Q&M1B;_L_>abCsTA{(=9(Tsyj(($YehS$99Q%7@FmiS>A}t^GJpFi(p6_tXgmp*?g2UurUjS(Z_8Znm!?H=Mae0|"
    b"BlR99bn;;W~auEvn42Rc^#f!d>upotETNiX?D?YnYZ#AJsrUiMb+#pd{xBw`$aFrWzX4Rwn^Hy<*NotJ<s}<UDg(bMtWO=b4ho_<YYeAM-hrV_$Q"
    b"eV`hv8_ntxe~t!0W2qVGSEE49u=Jf2S=cH77F^;ocGF=-$=csfQ1`f|V<-pTVQK7kxwTNjt&hMoyi-6jhJhs_f+>bmTw?PY`Kek9bcS}pf1{2ad}"
    b"F|j3xwKr-9i8>XbBLZOjJ`9IS-&Ai<P~ROylc-99!`8m^TuK=OH$1TNbG<3OCUln7`&}F7JolzDyLW5qX6J{^gF{SUKSfK@Yd(x>x#V6e)3Ns}qn"
    b"QZ~w*Ya37^t1(H)xf|#TdbTfw!Z*o2=H@<TDj9^+v=sL?8qQVlok1OB&jd(QprB46B&xakKY4ifRHw*-4WRbw8;JdxJyWCG)hAMW6G9C-L#YJ*!i"
    b"Ue`fsmv65s*O$qY`ZL@G@E6lx=O9F&(?Q65N8we33?!ph(6G-Kq8bNe607iFoybZAQ#JWKwP8j#1{rakcQB}`9D4-FEVkCcgf2}5<kt!7sTfdZeJ"
    b"?H8e=^iOpKeLaHBoP7y1Ry+DdRYp_kvFuLG))@4!m})}tn>nXgENQY5k{`8ACSUywmGrxb0d(osF!f4qrs}toAwx4f3Cq*pQv{YA<=OBBk$0ipUS"
    b"IkcNsS59#u{=dxbzq8#|AC!4xEuFhL(?;`DMEdR1iQ3{ox>PdXmBD32=@vz1_4A_GOeb`+FrMPu@{{`%k!(#e4QozRj9z3mK&qwq|BsYooZoL(RV"
    b"cWHpZ&EE{5iIth{Ia0Oz$B`@Iw(0oBf(r@q9o*SjOk0g+qmM$7sm&;!MNw?SwkSOEL=;MSvAs_Ag}1DGV{2Y`D>^w#7x|s6n`p)pba+t|<V!P6Ie"
    b"I*GtAc7+P;C)j$@^MhJd5dd@`mE_<Wcm!9xL6!i|7Y>W^s{KygHW1?aUQLWOaRqE*09S%A7dVMjqwWi_A7Y&uJt{1`>uAJS9BXmD@P1n#eUR^CO8"
    b")ZXEWlw!69A)~(&E0=jKk`j%?nG=m3MIdwgXFje>^Qq`^9KLC%_)KplVEq%S4R78N1`6f)7sxbiC$0uXxfjA}Kw=6}0Jy};eo<0%4;Q9S7mm;hbc"
    b"OnBcH*q<+RTr!XW%Y^WbR2P*1tvpXo8BZO<*N;nYpnf+14?;05Rb{qg8_1Mr1Ty`_40}+$^UPzwg@mK<MEpk#3v;Z(;+BALD^x+D@kd80t4w=Ih>"
    b"M6byR1m^;t5ZIC!d|XQ81EeRLq-sxqE~u4f235nhc<KvauI19>Asi!3QBR%%fcK#us(b;)XzpTl9WuaOc9yu_D!o`v$sX_Lb^|LxoY3O{U?;>o%p"
    b"xRntxp@?d;Q(Kxz;?G0A?^Fwb@hqhXbYiAuH=Nzv7#luWFDoKNG%e2aF)h1v8<QK-woVG9<5zu`B%#W;l@PCDI3c&#X1qW|^Nlw_1?fYgdkv(VGs"
    b"Z$_Z-*iVetXEgsyoJJzL0MDuaWPm0*cbsjo+x)bPH%?*bN!A4TqJcu@hbjS(v!cL0)@CkKwO>HHL{@_C~B(=+9Ap)LpSwrqTM^u|P86s9+otNl6W"
    b"&+h1iLMSbT9Zgmw=c|T?73MAy4kD8&`3B=`y5Qd=ORP-#`Bfo5u@i!22i&IgfhP^-05P%UAF)uf4WKkRGY4f|X%e#6xPQb?$;>;KP*X7$UX-JYB*"
    b"zz{uzURSq)d@8W)QRFy<`-q(Urx9T$%$S;oe;edbF^TUJkF7mA9@AoGhFob5P?)9<G%|BlDEm!8&I<TX`n^$u;96Flknz$J>*2Ar_qB(B}!{En_x"
    b"o?+higcEmQxA$q8>VwmQab8hL@!-R?wD>D+o<hP~Ec7bx2L0ywmrnL((2?TJo=9-?SsQ9xF{5tD|v$~Vbj-k8-XGUOowrj}SFqs$Jx+e_CTno4MG"
    b"bBk+=UC7K^v8K)=T|u1BB@D+crxRI{^~xF}^7(p50TD2`ix_a@yj5?_OdUU{S$-y7&66)Qq4XcJ-4qP8Lh!Pz94yI(Y-$E8;<*_hn!1qDd!~zM+Y"
    b"HfCn}RGaV7!6*A`I%10Btg+Psd(P=S8=7#SMxhzOEAtXNXU8>haY3f#&@=fd~BFObcoFZ5m*}Jwc_%_g=ym{t0=`tdpTj+&jR#R4TtL$Hy!@Z@LW"
    b"t=vsbAA-SMWjl9iG;JQVI4PPVluMu{DjOh&mjw%558M;E=ehlUpCW{J;02b+ZaX5&WHFi}9tp^YS|G80pph;9f$K=F}uY7jI?GMuug3g~YJjsK2e"
    b"BFL}U;B`YWD`;j(Y4@4>wrk%U<tbOSFuo-Gkv~x<Ns?(H|%mJ7sh;NN0EBANPGr`jmiDTX>P2g{P$`v07uXo5fp)Yu#t~pp$zT)x2BffkiKUX69}"
    b"oc(&>n>a|JG>a}j#XLqADblEZ!B$;@s;#J=1j(m@s>{V`qLR;$Ceq)q`?BfeXs(#hHBG5ZZ`kO>j*55`U!R5vvrolOj<#(KVdeJ&#bTu74?MWGkz"
    b"QkmI9j6x9I7fTidT#dyKetwBWaVj}1w!1EK3+k(rQ%%PKHm583<A#}VS#33N92|#CJ<vyoQsG#5Ux+K~&v#EFOmMcf-76$RfV@1fPSdGugyRU)&u"
    b"<hxdE@zY2P)ukpy&=fZ*Rg~@@zBa561}nhAl4~QZ|{`>z#HlRWXkam)jo46-%d=GvpNZnai+kX`b6YP0Fq+1gPVv`VhJ(>BUkkTbSVV#>b;IVSzW"
    b"eFOp&s3Y8Q)0b5E2rr^6wlZJ*_4FYF2%G@40GDag2j1;=uj$89>f7kz@7+)hC;e-AY-xsIPG3OzCRu{o0y1zV&7;=P;d+0il=(HA(ber)aE6#0Lb"
    b"%a%ui~OsZls0DRRXY!8SCU75OowaNs+4%@s>6k}AZHlitcElgCVrjAvLEti9`iHR!9VCT3u~$uBCti8JL<vD`+!U4PzW77vBJBWxkakWu{=f@oB&"
    b"(tCi<Atp}8LQY4i$iNbiDZ+)Vp?9`!G)A6R?kiOOq)J;<1z68bxF&9P|>4a3k{KKOKwI><G?@+wIxR;4xmW&x-})ts$anaJ10tp!v0_F`P+CEV`Y"
    b"0Yz>V?8_f1@boybz(U22eOek(wLrGK$+-)_47HTUnArZtsF#Z#F@}mOE18(|ZgdNvRWq&yi2glhjbQ-&y#!qJh`aYmKW#h8b25q`k=@z1Pj7Zm7`"
    b"tAZ>7EQ<l-}q2;pH|yT*?6$Igt=2_jF2nJc0nOR!p`jpGbdp@1OfW9%K!r%cIh;yXrOUN|U4-T(_HHIcQ&TUbQ0Y{QgI*C5fQOuO#BfMdAmhg6?7"
    b"WH%^1xdOXYjHmj^-eDvf`kEMatB*|Ya=HsRgmS*^NHZ-M7`R{%9l+FU)v77u^IE!?&c)4IV#0P%2&fgE#5p+DB;=m&*U}p->s;;K!5MwVvt6l(YP"
    b"39=ez6ucILTr~yh_^b%ie0Ac+#bBh$C%A2e-;*EeVJe1P0UE=@R^EyC8txkixRg`?ezA?PI$r>zS3sR!aIsR75$Eb17Pr28d;Jlq{a2*&&CNyP-X"
    b"^@c699VM6WkmxT>mWv{O~Q?6b<y|9iuIZC8sNu&(as`+|xRWUAr%gQuh==C1%4t`D53P6{O=FNLR6lkFR#^VRt=%<6l3#)h{X9*w9yUKq{vz(caI"
    b"#Zd*6(~##I)lIPe)%DmQ%cZa0(UgaG$uu(A*k7HaK+O(APD=?cPP`w4x7Jmcoaga1F|PxJkk2KiqBX9{I1X@^U8ci<!iqWZ6eB8}1(Q-KYDkzGP^"
    b"iMyy@Jho*(c;a#AM_IZ2hW5Ne#5cT<$Tzzy{`nm(qxJ##GOMvroT@UN_nDuGzAfiEMAJ!0qO{+kg*w5M(Eu39@JD41tK@Nayg|4m0aL#G266lmp0"
    b"f2}tki&{wcDEC!uIAYiJ>`Ja&6Q<uK4#6wYhrLwwoX3hb)|CQ%0JP!b}<=+NO1cCgY-$yj^I=_<WqHOI4rMW2NfN^Z(&_M&5vc3VB9B?PHry5iMr"
    b"<Vy~p7*p=wDEk8K!oH8TusxFVbxSz@X$?{s}#XY6BWUL2$AaB->5Dx+2Bq-24yG>vnRtDlnL-Wk!ySmV<99TFAs0XhluBhLA;G7Z`23=ywEUl0hf"
    b"90L^ze|!3kgs=TYRY9%AursbVfqwNGYr-<)^+d*o^0nY3doKIObXM!>MyJ&Y-iu6s<O^=Ke6sZXbqoC(cQ)1dXl-SPNe&glA_jAX{L;24$JqRA1<"
    b"b-`>+4G9hNvyQT@9c`5y(TnupxqpDQ^@$P*o1q3JoaG;NfpSoYRz(yeidNh4w`i!A@O;K?|KO`*R{OqyOT;8Xe_CP%`YrjyUCsnC;pBa^o6;&PVR"
    b"iL*fN9iDxac3hPJ>yG6`&<Xk%Dr&q%f#P3%V4-ZPzFF*BAQb<~sr6FL46N2L<jwc-cPpKs!;O#WJ}+rIqQ-*rm_qH~W@RcolfuQH{a+B-$IkN9s|"
    b"3UE|ue6Y|pPKqh#z@5H)>%uQhSSu~m3IN6GS=V!v9%F?AT?){}vl-*9j9@rXw90Oc7NPVOzj9Tcq?4-X<>hMxUNolV$$2Gpwlh`MM^=Fn>(#88&1"
    b"fq3IV`T0e1~5Tjx!jq~g&khCf4uob!wzNc5b9ISElwV89AYk#B%YJVZ^n>|9laEa6~x(}V=c1(_uj_(Ri)}nd;*J;c5oy{(yuWdSJK{OTec4t1R5"
    b"YFU(`y_cp$}nnIK;^{_CC@5>wRAREQ`g0#V4kFZ5oweXFgH2dF+?Xi_vWL05?(k(nY?N%QLmj^4k5$UGBaBcqdcV4d{W;y)A$wy^t{Ang|epxY=w"
    b"cy!qGenW$pC%nTwgK6h_M5RSLOV=GRTEd{L?4?nKgO=ZmEaLX>r_>{HXGPJ$sETHj#vzrud+CTcoxi!<0NfT`mcuO{3+?+m45$>n4xeqXQ#zgt_I"
    b"ctC#z$7Eo++7qqHt7+SXpkq+JbEpAll<g8}MR?srMZ$|18PszlS4-=zQLc2WrBLi^oxBeJ}hL&a$OasyguC;#cZv?ABUS^sE4p$La3Vfz3v&xVjq"
    b"#?0-tGVYV!OmcD6me*GoAz(aEE%(D`U`gxi?3W4LwKL0)O1p1E`m24-wfBJCFRQAY>A~0&$>iaQ-zYx#dB<mQ#wPH&FXC3pXuLM!1(WS6gm;_c%!"
    b"M4^yK^I2;M~m8V?>L9M<~@|B*&8~GBs6!trWo-BLPq^Fde{Zbl2jB+>$N!vFd{`vewJwYDhVQ6-mxa>w>MnN3A4bAUHP|R3P94hs+dZr1brJravY"
    b")^_$6P11bM*CQB<KWP_fvetW(OGYUrp(21yxJYm{uk+=pmuxhf3QbKwqGbM!cfFKMz%ICVKU8KoeOWX}ket#EO7;7w7&v_Mnvm&HUUl`!)!l+NQf"
    b"0EEADd|lz-jbuOJig3b3e<v+*@dkaH7mr}H>=0D}V0CkV&1JAJiaCBVDwhv|a{G5Bt1B`&V>E_<cEJ#<aqVZ99?^^Zd+Vj?J377GHE8|N$GjI#y+"
    b"`(F(VX>G)X?0Sj<Au^GC?&vjESAO^Xc*;@?4|NN<RhwM-eJX6{K6LZ0u(nv?q$wz$Ib+0W%Sfx!{;h^xzv?cHMoXEwGlfPLWJ@Qf`9bxTdcZGABz"
    b"D=$v)zS-%597s4}{zW&d+>=7*D!KK=>aiA!Zc?St;dsSuLSc-XR`h`lD<dnCZ4gQW@Jpt-%6L!C`ERO!s$a-5BABi4>s3q2Bzg2`nv$P#-V?)Xtz"
    b"0@MKc~(A;zScm#dn-l96CHsyG_vU-UOp^ysBM+`Ez%wew@dR1qr17w!;e@(ci`~5>;BOpfbizw*#)_Mh#W=b5n0Zdf4-<So;eDgY4bk4yX->8K;c"
    b">36pS8oyCn1vp5gcMe@5~~KjDi-V;*`SOy=QxYsZadK_g%HHLp_cxQZR7oJY%re^kToJetaPo=`XeWGq*ixNhOq%6u{&_Y_+m*FDyqowvgRcoP7>"
    b"Wz-^xe!*YV!+M<y%Xk9P9LyiFO*&@Ls$5TaNz$j-oD3#Z^LrO8w7xtih5CCb{2lo<2D7=XS3%|7?$)sK-Qgr(1I**4$$SzfiyxDURh9e>)6Z+RNu"
    b"y}mJwQbj+L}5`B*(nd_5~KGEaC&0?v3+=Gb}C5`%>S&Lz?`AkhF~^1>>}?xq}P>W4GYz&-ZqwzMT++dS-Ym7=y8|JAX`jI7yq+T1iIr^EfT{_$p<"
    b"4rZ;wmzF|Xy7cnQwKx-w7`&y-y2aiEl@NFO%anbf+5XQ5CX_{IZ>ty%K-r=iOZN4)_h4MtQ`5*Dfh`QsRLA4zCP(W9U7V142TTGt`Jnhn+a&$)YB"
    b"Cl$lQc%nqml4IO=HZwv?L>Qy6(O0xK3zGZXzU;gc_JI6(9RiDjRGNMI$pn%_?)A_q9BU1#`Ll$qf0mc+_@(9I_{B7fv$i2gC=Pu6Fd2m3x&6@p|D"
    b"b*Pc3(Yz9C7qw?)`Kj9zyP-fntcIb39$A%R!j?3piFEk>&PyAdfFn_Tf;F{>`23La#0Cw>lqWDsY_m<cqXb?21%*2WhKb(L0AG&lS)4$PK!>S_1U"
    b"L(_9h-{G=ioa_eQeQ7161X9`)|8Mm3JxxVpl=5_Bd+3X;V!GEnya0cV4;1{F*gURX`4t7j_CAUXUOBMTv3#bln(pRs3OvWo6Els0QK45Q{YuHwj>"
    b"aYxlIIg(=)#SFy7>uka6%StV{n>eZRE6<AV<V{`MDqy@4iFQv#oLahn51(;?OE89*#g)^0I{M6qG_+_ncdE4yqmEm(agLD4o>F{>MlKuMv4ES4(#"
    b"#fihxhio*z{<V(Elfv?AB&azOR{dExV2)dC8Cv6ptWA30V+-1hD99Zs!#D;SoI7U3cO#hP9$me%o4ROS9(T&=LV%aPg`53z<jzv=1v(}iPGj;{jL"
    b"||U;l6{CftlhHEvN4+$gR+$kQz={CCFtQ8c^&QIpx&l4v0i!MJq0ZxVXWJ^n3$$$-4eH15Wo<p#1dbS*9STcB$8#SAt2t`rc*@1l3a#|ZNKtx5l1"
    b"aTx+aly1I4C;FHWH5M0EEGdy!WMYJ?I?!y_C`CIg|Dh0lY2+vAH;z8cojd<6E@!=$SUS_>;4Bj<e~-cFNdF<I`|cR=*@HagU*Xerkgsz#)+z^){}"
    b"9@wr&urOkctYO&*2Hsb?0a_lVHPT1rJnL~QFfzzo4kYhdstMr%^hE!%5_QgRem)|zle>I{hnBx0%>0VKvP!w9XxH-4#2KoV@3uSy@a|;+sz<xcvO"
    b"bwdunnwNXEx41CY1jK4`X-hQmAgF?|X&(H3yc`{8Vl#a&~Fwb-J^3a=2e0Hln}oLY{PAVA>u0*_VF-MX`EhY>_m+pQ0G2Mp-?E#MpwuQg<7!tgN5"
    b"g+aJ}B8Bn`t8!_mfu{NmFmMy2KeC+O_W*3^EOPMZeX~#AO7}oIalvu54_CKL~%gRJQ8YNVp=S&OUcONkXBhHw+0ROx4>v@_krY6&=RH6Jes%rPlU"
    b">Th|YZI1ijoRe_&puCGNGE&|QYuQ?hU~jJHZB}At2rRc)^XJ}y<j*og*HDY!(27egw@4O{0N}`xMfiDb;ACBgswAuaYn(ZX3^&<WKY3@N@jDLkej"
    b"O7Tg6ZI^1TeO;w%a7aI*l!gyCYoNQbg!U45I(_bqj_pTXQq2i%Tdl0plJtyP(?7nN~_t?(Y1I$=HP&SsdTQd_19Ik3zol$M!oHmcIi+4@vyn--XX"
    b"j}*5Z?sWe05|H&`!KD_=V+~iyC&Y1jaMtukJ;KUx_1($Mve`s`{AD)|>f5l}SP3W7PQ*y+!&n3>Xe?>NsOlP@ByU&J^A|ME(_DDL@5z~UL_(W}o~"
    b"nZK#VIC@n`XkLniTHkfx))~>*;^#liYe+i*gfJx2@X4-}^G}Yc&te?0CS~0?&-ilhkrKK`a$#!Z^aXRLm?#`b^%J`F-B8a-W7?mJeG}8kEEjtahZ"
    b"z(3w8(e_$=-9!!8iShs*A!YebL594Zt4_THzYT0H90z&TQ1_wd3@|s7OFJqlw38DMDyb83nwO~oet4g0|o3h33_uqNolR+529GPXT)^!JVhWwM1f"
    b"T;Y|5)xsh!vEYeb0WElx;50HFRH80OQ^JlYn77q(Pe#dtunsuzqq<bpHYS<5n>oP)V1A*^{ncWqB6+c28b#DaTOgzc5#1`*U4M6q--`_FT-acTtC"
    b"$?I9v=h1739jj%LrtX@4r|yK`#g?)k#ED=smf*(-gE`aEw$Ohw7>yltgpdLu`9o@NQl%+@cv;xWb$O$R*XY#pJru+(~*_6tI2Nd2XVr6_Qwpl*<R"
    b"-tbj2fYa9ya+U^tM76=Eb*#Fw9r4j)icsH`lCuJ8iA(0(6hnV2%2F_UI)tsCNy5l%`m<s=Eji+j7FKcw-22o@a1fonVikQ{tfRyN>tf<Umx!}WvB"
    b"r*xgaCp#rKH3FG%vZmKsRba%Shqjn`|@cl*kqfYT&EOpA9$O_WMZWreWX>kJb}5R6@P!Vd*Vw)6ySh*znt%rTayWvz(^P6h{EA-Z5l``$P7-{LuQ"
    b"@EMBB7Q06)98ChWg`Zjz}DX=Vz$I`Ke`~LvMpXvn@OM*r9$t}WGSjZ-)-moe3=gYQ`NR=Q=du4Mp+0ITtW@uz}6S3#g`^a3>_K};xWdo~X9|LuhZ"
    b"iB;-VaD;(-O!_J!wr#d@>oT8*#7xHtQwS0g#LXAUSSUX8Lw5J%asUq(y4@K=i+hskj_!=_p`YXmDE?CY#}8yuA&X(zKa;yPBGcjyw<zV_mph`du-"
    b"sRj03w`OE>(_`~m7=p`8G3-3)**fg|=0s?$k%T`n(gyQZqsO)H(b5W6j&tuSa1-4fL0DtAJRR%Sjoec61Lp0JvvMId#}VPnm{DHN>a6_7K#8Rhu}"
    b"e$5xVV`u_q=UX7oi!HcN8jbG-M*}@8Iq8ZHR6csWS=dr=#SC2D<T?qj#=?be)W<Mmd!X`OVF5BM7pj?U)e@|9XvB`3v$T8Ac&=jTAF|ML56dD$yi"
    b"zd2Cv$wTLW$JGQ<#tIb%O`bF$ezX=3Y&g#a%-_rQB(;m_9S%$aXfmk@;5P;|9b>=eLWwsFW({C6Pv@vK?y<6?OZ@e+5<f5G8|%U4GOx*tyB-ZTj~"
    b"QTn6M%lfjectav#vYZJV{bt$+l(i-7qg>RJXGvZ;ImYf*dgjuP01z*6xo(!l)66F9;3r4MgV*BXYn`@M08UjU{UkH3FfHw~LJ0c2T2QSsrB7}>n7"
    b"-kR834-BKX_ZbmD7Z|?396`P8JVL-=S$vk5C>1oD<QK5w1}rm9VYikku52sIDY`y&d5K4WJMU!a1I;3{fB`GK1xTb&eDG>bQi*7r6OLuQ8eYoxgm"
    b"wziVqD>OIh+|{I}3T75o9?3z+vl-(@Na19Uj0vO};8-Vek08(hd72)&mvc6ZyPk!7~EpvKncMpq6NMMDxLQ9sOkjr$__25Oh`d8+KwG<I&p%0q_p"
    b"5fN{u&#R?bX(*f4nL}zE5xG~X2nn6vy#NO3c-Vt0N6Eq|MD@|=RjX{ranxlgy+_{AVfz&_V>hr72jV6GEKO^&jvCy|aZ`y@0p(ebr%rgV(S1;p2?"
    b"nYRUJqc;yw;B3@`F|_NrUhhkd2`eh3Jc8Dp&BWnwR9P4b9{zNoWLCyJJ@o3O15wi8n8vny!1h-84CuiOSO<28arg0<9Pm*Wb0W)Oumhm$2AH6`+H"
    b"?iCJY)rs?NeLncHwG&HaP9Nxh|0|6t=T~)ySelDYLM+LD(e&skZR+V<L!Z<>=unEUCy8aA4(ERsU3!z<)<zdd?-M6U+4u`LA{K;bE%#<Z$!D!cfU"
    b"u_EL*V=!H^uB6<(nWB5x`UsA76~6mWLbfeZ0~BBXXgEin^x~5Z?u2@=o{8JqU-w|vMppsauJxQ>TrjUJ1)Y>hR(RVDhf}0mvY7o%J{XYgETc7dJU"
    b"+8Ws#aY-r((o37MqsyxAVh{9N-`{@Q^n!DT`SHDrb>t@d|7g!z32g-!^`As(d*xrAz?l5>F~n9$&jzpV)HMR{fiXDIkmGJmO0?#P+NMg1;yAE>^A"
    b"H{9DDHRGPHgA0SlIa&YoS=nE|oX~-i;)=Z!cjC|?9S@TVOUoS0AkF!wFW0FeDBPNfx~F%(ldrdky!+OlBOPEz!7H15#FuaLGu^K=NraTMf%^JwK!"
    b"Lwrg2s{i_b}$AQffg$@tlLWgJ6`uBO;=_i<HiVOxck*7)9h}eCG%w@_#)ry(<lRki+3o&sz3pL8Oi&2D-Rh1CFVxd6gg_0yJh$yoeP<qau@dBbz-"
    b"FMPXA8(v*;UlPi!m!7cwSCmSP3&!(PPoZI2>R5%!7r6;~BjfP4EF@J1m8AB+zT=#vd(z7YxM}e_<-1}O<x92WAE{!>@Yz5hw$DnwLD1RIc{|x3rJ"
    b"zU{6MesL%qA}~$-|h}bBV>Fdy00mG7}p(%GgI!!MZ1-mqmU@5LO(e1UWtkU+=2A#xVO1tR(K+r9Jvl$VQeuWX_K7Mi9%^xu0o#mTF$nPe!~E>L-L"
    b"0R0BO2Rh6u4$gp6()yqW4UO2{|)NY(qZ!_Vk{t);Tmo21WdJ#%45{YGSgE>iScncO~SF#Qtqb~u`l1(1!?<#h*JJ>D<9<(OgRhHt_0iYQZj+TGHU"
    b"iI(GLLINmNz|Kw7EGOsd=D@(;X6~X|Uf!U98EV_G<k6{j>-p8P6dV&ImutI=!&b<5oC5D>mRD*3B!Ss<t{5<z<);X2jeN}M;G4|UZd3Cib$jBbF#"
    b"ob;T<OJTgE)2)SC~2Vs^9qs*s^k>$PO?h9_(*1rW1~welc_&nDixA!b#Lb1$%s{+)~ZtI{h+pv^D8-2Q@Z3fzOZPD}9WfNoE&JV{V<gJ5j(iK)pm"
    b"*4Cd-dHcs_ieYZh?`OV#dE^&i#PL!a!?@|OAt`b{yKN4|S!<atc7zs@Dcklb9oO$D4EYt<V*i59bb-e(6SfHABG}YH~un%>QysTR$fcA-6dW^n@K"
    b"ms)zBM#rd*UBUaD;3brSobbFLW<WO;7*ko`i&SnpjQ?xmuigZH|^M*PtXi5s|L-jjxU-2e~S_W$kDz)Cw(Ps!M(qKz9xMdr3V|aXWbg0k{NIj<-L"
    b"C{Z{MnHbwnz{lz}fRw92OTf!b8?qdWKi%?{1PB|QP28M3kFJBqNfTtp8TwqB}`OaqBITC|r_jUp&3WDltoY|YWCWhb)~i2v%c_qmbU3h~4MWWxrW"
    b"rJ~Apa(tEi_s7bCf$ulI!%&5Rc=m{~d*oGvpz0S)^Qqf$UtlDa3OjW+k1{KB*=Cki^<DJ^Tb&FEE&J}b4(7Ju#OQ@)!55~u7Pcy_ohTvCy2spTEm"
    b"6XrWnz-@m>S&$<Q<JPL4qf)AP+8z4(j7_kBD-*N9nfU>Dx-*IC<FS--|B7J0^|FgqBK(X$lfaJx4!-=e;;pCsIybnJZYDEsfw9xJhmJ1F2?!HE2l"
    b"E?_<xF)tk13OVXXQR?UzQU(gj$L_vglf&w!;Mzv$59C<k}rOrBw0v5*1@Ao^U#UZMs!l<!*I~-z-qt&*dt8hqkAvBJi+&B@-K(vne_NOC}bKs{)i"
    b"e=Ki*s0bFRg#xX{BDPIc=A>3S0hJUCB5pNPW??|CtOl2Y)@m%22VFoOtYw^3<DncTl^*)77PAO$ugCuq%eW1f{#eRApY1H1YD#$2a`}F?TYAW=dt"
    b")W{%2HwY2vl9)IGOUbVGzds1ok@L*y>(|FSHc<@)XU7|r(iwUt2HyKo|g#_qo_NPpkQ`Se$xaRcWtzbuMX%;d*JH2nQT3hicRZ(=*b(o#7Rw8RB`"
    b"x~~A8+fE9xluHqME~bfwt7+c8?*BY9i*1YMmXpU$``_nk$Vt4!-sTBfIFc}W$A*1EEG!-cPkrZHb@v=%w<s#GBT7V*rk85ois}kNXm-l2Tor3Kff"
    b"{H9H4YcVbbh|(O^q-1oGmzuP9sL@(8eKWvV0;H$k4Z6`9kSj&IVIXiUn}aBsgtC6T*e*ZqXM3`|R#)iKHyz7Qqvcc2)FW#~g~a-|UDx`du8jL^VE"
    b"u3Mmk!N}qHS<uc<{NLG=sA-ScqH7QYEEr0gU0%1nb!D4>_qo*<GK*<Pgiel!6&1%;{KxG#0KLlfelro~H8||OXFTkhy7|-jw0SY$?4c$&NXqm{;W"
    b"MpNMD{)KcBY@RbLiPomehMH!g&MB`J?v#_4>8e`y}?e9F!_L)DRl%O^+kv2B$ULu06dyj*X>}94JIdk3bn-4MWos;uu@D`&=knN0MO?I?BhY<w{Z"
    b"{WSKEBpvlx{}7Oe;=y&=Hk3YZ>oRWNs6w%{*A1tCXBO|*h1NdNY(Az&d`j_P*K!EDCnXXxPB)wua4gtuHouLn<y7}2911DZh<7p4?NEC0AgB(YSj"
    b"0=^VmU&fMz-0b3Bv=QJIFc{E)QYrzl(A;2dVv`0ozrcmxJXqk4sA&phCc{)+(GcChQb0v@UryWc7;5=pwP8s=qe5*wP%x*r>Q0R1(JYQzAJH02Y{"
    b"A35*84al|HcvlaR#{zo~7fTJdp-xV4t5&V!7Uo81c|p_XptcK_fnOh0JcJx8%`w4^nuV1ua6MN{SV=KiH+YC0#EOxo(+e$>RH87hilY2;9;|wS9K"
    b"?W*3R`6?b^Bd`7S!H|o~BmZ6V1@RR@7!-^l7QEB6Oqx##0D_;?}9ijuJ2->5)F|Ggcnu4w=>*Y$GIcy*L<!e%yZ^T93bpv;c*;A2W*AMm8XU!jw5"
    b"u|vbPl4Xd8=9(E3;fTY^TEk?eZ$F;9k>vQ`X2#oXw|8kZBVbv*!+tJtE(qam%KSsod7<u+U$J1;Ltz~vRRdcZHQ%iWpvAPzv`#K&*fegcrk`AFHU"
    b"tlpx|kH2isn}5)Ai$JBbf>p0X~sr%zanjFKKGv#UY3QxYE+R^JhtBUc}$TC~%S(MS8QRr+Q!EU`EHxe<Lul+Nt6Gt>RDux=tAP^R0nVV<bCQAe6D"
    b"w32?nuRL)W%t(=>jCCqV|AG$LEc`vg076#0N)lt>UMwS*&IS~t#Y+ChWqM|hso%f(NiF&-F93Aa{(^Q8`_I!Z*}1V(k!SfMvtizsEygUoB~~vM=1"
    b"j&r<v-Hbh*CNw$3Pzvpw+=-xE$#;a)U-2v6p1=L>(((wo&_sdJ!2^V1|qdv<@}A(g^G9^P*io%z^1C*UeX#Ks+o0dQ=i6_3E=wwq25a%bO7!!js$"
    b"x{oa^?ws=oY>beRX7dF12c97hP2u)O_bi)_U@jVzS;OpK$PZk2Z{-@arZ|@*G=gvFqq(v30Tlu!BNvmDOBjFTt*Kzt@_O)f{sO+J=iW-4fAgYPjQ"
    b"a&a;#Bmq(sgEDiPRCS2$LC{-xRTRHI1*HnFL~3cQ}qWtS3iV}MZs78Kc!k#^(G789~Zqy>d_g}z^8GGeLB-{Xj<!RIpfhxbIpI|T@!$uEL_2~g1t"
    b"8CLRy*j^+v7-rPj-CQe*ai{XhVQd^vUvBoC~UQ0<C!`_i&3TWcK4!QFTMAVSXzUE#gq@ktnpxll+vy+XHI=f?&Q$Rg!rlOHF-IPrD<Ju5<n_O)&s"
    b"Ps+z=Pm;^_F!DDIRvw-1+YLuSTAu?j6<%`<-=^#qAqyPtr9uLI?-z1PesRhhCP$Yb-(}D5+*!>o5gOt;!s{OkWV>B8_V*ScLIm?iO?^KxY0Xb)MM"
    b"Yl&fmGI5H%+}ND=j-%foU=_^R13AHS*4{MGS=Qa#ce|P6tW{=)aM3X!$?EV<yQ=JMD2pTJW{6WC9HLn}rTMB=}kAgJLXC#{!&J#Mie%P)n+w0#^Z"
    b"@@F29_x|R)2%%9ftFDxnr3?us5jatt^qR*T0>%buxrxwa;WRiKd&Zvp;5N)H94ZK7f-z|{%A7f1tc)50sWBGr_ce<EOS)e8OV4UX_nKfyd<6au{X"
    b"xt_@bl`^8OJsJf&fH7$ekvDxP)=5fddH8c%Jb@>bHhjdr8s;cUt6m)F04P}_i>)fjr)9D@)1e4{R+p(q4PDb)eikMar`zJsB;#<0jwcqxR^LMrnd"
    b"i6H9(uEfdj>j?lVI~9C`4LFC?;uiWmuQDFY8RhT3Sjge!Bp3;iZjhyPGDy=qj8ynlVPLZg^YHd9$4wQ@xdfH%+9&fQ!gvCjyd7geU*GF8%6Hq+_2"
    b"yWxz~U?fX3Zk=W(zG+Qg>`J<KK-W>I=KDHqzx4E|kU9SHi68TsreuH>yzu&&?xKEnQ7TVVmwfL$R8wXAJHdQ}*v#k`kpzOf*s+$-us=d0cRmHFA$"
    b"R+N->RkAP3X~^{urlbe2ydT6eAr*f-UBZz}1FE5etw!)ddc@1ypZj1C=I}U{!N$fo9dVaA;<f<!%<jMJyL6p^ZU-5{VPLyp9fVS^b;95>L4_b7GL"
    b"h0C<S_M|WrF(o{Zq{73H)LI9#A1xm-4P$p3my)IoN$STf4DO@B)Shs2PQf_>(J_d@o_%6%>5{5E97J`UfPP^TMEJ9MhPK{u|{fI`~Dm|v|=qM<~K"
    b"m;;WEJ`@{n(e3*95(j#=ny*}p9~>EG<P9Q`5GhsO*nvZ0^w|Zsw4#O{|M=^=F*~@g0oJ78f57sW?T<GqBk@m`Wk(ex#e--YT2h3`GBZsE}$2~c1$"
    b"=!?9so(w6w!<Ur<@ra$ECLa%c@h>7+jN-C0q99D)>7dI(ZoqVnp;4}RWL_?08s*HAzIPZE`8vh6Ak2zX@rtvjh}SM~`76JGHry-_CcNt1A*sp({$"
    b"x0)+0h!G#=vFfWu9s|?cf~(HM4?Qvo;tzA4fAsSU8i!%UUYs4%(u@t!VENu0@%x+IQ9S2swP+pR!6d~A^E&$nrc!(D&DdBaQSZDM^r2Cq;8U|HwY"
    b"2+kodmpD<DQBOYi3O4@|3rh&KR&J-X#tTm-7#;T8*4L*sH85@G-UGGz*f@^9&je4+k|}vEqOUl~QMAmTgd>jD*S+Fz`OagV1*hSy2eDgMMsuat4*"
    b"Aq44M106%g4N@^T)WmH)K8VhPm?Ey>&D%;m5`Ox1vH=mO~c@GIlVCr+K%)kD3I0!T_NemJTw(tuyqa=FBXTh{*!yFOSO$iy5-1ou>MAuu-P0BD$("
    b"26`K%7bxY_eZUAGesGq@1`2&JD&|VOOL2Wx_kZq=yX*Bb4M@2eJ)YiYG%gg&55oA_$QpD<JWAxR;&|)Jp{FMV}P(zp<!9z%x@xRZL;o-%I>}WXKt"
    b"R~Y#DNSz&NG}<ov5_c?Eeoj*Qces-zI#AvKhA?iH@Z;M$RIkHVIydfZhR!HH8U&g80bu>xxqSWj7ewFHnI7OHE)RhSkHXr_%qH7IQLVfmMS;WNaI"
    b"zaNf@!x{f}-kW*zq)fmDI<n7bp!9~b^igs6B4LR=8r}rYs*f;d;0U@S9C_5V$=S2n<CUlTKj_{DwJT4tV7<6*19WCjb5)*Lqvp(evw7YwJLacPY<"
    b"J18z5u(JjC{mU>qx+k0nujvo>=T=#tz&LXyiB%y=giy!BH>)0$}b=8r)Nj^51i0NpC*$BmL_vI-!AiInhPlz!^ozG#_GvI|4)raqJLo;QBak8h-X"
    b"XSz3wCBz-U)&g~WNnFI~@?5F<sfx7RU@v=}2AZ`Cz7hlPLxpm8CvMXSS-<#=$utS}!UBCsacJ}^EcnRZT2tx)g=po<-Tsii*D<Sa_DKj>k$qppFf"
    b"ftZf-PMe#Rjqq7iV@PkiALy)MFWnXUR&!k@`qSbDR$L>r+tV4-14bx1S0S)=>0`6epC&Agce|>OBG!4&h8g9`ANqO?03j0)kD!#MC_f^L5pH6(})"
    b"fuS>WAS%ar}9*YvNl&04S7eY8=vfi8=D;)7H$1Kkm}S?e>L4Hii%O`qJIjijAOqhv+$H7268Jc5|l<U4U$dwd-G>aXV&foZdle^LVA2(X?$_X-?6"
    b"=n|11{@dj@)?iTAB+xOv7eg+1xQ;focvY*%<k9`-6I_igiP(w>`^FR8tPpjGJ+hkMU%)!bUBU&$NkWgw@4tbLq%X+`cYp$CqEWVnt0tqfs$FmXNr"
    b"L|w868z)b7DGfa2>b_mhq%ixPIt;7U19Z2ba3G^e2<ym70iQFPV7#2yq_HqRz61MnFMk{!~CTxfpf@^?~1>1o?r)cCYA=&#JJ<kzV21+TITT%V*h"
    b"n%iod)aQ|br(6bDVGEb?-yd9&kHM0`*s@D5Wj)o+~j`Kl^1j^B{$>9Fk0KSJ1d+NH)nq23RoBZ)Jp$H{MNe_d$%nvs52uj!0=n$`>kUHUa<|@>O_"
    b"cvFe4BDU3Fk0hU8I-BubPN$Jq^YGfl`}G$#Tri3S{dngoFfYWCvha<7jM1v`<-bRAzp1{bp^zpODY%J*J7dBuk4$l+Ga;AmfrLDEhe0BxQvjOWeM"
    b"K6Yp(*`=6heggYoct3N0;RK+U_9Nrl=laxZ7H?IWyN;6EWtq{w4M$Fbw%w84UWaqx+^_>PixB8fA~0zG@YuezGg_cwhk;kiq#R%1DPj-xJZD;0TM"
    b"a@l(vy|Y2jL4Q&iD=^SYz9BE(ba7!z2pwYtj*2RPX4eHm>9l{%e=6?#;7Jgd->0qDGfdojo1U*3c_{~MFtg6^c1VeG=|DT0%<x{HXYy+c3XI)iOe"
    b"SIAK<S5mS<*w)+cGa$O&|VI`%ZOA!v5urA1BBbc7sCvQpvt#0OGo8tu$6A>ntXiw1L#PT`t<!iI4s>n*`+l1v2;=uZ+0t@Q~8`?r(W|&s(kzI(pp"
    b"Xlk!C*g{5zjcQn+$(;LTL;1>6&odn{y({959{YrOJU-VdagyOwD@;2esKN0|b-V)>i1s?v${f;;2NO$Ev7M39lWWt8<g4slDFBJd=FI$$;__7x!T"
    b"!EeP!fP#a&=)9eJBon;&OX(Y=|jYqSPpPbtf7!lj+tpiX7x1)bYF%yiN-Y~p4vHifa_rzeo+y~`Np9IsC}HvEuXPnzfX^&<t^$>i!N4NjuQZRFkQ"
    b"*}aB*rv`E7l?Zr*lz0Ci0&ic`wa?m}*nt^R)LxB0f4oMAe$!nus#9$BmtVQvw!R6<Ifj`4yW=A3Jg3rrvjyGfo?D}EVZMny?Kkay;d$D2uJs#ZHR"
    b"2KRLdIBTKgzc9`FPGjnZru<0%GWE#hRs7J71Hd>xhfEG|@93*0-lX-28xX;QL{*4fbyO^?>HwmwxFoMspzf7o>nGTaq2zEL0jpNw|D<?LePXvo6u"
    b"ev<UVRMgoiSlL^ty0=yYw|rIO*Mpf%+J+3Ki8m&i+Q#;+FdTSfI|i$8=$9<X?|BzIqFC;K)Qs0ejTn%{vgBVkgvQGS#RZf(>D^RY0X@Z_TYml7|w"
    b"^e1o3hwZw6WvUczK!tb{z+I#uH1J|`O(nu!+vA>ptHs%#;SjTxDb`e{>9exH-Bsf4aZPV;d)D&UpQ4a-ZjWn+1q8wXG2!lIeD>AuE*T&hxYZ7_>>"
    b"omlq+2*ES5D8^bN^kwo?3^G(N0$9BUba4mUYNM!im#L9QMjYq7`UxW@0^4P=saPb4e^bsXVr(LUVHf69hzl|7C2?#xUtTs9kqk*4A$I;k#-Y2{wv"
    b"q70D<y9!0>yTWeS+Q=Hrkyw839^Tm|y{lFxk;r%G@;=TNez4D)MYXEBr2QB3&jd4Zho<E~&Z6@}&woUFh?5@#eaqWSTrf6TxDoA?LmpZj($?6~b;"
    b"p-R^|E8rvQASw;)-bNk<$n*(b$jE*9RI<;{F@5^|at4U6pHW|J*nlu5lBOifv=8`cTxwDe=9EvTUBkgm^>K+@7+xQ~q~s7Ks@mV#Ryz8f!cAh7vr"
    b"HZ>eH?{l`%r*tEa_Hv_k+2TQC#b-$DJzx<DJj-evko%wie__CgxAX8<iFCmMXRi<BAgs@MeGsfHVyc9@FPxb7(0A@)~uIhS1g%BCht@joNiu{M4{"
    b"t0<&gIfpJ{tUZ-6$U^q0ajppG##P~+lBve~x<<g(CLjd<fN?WllN_=2`c>gzH1D>{Z6N>&I;N&v``1UN~`aO?!Mz0j&liV8JnZ%=H0Yqt2D$`({J"
    b"!J>mmLjlAKFYVHv6FKyDIvVcq{-O5JmU^!!H6`pjl{X$VIWQueGun0xX^-%Fu2avDb>Ov{Zn_|fq~V6$g?q_#b{%Cu<%4VVbuvoR50DUE5Vljj;m"
    b"XaLdj_C+ymXNLrl10ZBCl=rc}$1JBMEQd*rbKz;Wx0(Ap2g*<CUh6Z!rD{I{pIu3|o-UXE47c;Jem3O62pFPK~0jRH`<d}i~PS4$RMM$^3~r2XNi"
    b"#P96Ji_L&u`g?(^vA;aVPc3Fy8Cbw&%5{Kw3x7PFE<;kCY!^?>n*<$Wb!_6?`3m-WvG4>J;9K#)?rVp?&i=@|J#m5oXi6Q0B#NHl7H8NKSo<G<!N"
    b"Cu76%!tyI#&AclI_(g)KcL00EkjY4+9Pw&AEMb2SBiLp#3Vux#xZfW#7hHcL#~eTfmE|jixee-4z!LX!?gj2jZ2T3zVIes|vFpT4VP?>qi#JuNT1"
    b"nm*xIUAKu`xh29(SBdyyx&o4lI#@|M=p&{M$l)@HjOVc2plozc4g@<xg_!56gfw$XhK~liH?`3f<Vc;X^Ed4mAH`MbbHd-yT;YqQMHDA4TUO8dQ!"
    b"38{vaIRV#&iReD={Q6qqn_*-kvvJv*6_d~Gp+(&j!}IY+<4rwwMAtHtx6%U_Im>C3Z)%~VxLOY<u!+$CWo&j<B4&~FlT?PHoYiz2(wZ2!1jug&gV"
    b"3dK#pW|CS=y*U$@$&T7#jh@#T~)MjDYHygl;RS(M71H-YHB_i3i4`l091;fqRCFc(&%YeL91zgiZ|oBwWke_Iu^9cc<!qpA(ze+WrhkcpLy-{PNh"
    b"&hySShEMnUGIl0nO5&(SCsS(dSeLqGpdO*afwFQ}rNa!L&qAC=*=<$SG-+e|g=y1LYJwcD1#<5tiU~=R*EgkUvKMp7DWy^yMpTZJEsdFq!yam>(("
    b"_E4x<T{#>F4-P4xTWb%0Z1h9{6-BT>g$nZ+(d;qh6=&Sk&lbIQ`=$fLx-KjagFwnibKUqzU>mPZD`Uu@r~i_iC>k1%hr-Jwa6gAV|2gu;P}7<ic<"
    b"c2n*U(`1V0k-@=bbji;Eo?;qDLQe8VE&xJr~GRX0MUq~|d_DgM-=N6O%gztKYHa!D{9EIHMxMA$opzxjc1L?xZJLOGW8fmJ6du^%IEGrht|1N%p9"
    b"YAVp_%!e_w$M&k)zQOOWecNiV7?LCFs3ZVZX*(#J7_0RUaXhsNJRf%@|_-iT3<O+mqe!9(=;B_%4HQqRiE2Z9r)j9-8`5gyt$=gVt<6H)u`EFHPV"
    b"MlW|VW%j$h4GvL+N`)nL-To%!CGs9c6cfw0%moG(x!Gt!9Ej?U-JH#SmSs(y(hcM9(f?=wb3NJ;Swv(0h*LnmmQ73!KwDPFb;jBa;Nj7_T*t2+Nu"
    b"{rNEYI56A|QbFD~`|r}b#lM@k=9d7Njk)dErWaX#2^6yu26hFAj5O9nZPk2{7Wd#yw*AfSIv#iVYrP7ZISr%uUz?>3&^JTLlE$ewF98eFzB{RWMj"
    b"eQbDUdi>qSuqG@~vdQgv1=&PP)FDKvU4)xku18z>{FVK#(yUu@Mc=Uug5-D)4eRD!5U-)6;*E!OAPK`#%XEmM49>(%bWVyt4bd>P_Bf=UPo!o*^x"
    b"x>XhtXdbh0?EqJI0hgioQHQTurh?m6e>-U?54)~1OrMi-G5LI!~h%>gc78*U*puSUphOUt4j$8Wu0^%yh7z%=00I)jDC*xy~NSz?lvvsO<w?SIe2"
    b"L{#Mr_Tdk+&71n+Gh;q(r){uky<W<h1h1l24c3*EMhb$gv08@+~Y5_=l2dwJoZgp?tu4;9}dqz;;QWSY94HRs-~_lMVQe9S<Gx*ZoQi0?mCJfVg="
    b"U@dEiNh7V}~jGtIUn{2Ma?AI-&T1uMB!MTkps)wtza7|CTEilDAj9};MLr=lKoI<;)xa_h)2oB+cNk<lE<Y$0xbvQK>=lsPw4Pd0Os3;Uz1t7qLE"
    b"{pkH1_1EFTxhd5^q7?+nfSRP^h6frBpFa%q?EKk20d%^Jh*6R{rog!6F>!Im^&=SAaA}bx=O1*OC+RthXrtF2uh{nTy*(_aCGiW7{0aj8qSYdj@x"
    b"_cK6<5ZSpvD>FAVojjxu8PgH!~H4q+@D!US)Hv>jCj947Q^du+WXr&v7P3jRUqkBy$W1QSRJBP8^;U{Ou#>aQ4B}8Q)eWK<Ou>%2IWElIx<^iuOI"
    b"VHtY42RayoN5y#3eXbD6qYW)|>z+M2l?g0sIGA#|;u*yg75GLHT-2!fjox~WpbjUB14uJw6r>V9o*q`I2M|t8C*N^GYf+6@fvd7)u2xk|b2w39I*"
    b"E2;Q6iK;W-q%IBQ`|VaTCn?FlA2?(T9+h_|4MjU76ShE)NFr#7Ukj5FR6c})5BUH%1tg>526-vUUsN3d&n=reOB7sKm-SVd>erD$G%~jz~ILSR48"
    b"0r3{B`moHwH4N8bJE$@MeuontS(d=jmoqR$D#FNn-E-_<#O6?90sq1Sni%U1v6)JBI(h+=siK38QPW{NY!fzQHbS@dUBh+t`%an#G5CR6p8Oz6uj"
    b"NjUHABZX6i)%w3Ta0j<i`CnaGupP-IdU|d3&Oy!|Axg&!BYQE3JuHU}RL`}h6-%Z5RmyQ80h^9j13>Y(jkc9^e__n3Q_F#Osm@Xhrw!<rQQ-%bI^"
    b"JynCsdoQh<H4^@8rFK-)C$7P2w(H?=oK=bjI{)VEuMd;f2Vs#qjmZ>F!)}yiZGzhQFH?7+!>d<pgrR5e8ET*3tT5#Ns^y@#wG*@zeipWF#xoPAHR"
    b"Oj&J^S=$zHf>zbUIawP!rZ05%yeE~x*Yy?cD-tI>uN5z#RR_O*6)o=o-wEFnr7_hyf0Xm@x90=va#m)bmfk{HN*een+7s4%E47FPypGreDqd>iRU"
    b"e^jM^;q~$9`;>w9v6`Q*r2<^3!OlQ=FDN!#Y^T|*5Vztdn_7v^Z?VvJQ%Bi3n@}dBMn2HNy0Z9nQ_s3G$WiVCG8Z@v$vVjADRBv_$p{t)ct#qqRg"
    b"%?m(!;t2vyw*ZJ>n%u*6+h!$g(E?GnQ~Nj*UBt)-Av+JBZ<FJq`CdkKGBx25{UOD3F8z5#Y}d-Xf@+)<|IvFuEuck+;J`$uf<L4sU6B~{3_(nL*s"
    b"vj9t~+-O#TK)Jy01yWD{Jd!w~+~2?5PP7u>1BRvt=Ybgh80txzw#46FIqEgy4B&G~?E4pa-P6znPmS4WG@PL6kx!ic$j{ZRIy!hA9C(q*=&q46Hj"
    b"w%j5-I)z=Yh0JVq!N-T7t57<AlNi!g%-WEY-WtLQ^&td=}%j?>ULzhl_8`zK~dOED<x@xIHI#!wP5~aSI5I8v`a>_>IY;sL4hLi6f=_^X;Z<>O|R"
    b"2iUikg&;`pu-Vw#lT8_T#Q&g#FaXA`sV5U>IB7Z{troTHc&bSFQX3uQW)t%X}_%aPASl=632;grC*s2u#MQl`N5OG#1$xSnj3z1a7{BBqB%mcRRt"
    b"`rh|!_!%PP_uWFnF=MK!RylS{APdaJkXNX?y2vcW$2L%k)n>eAdRIyPdpl|An?113{u9gCU$KTQYnlALs$KQpmS1R6NSNUr&U%V!R~bM|6-p<k@c"
    b"UR4}~MTye;RODr9O?;ghR1;o&Rr9CZBgL5foQ>8eOe67&#Q1E5-%8&9Dvgv$~yA~C2_-9ne6nVmK2Sl=S*1757<XLkI!M|Vf8<T<2y*{HrjTr@Z^"
    b"I20zCZqfys@Vg|{=3cMagLhPx68Q}!k1*?~_;Jh%@HV|AqzcA6sX?_e^(Yt>`|BiO<L&T}`fzq)*whWSG`L!<2l0IDH4!3GlV8IE)7fJTD;n?zu8"
    b"Zb%3YRek6aoR|UwyoL8Nvmm(!zSiN;OY0Z#S>omqJ{TA*vyA8voCf+T6BcY>F0D8SZq`>88IOin4#pOzb<8q@DZGU)dRj#w(&+R@B%Emw2cQ>>s{"
    b"SlN7~YY^_T5ZbGYObeqTyfhz6&@cGk38U$^HXQ}XS_=*m`-_9IX4%kT6_m&y0G~qc<#brV(Ixe2ceTF&-Mp;Ga{Jeq=B1f~&0QykEHHTwX0kV_<8"
    b"zya3(a|qzsEj_xhG>bCBDHG%D|2nBTsctE=4>sVdIIf2$m9falVM(hI2syodnOH%X~9mRDX9sYrNMfH12XF(Kek>yE>^^4*5@DHL4hq0Y{$?|hg%"
    b"Gp$kG*n(=n0E?ILv<-u*Q;NL|gYcjXitMZo+!j>j?<#Q2H)*$=^$d~@btpMr3%1IkMv7seYGF9s@`6PQElw~;?r!1Y+QBXX3vHT7Yn(vBTHEADMf"
    b"d%!T}dr1B`8#PC)qI-bLXy&^n<2B%Qlz*?G$e5~eMr&Gr);J}7@R8g7;GAHsfC4`?A5x9{ykbvERvuFCPI8vk-EVFc;JDCBS_{<x-T2Zi3w4l7Ac"
    b"4{8a(uxrnmz|&4IrZo$9?YAH@9*Ur&fnsuwn4}xFXeQ>jU(@bB3Bvcs#!rg`Bd!T>^y;-ph?eIhBVc4XWrt$*V1_J=VIP78`G$!|rl}wz$JK#cwq"
    b"E(@{qh*;&??2AeM17|TEvf0eF;$e0#XWL7brJ8jhx*_Jab0>J%EkR!@4@?2fD+FjIa`eK2~sbCdhf!4Be0l-14m^5fZgZ+zEX^qq@pPf;PQ<hm)h"
    b"m^p7IzQKG(0&6;ICOv;QiO>B*2OzB!S|jYgrcKu(V}unthC0zN@#cKw9c;CpTp!p(yPwgdXQ5mhkC_g9Z;i+Ah{4&GoAX-gV=V#mU2}pF}$>mR7$"
    b"NFqo0Js!6WDj0f5Z8nok!(>rH-2&<ix?h|f3A76s0zBZWJMEv8o3Zdemz;+9TqbfhB8P*da=cQBFU>aePf$$ZoJ@SQswX)qbb9A)*|eaz^tQKoSU"
    b"D$rCqxL1Pb4ewrxQ!mj;Het*Z(lawE$?h;z1es=N`(e^&oVp&gFB|jVMK^<|)q%^*PjHH-(RTHr{xs9=F&8FkD-FK<-JyFe{2Hm0?bm2N5wxs$Nu"
    b"IQg?S}F2C|tJDXSX#+BE{F5DS1B)gn~g~0*Q~3|LrrVSfuBo#K|f_d~I0a@DEFQHr<t+emJsES~bxOP83=MTWUOvGV+QdcZEo&p=7H}hcwy88hy}"
    b"R#N^?1S*mL|fcS2k{!;=gVW&^WlGn{EHR90By(>;#Y0)d~1AX3Fu%Y!pSp?&fV6`oax8gygX9^f&8ohp+^=Vrl+n5CC9`OJKfC2<NyEcaP;cZb&L"
    b"wm_@D98>CwDmz?9Qt&|Sf}I}5s9pncKP%7A=vmE{wqneW+U=4KJqxp6UGvEIljMBOGg<eAMOG!r*hbscU7y@+3K%=@T7=q6^CdIr>RF%cNcXXRhR"
    b"5N+}tHNy03_Q+ht7N@5fZsho{;4zJK<C|8gC4bK8WmBMv&lKgabUnh(N1(`d=;$wT#7qn2)oANpEwn}lNG80%qiqJ9@#!Mp}Lg69{Xp&}5U1{ubn"
    b"i`Ger4GpX@mm?C7Y-y7jQ4>J+lK#*LY^{(F((@-q?wM&Z;Q=lUfY0@KxV~Z5b>js?^LH0h4Zz=r7X^{>*@q6jk_PqOzZW)<m$Fiu2n-tHY?n_3M4"
    b"iv}o}N7>{8=teUcXo~&R&8sPd|K1wJpFD;-7jYuWy^;zbp0W<HfL~1WK}Z%v_RNfSie=A#7#-_op1>d1t~%;O!c(ey^6JJ|^=9SQ7wV@la+`0-X7"
    b"oci`OspKquYj?3v9?_tV%z^0w*nhph|L(aiC6qHrZNhg0znW}iQTO-UoGfp3T49DE`epPFZzL*?65q)b3EgTA(?^R?1aG+VPgENi4y7?j<BuPD6&"
    b"KZ;DQ1)22J<e)<<rA!4K!wC;Kj6AF0w$nh2_I(g4Z<<cG2HduP066cMH&3}Z=uW7<v=PYU_S+*n1?RmIpE`;Ken>K62+g?vUEb%UabRUq2WE@5>e"
    b"G8&yMvHVcn(|#+RVx-<7*v5aQvs+Jq=@sMTW;dUzJ7wk3ya+BL%|dC-OSlCYcY9(Mh_I$@eI2XNS>Xi!XCAi7lh=@glWRKWeXKtbU9mlJ{AMfkEu"
    b"y$q|Yp_`G8g)B!(GFEes<&QB8^m+acUL&lWG5Ud<6f+Q(P|GtNEx)JZj<P4wPD<--*$TaviGaUE4B2%$*LmbImlhuD*o)lnZ@pS;b2!=g6cT-+ds"
    b"SSulfxw+%UfY!86STIwfNqKSiK!ha-!HZ8{=FwUNep>7UvGwpySSYK?hB8{x@7MAhL=AKYbrm^8Xr~>}lMIY|R2=anLQgmJcS0&_JL}y>X+)(}$6"
    b")1tNhYC84J=l^G`NJ8Cbp@RdpheXDH@POot*t1(5HzMu$euH?@WSD;-Qd66LPXt|Pa(6o5e7|U5<%=7D-AU>nPNAro4I^#3)!DH$S?5wxEax{tQ<"
    b"lKjg<9Y9Fx7q~dV70C$-b|XciN{hrW}o;rWusCemWFQEDCDO^FD}w_xux3ka_jl_2F=B^TvS*y{*mg3fr_S#tVIEjd@MVLW07I^5df!9Ya02S6b>"
    b"&TXX%44a%QrMcAS-HVPVS3gGfep^X&!Iq{pFkSSN}=7-{H)sS0+rPYc^eRmyYVH?iUDc}VYf*o!X7i$7LJ)-gris_Q>kA4k<#6N-)lOxupCR{`se"
    b"vZ|rDVDYo}eiXzW>o=Ne#CrnHWFLUy4!&X&2-ptgw!s#SU58Dv$+Ik{5#sIMoys3%z}!I?9w=`z9q?nL&2NRBz+#K6o>SO927@Gv=w<FzGQl=9rh"
    b"4_i^53&Bga~c=1sm}q&DRW;tFDmjNF?w1T18Y0XoUGWE*Emz+4$QldfQ`zFO5yIlOc(psTh=`Z-h;D?^b+$-Yz&Df@B0B{Y{lufF4b5Ps8?NqVeq"
    b"b!xyrRy(sN^_kZulVI(x8K`TvaQY$ebZaSl|P8T7`D$(yn9pUef84@}MAZLo>%#;pwgwmUgl|iRJ9mvzwbnupCX7D@fvFTTURP#b65jo_?zBAgC<"
    b"{OMDhYz~9_oybyW}wpQibV|q6OHWb&9KR}M_;?&-(J`u;@+f_s5K%6r$Kf5GR5JoACoH9lRC2>tCU6vu{q1?hZ*fdFj-oqQEohrV|9A0Gw~8bs!6"
    b"Q9W;N#@-0n>{NNT8|BF_P$wIADTljsT0lok2#3=Yy9HBb?hrgBB>+}!S;+P-f@YcDS_dqxzD)=C^J=T&*_h#oUhl@hZh878z|0OcyGXSwMN2tIXR"
    b"ICR*KX!6YT@t*9qqZ3ZX7^4Qk=y|=R?q0H9JzuA7@R8IY67I91Nf)FGR-X|DAHDxf@ItkhZDp!CbE2Yt8CVUq#WTbP7p%zbSENzBa+9k8AloM8Rb"
    b"0119l>*B`>xk!+&2&p8z(x+$C>!<dHyPng=z_*C6x_6FdnSh7#=iZYd8?2DWp?x&_4V9!uQS&?iwr_v(6aA-gBlxTSd3yi6P_29cMa44nY1@x6Vx"
    b"v`mHk+Ye&_r(>IM0%7b4m_yT7PP2s5<kbOn;?eyCwl(-AWLPNYWiv`<9SxAV*F^o!Ol0b1zakmjro?RLpk#({f0?6-qorJM2&RWjG(0)9U1ec@Qf"
    b"UM7&>i3q`14HsvM&-}aDe?Xd80t3tDdF8wFW<BYA8{6v2C@iN_CCA?;2AwHEzA{A2E}tz<C8!={UW`4(^Cf^%N07!D1U88fc|JdPczifTjs1{@t{"
    b")@RL=SrxQH7OM1ei;=qZ;~0O``UQ0q&EJ+R*ExJA5$`cXE5hB8;4fss29V0$jcs=@&!V`H&MXqJH?G7nmi6Aq5U&QrO9B~^(FeUP$6P50m=7*LS{"
    b"v?QygFI^1&Fqv#rX~_Tm>;|1uX{dg_xW%a*ukCTu<Rc{&CPJ)lrqqzGP`j`+oM~;s(u>b#!@a5m0nk3&_Yj8m9^PksV|v0@M}ACnTVjF0nBnWll$"
    b"J!wu>6-isXE}P*40AX-9IE@LudDHSp1fLOOIBGm6m+Z+h#_$ZebGZER+$zo3{#ip#;XjjB_r~d*T9->DMOQFN<O~FVV(Xxmctugx^L`oEOqc&nmQ"
    b"G+=n63Gh;{2VKRJJIHuZV9rMG#@@>QECa7InC4_t`1Sz`<w4<A`-16>9iL_zUCUAykzz2wkrIy+CGk+Czl9&eEX@G3Y^!utf0Qz%8ed5Fy=VY<_-"
    b"<=y4G(|i@KuNWG;_j`ee>5_s;hK6rVA$0@wYg3#d|0ox5)UZyW8yLEXhKNk(-PCK`B}IPYRKUSG|RG9^CVsr12y0D4smXeQ#0lvPepWGF4n&;Hm_"
    b"bxw+G5Cjj1C{5tFF;OS|TzC8Y$~)@?<r){v=IrNbA3_ljEU;IVMp2l|7a-;S39KR7r!U)CqQjbVl_%iLF6&;fF36(A|>6d39hS$3<px`tqG6_C}y"
    b"ke?!?!DH_edXdZ-Voc}$u(xOJMd95gg;Twld!$S2nrl^?i;>L5N=1iZu{}%^AfeKkn((PynIx<4aN`#-njVqiE|AT-Z`k)&PTgdf-%rL-QNSvYLX"
    b"72m%pLK5H_f$!F^hp*6)_oT;gO$ef3g7m$W_SCA3wo%+dA~DHpX(ZI+#^CLw;9#GQkcBBI>X@m>N9%bS@>*ZkOcQC2Zl}^$UJd6@~cqqr=C9A|>Y"
    b"(Sf*5WXwYHOMN7$Q_sp1lBz>;WS4Iz5O-|M0$saKZ!FSQUR#{QPXJ~<!o7zuYffld0+fuF@6oL95)-L7B8-dgDs#y${Sb!mw9TBziSNQM*ew#xal"
    b"xB|@+0cxmsDd6lv$=PiOjWP16pZWhc_5#}46!-&jq{u+%h3YJ`1=h~dquV7I~i3SApgpepW%2g(&GN<JV87gn{NG&Q?J^?tn4N<A!q2zO8Mg#p0n"
    b"1C6vtK+fFxP?mOI*CFQ<i&c9>hpHWAW!DAI;|E>rpygsUACJ2w46+(YVgP}UHPUQiPt^$VyHx3?ruZyhsCx<~!ppMAqc)Y{b%Nl^S*z$#Ih?Q8j;"
    b"b0M;K0rY5G<D93Us&fpPkvRgG@EEqd{inNwsGKZg=#O9U>FRD!o<}5onBj+B1d`-lfNie^HpF0zC8>R%!eHF(I^pPmfp(wLym?3&8DtRl0@tacwt"
    b"kp4QdH0oRXfhMt&M6TR^PDLco+&ah!%{~pvSj^9o!Y?wL#|;CF-k`j2qBkp5GLpmXyRTZP!P+|8!yX<CUXb;{A=O(FN9MT;tO0nRh)^2j`tFee12"
    b"Dv+8sMDz|<#UJM}sUE&MuPd;CU@riu5ea%A5HFE^mMIAO4m8oLj{E!uiv0rjNH5;`FuW2bn&yFBhRQZv_!VuoWEUV<dNe&MOJW4;w*=GRTD0p*KG"
    b"9@>j4tric0Rp%{aOM#P99ojKHk}=;<j;}07`I`s2dvyE+>LPGEN0i=Aj--|evHkE=lS5FqILUQk#!BK&UNhKGToV7*eju5#JPAnSoSh~DI~<cEKu"
    b"g2@TQw9PcLkAta&z@vUsMuw?P`)veRSOppj$F0E-$l1VaLI(hC3aL9zVMiqgC`y*>0Lg=+G}SM1A9(4KT;vwzi`3?!VwQdjI}Q3ImNfKV94^G}SX"
    b"MHikx6uS%XD+g&hTsg@Or5FRDvL%AyOi6J@zdyINc`#aJ^DEeyV?IX6CYo6nMTH|!1X4-FC?ch$yb5H0cfqL2rD+Gz9+gdG+B&9sKL%&M=RfjiZ~"
    b"Wef*Th31kAhT%Up&?`W9<~|-C*pg4@XhBi|HUaxQ_l)jx;EaK{Tkw#7bQdSy~{%$jSAlz+awwE^I%xo)j5WTB?{&^o2EBW>v>Til!v9lU{BYTIoL"
    b"O@gG^naRCN}I*>#8y%*w#eu;DU`d&05$xy)%;rUi1k4;XjsrqX3-A>r@L=bQksBP}hT71G1cRlaW>a~z51i*1ix9Fdd6KMueh5B$(h1pN@$#cY0Z"
    b"e}I)#~{KAlQ?D<6t>d4v3+Jz1p29YZch-{Sf{zH_$c%iBuI+Zn;iL&m-NN_*PC;@j=#~RxRDc}%y#YoFIQRcOQnwhM*GxaWjdrn+o7!^!+ta0EDa"
    b"&z^;KrB8E<WRjXA#;3F7fgBT)+QXZyaG1Ct2-%L6NiP?AA$T(6E&_pEct1ZDeIA`uZ^du5RT+&DM9qJfa5Gj_`JVk^o^%XeL|qLKs5qox48gy_XJ"
    b"+aq&2C8je<VZ9ybj|SQ=EKmq&-X1@AGxtzh7I+Jz+$>&Uop>R4Z}A-`IeN2os^EyWo#Zm%(KF#1_o(fJY&O4{lsFkFnG$Q@J&7rcRR%P`9LaEknr"
    b"B>Ao4K=bf}9u^+U!pz`y8?-;--AS<blQ`$XRbv5VQzTc>3Vdb1mX(;RK-ot>q3|$)qOy4ufv*#rk%(wTE9daiiuHCTgs1cZD%E6bKPAW$KC&Cr?1"
    b"GD|oXnS1h)ep!`HZyv*c1XFKWSMv*b74!rn+BQC}j(^exnNuP9lvkn<5#G-(Xr>@wpXkwQ)bVX%k0t)8#q?K3(9`J7%y?Pbb{at=$!0ma(>GZzSl"
    b"`DzXIma=Fa7Cv%5O_3)*J4-=)$iIp9+^-Rq$mDnjxF=H==5>71hDwItX0z%-2Jri^1-cHbIAL_%h*vD=$+@dRheyUwU@1KUkPGNJ;JCH=&SI%RcY"
    b"<jbli4c&AYIJO7w+&Mn$RxGRporM2~z1z%Rb@E%2h|sKS?<`dhYm<dV{2fR=|8%FqN3<$#S&obiAUH!1~teidX5Vz=c6er#dIruffBe)6YuYCN^r"
    b"VVFF|rR)2B>gYAvO|H$MGaX)6JCwp;-3f_PrrTr1eimE<75EyrptZkrmDmJCOmlT_DSD0PDD*83(_4W5;j`KXQ+&`_BO?FVx0LU6K!B}F3ll=t6n"
    b"SJE_(O3M@rAOXF8k}QjQHXyP?E0YGT$>OG9L+VDZ$P!U#y{&wszDs@YYGTs=Xjn^VP#R-<YS)D*LklyGo94QJ(Bf{`*AC9Rm>5L?UAO>}o`Y1Wyj"
    b"rbcDf;&rd0NGo5_cfS_{h&o{E{LOC^?v?IHFa{c7wKf7j$mEkLTtjcE_n<PchdrA}(b>(%c!+S6uu={L7&wrJ9kvC>jlL5TR1ANM=xtls8VzV#KA"
    b"H!?%D5#6_>VEzFgHB+e7~Q|vX`>rLhEk{DG_OE-Y*wmBdbVbp<gV~gkkHW}II@9>(9qO-mN6r|0oO)u+}is%O(UI{Pzye->FhkJjR|Gyj=|%o4*~"
    b"E3DStleS0%uP*!~h{)M?_wmf_n(QRb{`)fJe3-ayv5hZ;FPxjp}9e1wXMZ)Iqbx*dpI>Lj_b;W<x%wh;ppVQ@-a0;r-UjvGLur=~$#kvlbb@~1fC"
    b">qlyKc@*+hM-pZ~V&O_6CKlwKBI^i@qGYkr<0zrlp^eoDZCO~1&#$Xq`;z|(W^FFdAa71m{MFOSeQJdu0d9MbO7LeP#wu>@=@nQCs;lcjS2fxfJ?"
    b"R+vRQ@`?b#B&5U#D^ME_B0W6K{(l|G!<-STy)VKIUGGrW#BZ3#BBeVmjX?z<psP!9lDQ%8073J2UYvbO#41C(&vo{UaI4Ti@-2ULQ=(5)p%O<lK_"
    b"#cgr^urgmJ`XOaGxv)R(EC*dc+0Cl1qXJToIYUjq&PEX3U&1tTH@7(_u26MENp`jhXH_>@8BQJIr4Hy3(lD&`Z(0R;&O;3x4XETxheO4TF13^BY^"
    b"tFd7i@GQDoxrz7z5er`Dd&KoU?R_wr7z}W-8fxOl7nqE#$B^Uq(*<}Qa7~g%_Uv_GPThDT@&NyLQEq7?ONYci`+1?V0T4_Bm$r6R#jBBMi9Z<!U5"
    b"?3==<u%S)1lyT(*;zEI`F^PMi=~qTOgh*<L1(zS;wOP)=LR!_w<(EPmQx{hbZdP!BTSHt$mVneqTeF01haXUvdyu1J7;7kT0LgWX2rc)%_k(OMUK"
    b"?Z^IqUI-~wB!6bepCQ7v)d{uo9MqPzz1fg;OSD+CVuFu5$YMBZ;wKck+QgLM?A9SZZq=M@R712I9QgW?dSyRPQr$4h3W|3FVE(gxQ#q0<LWt`rMM"
    b"93tSMz;4V4*B=X<YLg@%ngGm>O@?0%SuZH#}3T{TwOtUk_#xTVvCg!KyAOIukSif+D_3oxGn;ekL$opmAIpmra>>Nnq+D$U%`DK)*#k8oC6ZX69$"
    b"ZX%h?s{$ulAWzv<4M#t?lVx2{H5bJ)gr#Knb<}GN}$C`Gm?_upJhoqBs-YYQp3~J*)!7GNDUiY$4A&$tDtlChfsezh9s`G1OlWR1(`7#tG%;5b{c"
    b"FPqphJ4N_-|8Om!ckGt1oJuWz=uh{{~ZMFK?x7U@D_*x0I9UM@N26;5@P6alA55;j^aJ@;NnTxy<WiMVo&w1ZMb@Tqrban((`*rnFOe8f>`xi`%}"
    b"LL8HbMqYXP&v)kfhQ{dq*;giS&g2clCH(M7<5QN;gmm6fyp9A5HH$Fg9IkC)9LQW}ckFYtIt=AjW#s>lBlai2b*_kimnF+L)>w~bjz3fz^2Ds;8!"
    b"dMxrJhQ_+O9pJAe5n0Rc?wRT;&)26j7m#KAgO<Ei;OE<ZK=$NS+Tsj0HOzgo2Q%_)qjWnsWH1a+u1=t;2jHT(RpdS06Ww{<rrIN;kURwJ_0`v6I="
    b"HxVbLCu1=DPZGCRf;BVR5>BaXuJr_a^;{iS1uJ|HPlP4e8@NymmVR>4a)p6RQLBA5!h11AJqgHXf1t^mSkDv-XFIWwC!OT@)%tR^6eWbsnsPx_q7"
    b"-^2{P^LYr|pVbEQ(n(tpFWk6`K$2MEanLb?$7;2{-_yMxL>XyyQxV#5ThDDX9^2`CWKWbhX3&JMcvNH&?4j6s6N_Q@jZqqxvX0{m0e0)Z5_io7j7"
    b"u2rgHYvA<J%D!i=+;dtrKx0<xCPLoWR*++NJo53p*7u^UH^}-J)10YF9p5asnJkXu|w%M0^gqo<ydrV{=FYTK<9UOscb^Fec$ZLFzz86|9CzCd(}"
    b"Zf@&~U!P&V=034Uh*5QYSfFPUj3E!&t=Z~P*l=<g8p)LAKoO(y@dB`&V0&<wCH0OZsboj<wTHIr@kVis5~Qie;*V+X(;@~_w(@bPkK(+bltZQ$2*"
    b"fE7+PIz#UfZ?G(BTdN2+NUdo@*JOfmJ{1P?jE0$+DU>|0GHaM^FDLS^z?F5%ifpn}4{cya?4MJ_NKujNl*cDpjKA_io=yUC@(6$6^uU>+!Wluk76"
    b"*KuYHTINp3DoX(|zZd<$Goyv?M!IPx2zcxw{eJU8l5$(z;avZ~#ku=c}~}n)uRHz{Tk%xL)}I@sY-dLt(D2!^Ov>>YWDPB1Q(BJ6fcH+}-9#?p&7"
    b"tgi=d>6UbTFn@CfXJZ_d}hIvwW7}wkx(_!{A*`I>+kTN-&jq8v^hyy6g0nV1~r!FF+j^;$Mw>N@wqBEcg8$O94phqRzLSmo%xTC-+&2(BN)VL)k)"
    b"8WJ|=0m~%>%i6;58|DHJc3L5^={Wa(|M-pR$D}ZH{QxZ-3n5K(raa&=01AU8ffAv$#~^9yeCK+45*OL+Q3gd$)EKkz}1Iu!UCSy^YtXOynM=ue=i"
    b"R^jlfN0YNvhMa$aVgON$X`hlAWoWcn*>^XN}}eracJ%brQX9vwI5X?fD+mmYN^-=hu5-|0W`Amnx$2+s9_>ZOUi1ak&29Uea^$LaayH`38BqnBfl"
    b"1vQ2oj{=<7ms}isg})4ir69jff@~aMFY%3guP5A{F2C*ecWmdOqn-VBkFNwICZhGw4tq-3^YdUZ_H^ac{d~r^6|yMHcW}(g8Z1!_pk{;4=Mtud3{"
    b"b6sIwBPN9Ixg?ml>Z*B=SpyAd|X+X^GNy)8$9P5%jm{2w|+g<lpH_0Hh5LVT#wEP|$3b(G<|5!rKg2buKi**cT4*LZE$@PrZsnn*q%4qbLCD)-RE"
    b"}{IWpRxBUkx!M{uwy0W{et;8nG>d@0yZrAy(_t=L)yy^JF@3u2H2atjT+U~vmtF&LD2FjP}`<te8g;^mfKKH>ZM1_J0S%;W;TYU)(JIk@DEvQ-pr"
    b"$)lqDUZd0GyH=F_{dv{4t7g9N9{hUU;H2j%aZ{7m&J^1cUCup&Jt4~YYR(YBKr{60;Vs3L^qlpu<zXlI^ok)YXjB?W%8V*gtaV(7bmalUK*Hmi9T"
    b"e+^&a`lwE{WZRBWzCowdYl-!%aX=$xvNpX@-K{o=yXaLw;<ZN<4op-k#rt#9&7F5dAAqC*rtT9fWFSp9+As=BJw3*mv|yP`HESGz#$AW)g*NQaUe"
    b"_W^$=8`)z0m4V$R_AXn<2X&?9RkXEHt@zjlYLg!Ilz$7p9p;RqV!Jramr-)`!Wj*6J_=IgT<V9`5mPSAAt(N(V+WzD`O#BW7Mxd)D|SbFy4zO&*U"
    b"w$EZ+<Ko1G3GC_k=ykr?so3wf$*c%tKDlJM;ih5Zv5f_64Y?Kv??UI!x*CS|7*N_Qv?x!eOSY1I{3wqHBPY^-e>)k)VjsvNAR;7#EI>vugHjRPaT"
    b"CO(<=LZj!NXz6=$^;s<h5U9HzDx{3+_JzA?YKyjg+w28CAE^{6+5`=i25a_6L4u%VtgP<UJA`uez>wCCE#RTIX=CFk8C{Lyx54Kk`zfpP)ZyZSnO"
    b"khhsWJq0>DgmQUR?)ky2SnitCnz5IHPB&)s?`<mZr)mp>s09zu2)T8^kUcuKwDdJ_{>Vee=$5F$70A1{=zn^4f23k$Os(YJ2=F&1<j2Hs9^Nn?aB"
    b"N&ch<R}J<fJ5T~e04NkXqUu{XJLi;?7@F|@^*1_@K#>kyL!5Ug4|bA)NmnKxPB!7t`%G;1oPUy)t*f32z^;hZ_G;RnbWdxQmv<Aim$HWs+uKPT?&"
    b"wI{QwcT!QDxAWB^^q|_6H-2{P8pegf*DTRFrx=5Efq5X}!tYW09@5jFb3thewm(N*!<L`=KDx-6Ni1|)ek6v)GtK`HsF30>AeCF}FA|RUxYrX8`-"
    b"}M4HAGRwU%`eexldNzG*xE=lw);rxL%tdq)HME5>FIeSxriJ=4m`D<{1x7_Io?Oks>Yk!EBSIE_`Qn^!yaz9*q_8A7J?ozw^Y)dDkTRKROE3!YmA"
    b"K>dGv$H^;e2Pb1BQ_5qS`F*aa~Z){6GU=LllbNRM9`Zy>>1$n@c*&slUT$g=F*)YirR>f{XxPPt{g)(Mf`Vd0%QBQ|O!Ak{x*##c%{8lx=6iT*C$"
    b"GxIo6uI87p=U&n*RS8m;5&Tt?(NetVrSpijPxJuuW7g8pa_BWT8STxr!V{wy0wUFCdM0f;25deZfqRku}HtkY9IH>xbL=%3XZJBub{mO>UqgTETi"
    b"##Uo4f>1#{;Wc6t4<PE%stnW9D1E}lAPv^U-{`$y#ooAmhcb*BcMz@Ie%JSJjgiB(2AI&$23c*#2+LWd#7h~h<)!n-Ww7A<r#$0@Es%i9Z)HP{TU"
    b"1!OVFg?BKpV_dV~(t!6dQTYDY9tcT%BfdZ1rtVePpO7PB?Uy4PF0B7;soV{CT~3pUj~>fnD`HA9W6JxIUG-1eQgkw^;=RRYLr$Ym$+oID>_ibhL;"
    b"68h-HBQk8P6h<d^jOs!p5?pfKiL8#D&V%VJX&`d@DPhG7g0UUvw07J53~@olsP`L^R8MVJXlQD`u8&)*%cY7^gM2&zn8xkSNoy*1tExcT%})K}%w"
    b"_YfODh)FS0N+R^reQprBW&SlAcu{@^$MI44c#^p1GgSNDOu999gR&VI03w1+}LDC~MhP#d7#j_0rw0BK%m+U&Xz0eVQ@E^>@W`MB9e-W)g4nr>@{"
    b"&->33!>{|Rp-q^5zB+S6WK3~*puJ={}X|wKtPIH)TL^PKJLlAop;uikw`@#w60&94!`8%pwgzs@d2#xd{5jYTwS|IcZWtEG9|s7u7b$*H6)%+GE!"
    b">T`>R7z6s5}6R?dv$Mr>4c%NT6L2|c9BEgEhO`VnJAxFUWcJMp|Oj@;x;wke2ea7prK-=e~cxo<Y-zf{arHj5ySop$1H&~8B0pAzQBqljZamAR=_"
    b"6*EnH_XYWl#o%EyMmgjA&2CX?={}_O%E#nu;#-%lQ+@t+BlGo(tm@Wj{$cqI=YYvhr1asVhkPC0+DRcXhH*o3zF9?R{X-mMzzsC^-n$Z@o=05lEM"
    b"~A}*RN2!*D*S5(L2Z2liwM~m!F@vkjAYR+;~-nf#&zMKPP*|25GT4PwLy+rkeU=6)-fr?A@m^otf{!L!+cMKF~C-=^iuu!+RcB@<XC^I?3b;4KZ("
    b"EEi3M9#o|=X=}k1Gc1>&~oUNkvH`nIFum*%lnG^J1Tr%eVQ8YE%zvnSljloAHPq@3k)WsK8-Gc5Kx1SDGX!u6d`A9~3^0x_{*BX~=tPp`p{U>wVe"
    b"mtklv7~5ET-ATGO~X7WRP<h}IsbF1ZDsPzbIV{;35Y}K$j&0)qMY!9q_~!wVYxLixxd31G$jZFOgc}ICfs?}yWpc3QdXC)#~&Tu#9rk%GLibB_6E"
    b"xxQZv&3)>uYIHQ6vt!;`B^g3jw?FDb8u)Y$$N4)pK$i_lh2a)pHiE#Hjw0LK;IvlG(;O^mPnA7nBLm`?EkH#$eOLfx4oj`3)l4oib20py!yvnXwK"
    b"FWBNYfE`*GK0sVmZ8jAS(Xsa`u{!$JxiakxWlLnGJZ(*Z;meFf+#&QdSO)6xH*&U=CWa~*l+fLP2p6BEGZ2%sU+)_$`5ougcCyqa;c#wh=ZN7n$O"
    b"SH7qm6VN=vG_@me=BAmZ;@q%qG^YL+LH#Q7fpSjYAVGeB?7kLO9l>O=j-5J$ye2Vbf-UL$M(&<i^jt0(J}*o0648Ibqg4^NkZg>&O81`rad9da-;"
    b"WEVoTT2x}TE?p#-jY4fRC7!a-_%cQL2buqDdE|eE7P~t>j+SFz^LmhZ(bd#rW>Y=3B@ZJ%tJRp!yGnc%$7#Q4qXy@qDsI4pYX>8BJ0CNkUlV+Fb^"
    b"<<1+rttB8f_>-QLZS#&{DYM3fySSZ2s7!Txg)Sz#q^O*j3C7JbJOLKzHL|m@FwU_ZY51fE65OHQhyf4PG(kOte-**>N0}(kpSxiiEBd%42hKvxw_"
    b"K%^)s=u!J^$q!%HDtg{C)cVRPANEugaQ#7`xlu|oniIFp-&X8vI>rP^#N9pyOlVE|d7$e>aa`2NO?6o;Ja=%RWbUlR~fGxgmCi95m5orChOAAy<{"
    b"A}-3lZvt)8s<sR$J!PMvfppO1;`57Jz|>EgH)~04Rt6tltsbofxt22M1IITV_1XgUhLn2em-lm4*&y<*WO&>)_n~=*WK2YSf^RV`!#S@3wA9~Fl5"
    b"zgP^%2DM8>OUDl`@*48c*={nqR!$)ze-qKA%2%%|xs`!FzY8#}0odZ{*QVQKmw~!(iE%6!wm>uGB(s;>^Ub?>12kN4R@FWRXL}cWbT;c%z5vS_aV"
    b"142Q(lBO^P%k|O4p*gW3xI0;gWH2(--&H`5V)cU6#hwqU{P~bd19`7x<nV)lCV>|tUo;Z&74C(NB#)(y%CJZv$@^~mlO%bL3#@xFdvooc*H05B=W"
    b"|S#1wUAJ7zxXSVOy?i9syk{*U*nuIpKSPOnRcS%-%udt<fo442%Qklw%V>c=4`fAOkB^D`8_yt;wJkV9qI#-=w_Iz)YmF%HpMtxd2AdAGH{I0LKK"
    b"ntJ_GdOs(>?e+x8sLb~cBf$Ci}Z*HRZs(NFs3&qP~m0-l4E*=DI)7(o465mjaTn3$;FYQ3}YMc+sQ-OpivjOls-h;=0#ME4ol_g={dgF~M7>kR?e"
    b"(KUSv?TU0P!l9<!WpO^ZrsSVC`wjtJ23b;&(QC+-$F;~OYL<bR{4#&2ZE%k`uhv#*oyouKN)_~bE?5ieA!iu7#?!SP_szQ*tIFh~SDCSR|BU770|"
    b"#n1q4l_{9jy*NI>35`kT+it)FiWGh)%;d-xeBNuqxaoZY==;7TAgjg-<loaaonN4rd}mytMO25DhHt9N*@08S^JAL&DJk)+At3UXcg|!$&3Y8-9("
    b"$z!grdrYe=Wl!9e;1@j6;@RCFuXu|X#d*EbYew`S|%lGCM044gl?9fG<C3gkS_B(djP*zz3uO7KC|G&I2PRkm%EBeov`??!#LvRP;P}(gxt`J)qK"
    b"Ng~g67|B(_%LjifSa5BDXPkVIGkpZN?@&#l`;C;@ki3w$aKr!2eU6knb(M80<){$q9J+j%%kiwzxAl?yTg&1M*#kNjHrc*C7ieJLA!&h>%jL15j("
    b"!Na|w2>S(*aq(w#B`{lTr=F!J{nS9zxUb$3_`IWtb4SNJdne*PX=i4B7=@2Z+1e>Ly=y90GK61aHml*t53y%zYU&sFjpbT~Lm@}<JsA%UAFwLl^6"
    b"bSFM8p7ZEd;^umiBLylbxrSG_%v1ECzYDlibX@vlhp8#O*BjaA&Tbt4&<qz_EwJv{lKJU+dO<^LK3tq;DX^4ft3hrBvqgx}5l6FHjQiMa*@>z)25"
    b"Ek7XKA^`RzY`)-2!ggy53=e4$*zD4pd?jl`z4fvEKuy;zuqXd+ZX~HmmphEE%PpjF3YLB^-C>DWL9mg%+@*<rvD(J1#45<5$GbUxLwU>aRAaPd3s"
    b"mwsVDy$H=ptlBo9O$F!*#wFmpKr5j~SL3P<DSnqeHm5->Ri3_jZ?ikb>J)R{6xJ=09hBd_})f`K7g<ODRrhZ)`2f~2eK+Pm@&XV$F{bE^J{VRz3n"
    b"?|A@HY%f2nc`)0GPc{sb+u9pAWPh8ax*suogRA=a{AxK?o|MXWWb&4$@QrflA9-_tKo0dfn8>sf!e8B>&0(KdyVUP2O3xM1vSX=wV^e6r|DPj)H3"
    b"X${5MGymL7AjsdX?AznC9=PL87RSuBX$o#bl7vLECllEv&)gFb*o7zjg`=&nRVS)d@H3`ESU<8H2!tDR+}!L50C7>2J;<gM{QhCNGkUe{euSZc}7"
    b"rTda(Q<i_c3^;~c)W6Vy7G<E85zuMOw8Se<+Q(?ejK$Unl=<I2y245aUiT1lBzHR*IIZ8Wqm~42Iv;2F*)@oQz>6iC6FXuvT(KRN<kzVeQKX-K@C"
    b"}z8on!ZK(|9s&CYi62r<Ie%U;F(d#0%SRI;o1xONBX0nH;G+nPcIN#fNRj=Ptd2Ys1h40pv2eN5J9jed%zuYSf!hf;m_XaUx=GL@%AkelU_jDT{^"
    b"<9i%vbqmcAFC%)c<mHvXv)GF}LOu^Mz-|waDsXyR$*aHC<yHyHVBzoC-;te8;twUJczZ!aH)ZXt6e?vDY66cR>v7HP9Eb?RM_zNavLvC1vmVF5lk"
    b"%7#`q(kok9i|O^<Fe=7(V%gkt~bfGckd3g2rsywcbMypbNGJ`)cv_XT8m^c6~K`a!H6o2Y>ysxJq7B;Vz*Uh|M>aViSobz*y>k>U>k-nRF&sz>AX"
    b"x}!P(2GW>z(}T_$~*{KE6EI6qJJVTGUH5&{zet@<VLn^SUaMTQ21<qniJdTV+<C;}9d-P7E{5`Ku@d08xndz{Jt@}fpl0obwpQJCe?zVEs#vNqRi"
    b"{KU26Kb1u441GkX4bkb*Q%AW_(B^Sj8m>EoB_g#Y*{|xlik=G{^Qql!voT*b*YvT?hLJ@HDtgGHz;pZ<Q`pYjdzxu##3Wx;fni6#*!(D?Xe^uQRA"
    b"IPp>HBybOQqjLshMq2?={tx%x2ca11#O3fwhD<HrH?6T^wn2C$gCu5{E>E!I7|gWG~oVt_6w6zUi))6Q)?9X9E%RMtcbg&AZXq3m1<xX!+PPIitW"
    b"{a1W%(7c7oR$ggKK>k~q+M#&lq-HGgan7-Ff@t0q6z11#Er^XO*3c-x8D)gIokm+8QF*sBrGkcLoA320=c#2FmUzn|h8;l3qbWKwBU;=L;eD6bfo"
    b"`17346YW8IY{ZAw>?JC0R3b)jHgcMJvnPCBv7Sh>S%Sb^1+C~>us{IEBhU6qn0lw67sgis2Z2q(RNL!uO(8HsZe)D@&a<xyHTa*Uzk|<svyUj&*h"
    b"g;kG@b>4c5+2ZaYit*_tX;An9^XDqBRYK*BO?-`TY#==zGpKS+;!R!y><K1-NvR?}!auy*rc$??O)3R|fd)7KmL^8LW)rDtW-Du|XGHH?ZRRjnc&"
    b"@qmn^b)wbRZp*bkg0zFab>=39$BHptZCz*1sA}Gnq!E4`FP2z>%QFf7Ig)z9<!@lscK|z<^g$Oujnn89MEwGj&iq8BO{50L5ftEgoBV5C$n-roL1"
    b"4;QZeh9Dw0?LcUQkU>i)LBim+SuClLGAQN$6`&o9AzjuGaUm;4lGY+O!a<106h}^kxZp@raUXLTlHDlHE~FcHr$9cg<>toS*nxCctF-C*~Asq)To"
    b"0Qm;`T*0Gl&I_Td@jX)r)CeDzrNq}#%tP))Tvgw6xtL6TuaOZWPy4ow>equZb6GBe<(8DGzTfk=WT?sA}3jw;Buk*TTu=}LLyy@9rMruwv9co3M{"
    b"9f)a8xPDHC^x7bH{m7bOM)Fq=<T(tfim&bLo~Y-yS$YT3$($mVXP}@?-~>*MC`3`a8R+e-ikM$tBrV}->jSezwZyQgXNu6dMy&Na~YE*$r-FSC(3"
    b")1aN~b)Frfkd=hwZrX^q;=D85y}(PAm!U6yG$TsI$<K*X0)zat?8#9Dt`*dIcyE^pQ$UW_@qkVB?~u6)GT{qGY`pR~2{dSI&%-u$~oeXD~o_Y+5I"
    b"#4XAJ9sVfvAHQflB)Qp;i2%>(xcgGCJPpRdjEMr3qSXL@AZ@Nqab`(;%MpST^w1z68}FC8JKW%9O+FM;q-5;qdEg+#jD9}{Eb=HRv^4?g_474S`8"
    b"C+87)%=h&ZBgDycfmbG~2{g5opZFfrg%p>g#D(Oe_z1fLV6@^I7r&aQs6%(dE%^C-m6VA{`_S%?w>G%hMt?Q%Q%BcY{ZfAyFM58B!CV!y?0AKn97"
    b";{u*w3IZ%k&HUKsZdDO$$?|PR&evQEv95u^r9DxDcAK3KMd*Xxp!HIe=a~s29-&s!Ms)Lg8Ne5KcrILjj%8_DH<p2g6LQt~9y|S^W|0*sah61NiN"
    b"-Oe?^%-WKrHW@-;!D|bDQf#vEUd6qdZ~W{T=8@G{GlF7eyf`#+a=_jCR_VR%6=bH6K+55crdf#bLX1yvUL8;F_u<qLUeW|59_lg(j=@l6Fbr#r@%"
    b"V!hfCmHml80f8z(|A5uC*f4GTNiBKc2!b>wgs1Zm<p*@3aH<Ag=N;_9W@kX-CHx6JT<04|$YV*q@6ff=#iqd{cgU}yH<ADKjRZE*)U3!V}zsMLD0"
    b"TNvQ}+DDt9*qn6nWlN%?FXz@Mao5rTu85kvN(qHJLq0lS421-8cN~%`CoPV0d~vBH7B*x^o8C8IL-JF}6!CAj=&&c<B5X-7nAHV?{Zm#@x(kQrKp"
    b"|2mtvJ@_1|@$CDOPyTyRj3|hc4^mEc1|BR_pp9@Bvab7`-q1itL8^9DXEvd>wYM*@JXRfbcQq4^t3_iPlxlAWj$~HRsGd{l@R3t%==7drP}ZK1fo"
    b"^TdqZ6sXJOmy=M3{)9kTFLG?d}{(*kmK^Xo+$XcWHKw|6Sv#2Ls9`Zxbv|GT+;VQK^!skw?Whg*DMBT@iz|bL31~Eg_+7a!*ZknYTYCI*L1=Llol"
    b"qs!t(pz@HGy}v6HK9q-vqE>}Ng`zTxm;PE675X_NwV9nSyQPP=9{!jBIUs=EezB@>OhTp$|_K>9{|>D7XZdG@_F4OMn%A1Ial%MH!$bhA0Cn3qgk"
    b"W7=bxHFIM6sNgT<zi{z3GOLACU3I9;nK(1$b(e(oQWjDf{$-Bc`!ee!x!Ycz{XrpuTqi*B_xe&qkfz_f_yli&nz_4(Y#%3<PrhJrvk{xB%u>uk_o"
    b"I561U6pNFob$s3ne$Ssp9zQB_vRXqsext9IJ8l}rnxKJ?TBp5&PkDCVOBtc?Jz6yn09IgNf%vJ2DJ0n4#-;lNW?*B9-nB{%dH_vi!m)QLfi=sc(?"
    b"+!$@kYAYZhHwGzWzSY$z?tu&IOJ6C0k3*5NE=AgailN#DpRwskUwoS;Yxnej$eb5k+PBP}RgJUvc$KkemBfR-wPD{nmX?^T;C6H%IZ8SpXkj&LZJ"
    b"BnGFFNl|%H@1=~<dDG}n`z?Wc#NFLE(4`EsB3=u}(m6}{nKyw`;)~Njki?q$&u7gbt#vk(qPJVs)%s>U<-?*k^!9%;0edk#72S93s2^LBc>M~)r>"
    b"hzMT0v!I<K`oGI5YOE-kEMbS=9%8O+#~y{(;s5k!pswmcW1pB?9xdTCOG@1O%rqf-PZe{z+SbcT*$_xB5K=_1-k>U;4g(pZJ=zKdiYvcO$yK)uqp"
    b"+q0x0pJFKL%i)mf%iePgq@O>7^nWJ{dJm$0xW#J)TLUMXkhbH}c~Z)~iyVRGtuOK5T>uqA$zaW{WBmU&~$08kz<CpgjLX*qK6)eu<MNi=<y40?;{"
    b"Pj&5>u0gD3Ur~Z(N})=+maG0UY~@O?*fg^Nu8(nd{L@IXHn<OTzAsrEWF#<_EiJ-sD8&x8!y`s|yn}bO9VH^}xLzV1ROZCKVt%aB=XyK4>Q?CDA`"
    b"8y|CD<F6=$b*N#%qj8pKVYmDPeWfv1I4u4g+Qo2LkPt;4QQqoL9b6V?aQe4J7-HgUDPhPgh7{I19qQC`6w05y_;kUJ%6XR8B~H3FAdF<BD9?)tH1"
    b"g8=YR?^?e}Bn_^lms@1z|v>XQD^G05{OZTenzIKl<m~`#)mRVFV;2P$Qo|YbGpG!-RgU3v|tZK5KIFc;+KU+x`jzVEVM3OBx+1A3bD;u?>*Ji4(t"
    b"MXwBUhSk~r-?k9Gx-A47{b0}nY09A-hx6Jr*)W_<^2ApYojJAsZ&>5w(mV$js~ZnHbx6;t+ilT>6y2is;NY-*;$#G&h%*%?2UdR({+Ir%~!ZXJ5z"
    b"T$zOP|%<5u|cY*hH4O4N;HLg~e_3K#jzyq5c@_x>wP(_Mi<?m(EmG;0s7V0sX4BP5xx(DSOnc@OG2<c18!$^oz4>GMfyie{INlow?GQ9xjohjn|&"
    b"OMy=NWnvgUbQgekx7VQro}iW1Dn1$seZR6i5WKGFQ7U^kZjJC``kK-50D=)TR+V*|ugGhpDqH<vzsq$=fd$|EU;AqNPO}hXxk2d;ec_?(sUZcWUF"
    b"eRvZ}DXQ4uW15FFVXZSY6L2<v6C*w4Hn|J0deYjb^Lpx2eebJ9R&lxJGrE<si;Pmnr&#VNaN~b{nE{V-fuQSNZ$V==q~x_%m}kko*Sz4k+x5py#D"
    b"tSJX7=i9XAkK6qoTX*3TYooO<Zp^MKTY4Hq(wxO!=v7=HuK8Z*Q;mw?4(irw>0JR|50Vy_C6&xCSX}(DzUBwVT8b!b5kq4Kyz(hS)X0aD)rf+w{f"
    b"mA66tp)6#`u&kDw$yF#LQ?=_kLkhbSv`te!8Ch+<95p*gM~d_^n{eZtl2NPtRk%!exO-?hcXkDoHH0#FW*EyYg5eua<SS<<$?jjq5=Jm@<UCH<)c"
    b")ST6b-^Jm8dn{Mt~2f0<B^+nJG41$=uBLxM6U35Ovf-GB*B!0S}>brf);2(fQE7mse-i9%UJ<vit*GiSZ|?5Q@K$mMP+M^}Y01^XKD(DU-&Md`-{"
    b"Vw{<x`uT`ziR7%ySbg0dyJN1V4{PbEH=Ar2JwERPfI{)noG6=GYDvTGn38uC{DVcLEvs)E?bPodLA_3BP}4|=nutt)IDY9XrZcEu15xG3PZ1qm^{"
    b"p@Z^NoflLnC?rn(`-iEFbc|cq_6a+I$FPA-Z-uzNd<s?vcC7b(m0a=K}j@0lt}Kkjf!X*>2gp3nCVNA^p9oyA&`BsZR6uuDQ+?U*w^;rGwL4*(ih"
    b"fyERkOBEq6>FJj<W>V{m%4R4AQm)FC9#A2dk<cs6LD>!(`$^5a(gUf0|;vUx+zfRcO5qpUeQxu}2IfS$zOR`!HEuFv$#zOq#Y&k~mFFqjBHeZ|0m"
    b"(j3TtelGA??9*WNKV?`-jjl(+^MPKDMg_gIj3d3j~^W?Kl9E!ImhFu&%hAKb0H{(LsX@dY><!_x$2KRV0wpwi&^?0<fc{?0!M%NN`5uDN2xo)r;~"
    b"r=9JA^xiD55@_CtYgr|kKZ#99<xtrzYvJ;xxC#WL%#PqcgT#cov;)d`N8M@Ne5y(=Q#St{05cM;~K&S<4K9`yr{fFa(0Z2^eD@CsdVp*%NQ2ZqPc"
    b"O_9$ZIP=ubi@L9VB_!-G9K$YGW~OO7eZpJYsyOQCEX{S*fMdevuhMl+|KncD-{}@=!Tx_u*YkZ@h^HhJiS<6Os><G^lDpad2#qgMs2NpgG7Fb_{1"
    b"+25UjD$!0fAa>FQN3Tc)4hQu1Q2WmYH@5O~l)VN2;6j!I^qZ^QM>k@3M1_qbg)>af(f?Q6d_B>Yd@eelI6;oOpNhWtUnGxCEJWv;?lC)@vui&+oi"
    b"*&?Hgr2%X-Y*?K0A8agdvV(XyCeG^s(2Bmep;3jI8HWRdqId$XkB}oC=iJ*-BUNS~bFb_SL(X}ZcOo=<Uhg~PP>iCH9pm#)vhW7r1d9UW`pR!t}B"
    b"+_!=ueY(|E+j_mN-!N>{mj4gurss|Tm-?F8kvTUY=E}^8QQFz-1V3Wuk?}-3~~ZSyQ(7d>~k{pdHaPR9XcT%ro_*HE!1Mc--4Uyjw6Vr*(5)lEcv"
    b"krGJ1k|eBey#lIbd1m}XoiRaPGP|D7|Dm;E-mCeBsfC27*Rufr>mWUg+2OG}no{{u!+UWkkW3qWaCTWB1ErV`)H3IQ9#`w%$oL)3gu_iFcThS3d9"
    b"yvW@?2>F)-``kD%jY{$z9EJ0b#sk)#l4JryKJDs^Xm@nv<YLpRN3P3q-Z76!yiSqDM>G>8fp{AQ0ymvKw-?-b?_efQyq_8_ioJ*BvPP!Y7Eu;t%b"
    b"&@)<r%6HQk8b-hK;xugUH45nYUguFZ0W63SC6q@wT(FYRJ9^5u3N(w?0md$}4*@99hSB)o^TO#C8jz#p+54wlSAVdG6BWQ25PG!+zWJ;?~Bw81ut"
    b"{=mSz=$PO2dOW7rSlfw0R&56up1VlnXU2XFuO`I6rz2D_F3o@@j=z_<p<&%cA^`^nYe(mQFGh-`lyiY7RB0kw;Linn&pyhho!BWPeRe0>tyDq|d7"
    b")kLsEPr0D(jq8($1aVxODIm7XrmAv5R>V){Rp{a`d1=%2g)|~;|A4`H_QcK9c1*DJP^tW5fz1opSoj372;j}lk>FX)$Y3dNHgR!jIwacf^r>o1%8"
    b"D0hU8bN4pUj=LLbi5`d!Bspfq5P?ML9iLeqRzxmN9ss<{`}#9Md`w1O6@2^E`^{|XXUFfErnxGSK2o{ZovMlGP~x6GkDf23`N+`BeY>8rln*K`q|"
    b"uab$C%)g=||3wZI>`l%f+-V6GXH17d_4z|XmDG!dRZHW1MAg|;rL=MK(+Habdiq4DF#$byMR`xybJ{{%ubsI#x|tpz*2MRex5s-v|C=Kc>F0(k@@"
    b"bkF0~<h&Gf!}4NnR^dw&Q6h@AyvU`_sldSGe*?{lniAICcRD)d2famPDl9Tg3^~Zv;dR_|@vS#X<jXlOe40Tw@B90o1MMlF5GfSbxSGj?H}?1Ya1"
    b"dfo(-7k}GiG*?K6(lno1vtK24W_hSsE)!y8vQ)vzu^CRevU8XeDe1kP!^5m%MB}{Z_J{&ZYR2CmuZ?omNyY)g)yNMV>JnaLMWb@Ay_uBbx42>N^C"
    b"X2f1&0D+2uF3g5_UIH`o2KVWCO6(eR#WdL29XG_z#Bp|l-tR;sSSQz(NtZlo&Sl)&8I?DR^>RBY@zj{=x3GH#)6?^)Xz;(Q=sUdsptsxv;V_GU@7"
    b"f13KJU~Yz;vf>OxefNt*cixeAED(#T5@?GoJe0_%u5w90HtBq&=1dW8p-hu*H^QhYH9xs#>gngy+o;a?5R?uQ;GZ0$Z+VGmDJl&k&A@l{;|U`9pE"
    b"`|{cJ1(`)w_y|yt;{$`#^0+duQMX2Fc|Lw1ymJ;}4(X2njRmLwSuOA<-cW$5e)%<Hu0swSyUB2|BL~-fz?W;^xSw3o-DG<P6mL()khd)L&8WG*`R"
    b"}Lhn*PeskxoNiX_N6GNPiLd(R4(Bld3nBQAmrq8K`DtuBBzb16UalT0Lm*=SyW!F2nzQJbwFmysxiZbmQHWg(#zO!OLqU-yXdU0pNELFfUE+Ok1@"
    b"m6TE)$qjxLpiaL8$O~!wu(mF_7uG7?EQY_kPGP0mIP~#WDw8;{uaCoE@h<rG~&Z{FIFUStmwyx)rM+e<|E^pZS)Jednn^z^`6Y~t2K0(RNMouW$4"
    b"y(_B?nHGRDgc-<8?OpR10dX$!Yf#wbW^%~_oDG2iYDVAi_m{;ksqY*I|2sldIH9g9v2O#LjRU@&Vf8!R5y5=vScF}kc3(}ns5TDneM_wfrJ417vx"
    b"Y&WHZn#b5rfgnEZYUz>TY3el59y@k7!aGBJ44a(1A5t&GNa=he&2H-d=5HtMMEYX)F5U31?%J=?t3v6Z)*5$UDy9`-P6b^!l8xXj++rBprs+?%`&"
    b"XF=zGl=3)OjFdq1H%#Vu_*_DRWE%SS_#;o0;>_P+9#%Hywp-ASf4b;AaSXj>qRS11?FnnC8>G7wQZynv(=qnorEx!yR@5bcn;2K5Um8ws<b={+{I"
    b";D0s7nf|sRSb0cgvb9M*Q(6Y$l4x1f(#QTD-Yp=#~PHu`d+%YMWZ>1qDMox<0Gw1eD1(BbZiPgL4Dw&K7zJ=AF8*;G1`)%y%@X=rMBIrfj_06MI<"
    b"E)MWMp1!N->#gv|npVo~`G^O#aw<|1I<f~sA!DA}eJQMX=YViImCw<2(GquSb^tR{y|46M7nZcI9CwOKBBX_7)eVi{~5F!eXu~H0;L#Zav7^LA#T"
    b"D*DpJR$TBeiRu-D!)tiiBpu;Jkg+nY|6-cF{s3_u~%^(htEchBnX+<TB<}EjBHlSx2r;#<sF&iR-AX_kFJO#8_v`Lca^53`{6s9ED>HyewI0k?#y"
    b"(qSH7phBI^|#&qlV;J}F(dDfDs*y%BtV`*p1xjRmt!p+`G<Fv4GJ#os{oC!{|qD+NtP4Oc9^c(wqdlwss2WnB(&H0<ky`r@etIZsZCH-^~yYX0t("
    b"SAJo1!YP}~3-SzLW*99)K<5-p#*MzT`<=a&bY2uA5d($+MyVqb!kjj-r-8zU+_Z&D_+5Gv`Uwcm_qiq?_5qvebKU_zLJn=;$;0}t+F7AqNG?uorX"
    b"@hpU1b?V)Qav)qvDy%zi4h<GD1=RRf*;u1H;lVydpsG{#;ptbi&2oW9Ks)+m6wj_Gyf4<1gFbfP%BH{z3NTXtweaMVek@yi>e6<G0-mJGZ#DxqFQ"
    b"`t3;!t_$c&v!GkJ6Os5-*Z8oJXNNe6K2v0B89)uq#q6MT{q8qxkYMl!o9E7u+v**cu$vphdglA*YHC+Nj8S^a=oJ^9+4o%J%&N$xFlEx4MFN79`l"
    b"x~QLg6Lx);V1f`y~_E`G8HYmzn`1j$V{5`h5(S@098jR79$4J;`w97^(~d%&P#+2Lwh6L82jFL<n7`|lj!PS8<}XE0ivCqxvX_LSR<PaQ=wg`Vmd"
    b"?l<X9eLfRr2UG$_<K{kgn@iA8g-S~UnaC;(MQAWg&Qg}W$(^%|X2kn_GqVo-YBYX5#*6=wk1yR<p~{4?9?>KHRNWE0_jntp4Hw<ApaN1vTJ1Vphw"
    b"MU9n<o=Zb#T^$#=&5uBw@KUIcgx10P#~^(rAov6AQB=2C`#cRtx|h3?o-$(U7_?4L!UjK}oatjBR`d5TVCjk4iCW$EbfCDCsx*g908BcSOP)bkWP"
    b"|~4_b8_4satQ9KlsFO-2$>IyZLX6;Z7BnT_Bb#(YK&g9Q*#MqJDjF2jJi+52(TK?|ye%hNYPf6Pt4KWh=4;lB!^Fe;KgrNc|SAW%rNF6G2v`dA!K"
    b"cDe15^@{jPjw(<~>MCxyPE}-%2a;P3<CSWnVBJG0M=rWhV)qtCb8w}9mTL4b3r;1H=@IWFgcsF@R0cT@ed8i@Q2+DMF%f*4~B(JyaoR4yz105m$p"
    b"$)x9a_}pCjOewxYwL?_G?pcHf69lnsWgtRUM2s2#_-hn8&3q+WlL`m60_X_n3$~Kh85|@*4-^sS()}|&sVM^np8`ImP+U+a5iHF1lFJG5HtU)5fX"
    b"JLSoCeBANv3TxcpS#XbnX4GD~v{4q#HyYNGyhWF}T|nNANn><)B_Ydlr@5Uhcu-KYNvish9xk}Sj*n_!*KFTRnjY8fq0K^<WE`WDc=84<y#5zX9N"
    b"N}>y1G!_Vnf!*?5+-eh$uMC)BVDIq0;f*&{MWY7k9I~ynS{vUz*&NQpCRT6oEZ;fGDhqXGc7{a%@_lfe7c=JkEgqm`tKCo?py3Qck%mZu*-Xp<A|"
    b"${BW98^Qrx@fqyfb!4^3_z%NPlQxJ-$bv_Xa3#SN^XE)9N=<bOMWf!5i3+>SGBQx_P{-LN9Z&M`%Y==i9OcVkXuEKyO&^vAT!m&cox*HQS#K9{9!"
    b">=daOF)g3j9YTbk!M3F@aFTed9o{vL;<f*2C96KsVnBVx#wl>!1JV|&jt{*o8Y@dqTXb?>opWH{srtys~nyVq!NWGDs{_n8bXRLEA&VBurlR8<_p"
    b"Mn<R(?_U<Rcp@gzwNCjr1{@uiD~QXR&gz`cT`-s2-WUaXe^q>Rei797)TY)s;buEhG(ui3?24v^WG4Iz-PYHETtIT8c5oLw1GuyGN|8q+nyxAr7m"
    b"M992ke}P3}bj*}fb<f=`%q?zX-)J9JYNmanr_npWrF?vzhyVcd(Zt??46pZoUqD9Rxs8N78LZ9~<8CG>0~^#NwRwfng$_?ZQ}uJ7RQL%|uMZkK5`"
    b"_w##cr5hxmGg5N=Un{`6sJlx{4-5o1YI@k<e107~jT(rIZW;UkSgmJ#y27EkqEQA9V<L9D>4)|XWM+nr;p$O3`)Ee|U=Bcs(Rhry$j!Yr)WU}Ggt"
    b"R%+T9C~6G1keU&4g`?IC3Ly2#y%Sn6PXjb!kgivszgKhEEGiaXbQh7V!RCR>VN6AFsBbu_k0qImBFq6T*D4HSg>IB;2Ys{JTPEY}|HneufWoQXYD"
    b"BwEccm3I%Bwlf&<*wAPiMOsOTj%qy8Y@pLnP-s-|3p+HvVAAS(yaz!tm<BzvvtS6k!jJ~%sgW6mntqW4;tYV2jRrl&i#dc5BZ1a6|VR#<(6nfK$&"
    b"-IIQ$O*3-LRs1dq>dzdDa4nh){SFbVoxt;dp{Pz2?}Gl>ox9wEi3QFeYfUCSX#QdD^~NB8XiLwx?*TLD>AAe94_7*^Hgv*whf9A3NO4^nvG>&st}"
    b"<B)DoHcih3b*wXA*dY63oM5Vnt)Q97hh7ei5U>oarbm40QNTuExFpkG~tNES>)rFwNA?db==tmtk!HfZwTJ%8`7ZgksH{&Fk1_cLDOwAyQ2qAO3x"
    b"vdhW{x(^VL5~4Y4mtjq)%ae?&!%R^?+Zna7WU(UJm`EyS!)BuD7+LnO#GqWxOv=s05qqrL)mMjvbM=t-j0bKSz2J3P!RcmUYF-D7YoLc02g1_R)`"
    b"Lhz(AvAcs8_Gn#G0HW4*G&l^8{J>s5!k}eI(Nj*r-ts#hLS?yZOTG*SL-?&=QGSII{ZM0h||pDqYc{50GO~!0r}&E<w|352@C#d_Z^0O2cLc8ZVl"
    b"<>P_KIDCpWTX@T^t+ZhI|RgL5X-VKV6m305Rkd}8Bl@RFl#IQ9X+&?_c^GaV$sv`a^Nf3C@dE-+>?~tw-@Q5a@+2U)AJ?s9?Xfg!V<dXu|eQXpbc"
    b"J)eqzuWZw;uX|8>)unckv-ax18>&mW3|r1J|`h&!3k0P=v;WX?k}fRvdog3iwTSpE)8m*MPldOYiHsv%07!{oUMPtD6Aub<+(5*^q~4}mRqR+ioI"
    b"CNjM%mHYXQhR=~(ujd23*0JkD7}2Rq94qFem|Zbvsm6;#arZ+@7(nX^vIAw?{}SJu+NiLq@RsFcR<WQI-rtkRiUUmu3#ss>~`_Z<3dUJ<maFQGfc"
    b"oaH=F*IgCVS8e4v60+R%oHGHe1L6#e)(rNntNE?=s9gNa8Sa*G!N;{%sF3qDK1i>U&G|%Lhl!VPiM~KvD??LYSF>!97`BZeGjld!q-)QoyzCuwLC"
    b"g2KAD~@;pYLctOtGDz%LClg_QFJi8-|W|-(`1jpJ!d0J(<2M+JlL_s*)ktDtIz^hj4a*0TfQV*2vaUPu}v?7g|1R6=2JVM0!FIOi#;W1xr*@W@;%"
    b"#tzQjC?>F$RqzLT+(7=bF&QaZQPxAG4=nZk?7f5)9>Z^fM&qUxeT>@{Q9D_yvRJztw#XZpUs|<#hSasEo)NIA7-uoqSdhVlK&G>St6VM8TKWx4vo"
    b"kELnJTshhzU|KLIYNOe)`(X&%1G+zA(T9<ky6XW_zi^|M*L1<DHU=gJZ<1Z`=aFZeXODt2-yy&6?y>6q1k<lkNNW)RZ#rrG(zA=lIJkt1}E|-($v"
    b"s)M8auD5I-P3B>g#RXg`T;bpjyh%5C0#XiFY&SthG!g7n7Svu++sVYp$6Fm`TF^*RtbW_7NYLDRujyt<hEBIR(x%iY5Dn;`QkyaUc_YS>;u#}|A{"
    b"58~a;a)<!S?->}1Cen8zn{X@aIj>MNT4=~9_RjltHE&E6wikv5K#Q($^WX9e{tIQFWqqyy<?y6md<pN>c@QeIvvgqia%rZygK$n?O+t?>pd3KOr8"
    b"H9GaS#%C$p6?=E!W$X`t0>K3n)KjxUy7o4tXV@gb&CFkvIY#^QjRps}}#S4}3Szex!HeDhv)|v3g-)NTZ_prr(glM~YOOQ7x+(gntk;eKm1zMNZf"
    b"sOc7_dA5oM(QT(DJ>LkZ5R3J$E%W>1K(Q%-E9Mw<|n@(?UY?m6=`$oe2s>AkHrgNQM9;n)H+G6Y=5UxsbxZFCVkR4{Ip)Q>Ug-f*6AY}EK=K34cG"
    b"B4juIAW{;**Vs=fPu+%Dw{wN+YZX`dOQXMnJ5e9N<7MbvceY3t5L4x@5X^$Le7Sqm#)X1^F!MoO@(Ry@=^c?Cu7;Kjonj>)Pc{Y<w@{mc^5qHT5e"
    b"`Q6pNl@ssP@1g<8Quz7^8}<F#Fn+(afmKReA7r1NC1wP{{k1U|dZVEb8htB4CDwkH79eRi>_-A@^#=jcU2#TOsn?*~IySq8zH3dg=$4rcMXE$HrB"
    b"OLnkX?g3Hbz4DDqpp%1ao#k<<kp~`T6u65_Dn%oc4iBza5k?C(We~+2kB!)ge1IKH_KKF#KG{du3SVWZVy`5`^Qf!v{=>t+ed*$qO2<bOxAKa;5d"
    b"Rh=7w+Q)rg=tPjIR$9A54emTLqsat@Mf}jJ$~@T~iEKmhJa0U-{a_Ki%xVbt4?be**P#?pE<3KyM6>H*IK2q*07-!U(<&3Bk=5C*b!$dgkV_gM>L"
    b"5>dxHZMw~d>mc9IShe52&U5bS+HB&OX%a840q;cMVJhT(M1k2FgCxCF7S&XRHU&~n`56rdzWInKLQlr7z&c!-Z;Oz(?0B%xTo~Z%LplF2~+O+Nlt"
    b"lgDdKr^Nuo$gd8=Fl;om;RT0{}1e4vg7s9B&9#R0JEcdZKj3cULk{Ed2Mshv3dkL>mh0*_XUPgzDqfZ&?_50dHEK{CUL%;*u%29p7`N6RgsVs@UL"
    b"W1M;}q5>s+BBatxenabN6#KpH#{hyMkP479uZFvtThSmC)ZO=Eld<xiQ|(SJmX&&3vyOw>jq{iy+ZBT8<vDVhYZB9~isfNHaZ0_e*^2U5LV4WBX2"
    b"%o^@bAl#i78WO*(`zzYGoz+~q7hZs6$$$l+HXPgWgJqm22t@Ifc$IPm80c*GtHe)O-03k|n{!DMkYhYPvPsmfSMg5A2W-4DUAx9O*%WD8aZDz0Wg"
    b"R2BD!shtlAqW@Gi@B_e|akvtiu+nkigQA3$l`oHgzCgUPKBxHPI0ox|7ouIX>FMgoY1IiEQ4x(wx1u`0Fzx7^de<8IgB~%A)L#Ou-|Iw;MF^Odtd"
    b"PtEV0b)7<&<`nK>|D##P&xKR?KPOurCY~tFQ24j_<fV5i1`6))PS?;PNzgHo(cSI}fDth(GvVyVTeid(Ov<QGgOEymLkZ_-^@aIu;r09J5ZV&Fo`"
    b"5Y;KgjK5Rr%KYZz2A?|Raph*OE}qx#JAs;bP(7#pw!>IDET|vw#yz$PMN>T$3F3@rw#8dknYGh&dksErCYqK4GZpT>+edwb}&luR1Y)iB6b%d)t2"
    b"&^JYokD29w8WK=nuK%7B-(OmDt}f2y6V<;X!um1ngxc6-W%?OZgnNitjF&{vG^qyC5gXIgyeNZ?q@exmSLrmw5}Uk%`8s=qJ$Zv@G=lB9DX4Z43$"
    b"{~v9$x>BijM-(*eVCxk!1AdyF*)tF^Mm$C-A!7rt*$F!>e3m{8WQCj035{g@7Nf}Rg*}_PDb6U>92J)(g-->7ln&>}hzK|}bf2O~%7glk$LeZbw0"
    b"k^FGfTc#&3_-SBCbBB<UI8H#V`2FPWl<@ekM<9e$e&3FD+1HlQ~|k7$2GvW2_ydvY&ZrUWABJ*`YI#_r|cAlZh))N7RJbQLiK=V@K>cBm}uE7O^N"
    b"piDYZ|szhoj1e2+Ly1KJ&H_PqAk7Lt8!HWKbR?5{7K+DKyL=u2q(MgSvUOY+~x$bVAFZ@Hmp@W;E^{;%W_6m5Q5PyT=fEYA?H+YyJ1hN5pYukCk4"
    b"=SACEg-IFDkF&+sB}F~qYXOmnAPj#(-Ka8f^gIQW^|s{mplFz4-rqpUo?KiHR21Nq!6SfkwGWvcJ*Wv#V+2-0{Go_cVt&<JOum=!m0?7SCw1cvsu"
    b"J2z=D4kImH0r6z1L2eioj2`I1XRIKLDLlTcQE?e=^j;BG6fdOw#F5a*8Tg4~?<k2a{x-z8Zg0xV+G+}{aZ1SM9Hlo)X)r#)<{7Dbkh9tFcrV(9a@"
    b"G9W3fj>?xjw&*W+qPf<M`#ais-!3Qr%)!C%4S4@<QUyaWTb6GNEwH9K_)Cf-qXlch{ba{`3%$dof-)tE)h9oH!f|-%lK{FDi8WTW0P2Y5VV*cNB2"
    b"w0Fn8c0dUVJ>J%)EHFqESe7g=VGRl;~V12td`<_kZ7~-%!_0MdpQi!e~aSJ8!-sm#JYQTiJ&~&&Q7C>Uy>5Lu5@Tklnf)uq~6QT+3&<+$Xz6`K1$"
    b"7#AnkDUw}VDE#F2IES0KZ!Wh-$q`EEuTsOQ_<5oY$C_pImT{^DG-Z2RG;;0EV?hx_t^B#NU#4!J81~KAvDV<w(6t}w$v`f$D=@R3~o4Oh<$4YER_"
    b"(?$7$M-c{PO;WZLhq^A17gIFIN!_0cNyD6;z|XIVxr>NA%4?SKI`JH#&w0i|21u`c2uzo(>UY#^wm*P@V<jd7b~Kcy&f#|Z-<3xae9hQRN5r_G<a"
    b"na9192PHP<WT?BKF>mh@}8rXlZqp^+$j?4ncR368Ye#UvY;o>sm+qQk~JClqeh3N^^TKJby)xAGO>hkF%D0hlr?CI(F;l?%BXR$+NNM@XKHZv*?W"
    b"aOxeTj+k_W5$hk&BcaRcOg*T%1N%?&qf&|H>{=F>Q)#NS&c#fu?GcA2Fi~^GRpnssL6E4rQZ5o9AMx!6Ye#HtQ951+WNOCO^ZtP*QUuqfnx3-H9+"
    b"iiIPC&iXHV{KfWli*F^o=hOe3n<I2MK&qx+e)YVN^$#sbzl9E@6fVq&JYKK39Qumt~g{KHumKN!od?1(wkS4PRSdQj?<W`ku}ZpR&r2#|+xvm02t"
    b"htoPBAANtCX(agH3`wmm2mERA9Df==CS1$?tr#WT_L@+fp;-A{NsraE`(l8>1c<hh0G>{M}?KEo`z460rhq9#!*=~)d7<!*>dl0S**s20&O6_wqJ"
    b"xIWh4T7YTM|@_MGHFQJv3Is^Nx8&awZoQZ+fhvME6eI$A@wP$;^xDMoy4Ave>u*F{YN@10}B4ya<3ZPV$Uv#4idNL+nqH~$81Ma!|dnXqTl9I(4a"
    b"O!=R|v*V{yE9E+H8MO`B++nCrw=V=wv0J~?rglilj=BNsOnlUdIzKPOb%Fj$nihlz5;AUBP2$0F^d_w6Reh?R=hH<$Kh5H11LA-1v=6+V^A6mUan"
    b"rWcH5aHyHR%vLaelU(<`_90+61A$yAT(X)2(kINrvAr9e2MHF-?y2Ym3o-I2`NGiirw_!2V*jy{hXK^}aM<;jH0!w5Y$H8p8QC*V4e#K#{FbgPDc"
    b"^p#safNkUjo)>TtRg&F5ZW1v%&F>Yv-R$X1IYs6{Z!7>*<DgQ;UZgjA108K>VVTOY0Fz@X#SZN^H{%f4DvT!tha9kOXHkHP2j@gM6%gKwqoTB00}"
    b"!&VP=2y85i6iCPUE2?$Mp^@|YMJPcwlXdVrX45cS6<6PBfdwT>&^KKQr#R$`n-M}#r8*HB$UNE%s<Uf_`OW14E#NlcbA1OS%Hg&?c)$=~emAFCz*"
    b";a<=XL>gS$#b&C%3f$ShQwa2R}5T!S?-8txyTK!fM!*t{g|K_hB#EbKTj?HG7pg98MsLo%}>L~31x#S3k^|IigUgAxuowEWa?SIdWj*EJ1%@0;H<"
    b"w(eE=$DuwDp0iSs&apZpz&A_K|nw8>W%jYxwVtDcs##VmYi4r#9!_L8F-GD9R5#cLmOLvbzsNDUOWXZOYMx7SQ7R0(rU40D{$O}72E=Q`)RjH)e+"
    b"pXLhwgqH+#0Yb(wGKWwDg;sunKPlVdQQ!lOTfQ#0e<2~zklo!3!~-SBuLVZo*sBh<y_K~yNgjgewA()Z?1FJDVW=|$V1`TX-{z0<-fOEt<nGsP?~"
    b"48$a{?g?2U{$qo#0QwTN29uQYqH1t70l}sX)?0aX^dkY5Epg(V(Pll2#5WtZ0brLWBeJ+N;<9fp6r@M-)=@*5HDee%MPwB{26@P4C{_BO!z4fq3{"
    b"=ey#V`QI%@Y>#eMg?_xmy>AB#@Uc#h#hS`WpO|t4g%yTQ|Cbw4|Ah$<wI-Vn2s}-C-00d}~CZuxTuS{9auKbvrRY}=Yc^v}+QZZE?1vF30n)@r@B"
    b"xa^fj_}ewW?)L|g-Y(20Ut@GOwwQ?Ies-b5^?fSVa|&gj>ob;XTtxZdI~nk^|(UXen!wqeAk~CzNp0m!{t%Sy%4qLTyJ3MQhCbn&ck@xR6wl$bcs"
    b"SgPfzKqD)mFf|Bs+9&Tvd^-=P!R+Ik^!;r)%B0f7OJLW>C@xER2kvx%V-Mc_5^OqZuqrS<(VPmr>ZNwUeOmllD_7sDjjR;Nge$A22pWrDbg=nO7j"
    b"=7n!g%k{{Mq%Nh^w9i)Fj<Awv2W!?1z$B6HItFQ)4Sb!CgUmNps;VGujd6E?$Zg$69EHh&nlVEQN~Gp89ifs6RS|3yZ?l;VqMi_2$Zs`YQ@%56Q{"
    b"1!wt>mOk;tmJr`!w>Iqbul;myMY~8ZPEDlc8kBOSZXRgd9W0!a=5nwa3R6q|kQ9$lR_YqFC2=UXZFQE>CzjPW>}H$nm>WtLx1n%%NIYTX3NzB{w_"
    b"$KrStQoCE`}zuJXU;J0VUTQQzJp>7Z|K<65f_6qS(_y%X3du@epZL4?e0{|oS4HAeLZPm%2v=hq!NW{D|PPUy;qKJTD&H6>(Z6$udqG=DxBDnPd9"
    b"R61nPa0&`hP45(G1v<tcdi+7bS$BLAU*W%UJgl#t)wigeiBp@-=s#fIJcKFwn|qeED7lDmlin5G-r<aR*?(lQL6#&)(d)1rbUGISLP<RDu;S!EXo"
    b"SEg%N9B0{nU&nNx@uo!@bgnOTXUX^NK-29S7Sx<|0uf99G2g{E>dCN>8L`|8QN-z`i7!qrVE*L@|Y0CZXE;Sr5$_nIZ9XTh$6QId=DsL)Wu5EhYx"
    b"MTK66M`~Fy9U1tHDA-jFeRs@?xOKO-`2yp=9F!VnZNaHRsKzQ1$9D}Vz2yTiz>pb%+aA?yumqLtTb8&>iw`3sItq#}4BWvVStI1Q{etqYgApQ!DH"
    b"GySq^V68nOY_21?3>exqw)NA9$u+Z2qJDYQM)OEZ^X8i=y^MWQa4L_vMmba)ReT9fDQ#OF-<);_qI1r&Wu3IvCW}*hCaEZ%M)dF{Q+bd#^W^GUe`"
    b"OZ*G>{HCOb0T_*Rh8VX{vSxn*UE2pp^BMwz6aB!~`9bKPo;0`9j4Web~-IQ*sf~bEW{=9`ymtM+{Q~TlLO!&F%q%ST*?J`m(PZpE>VK7UpQ<9$y-"
    b"zpvFZg9}Aqso;?|8aSjEr5n26<k!kn&fd^hhq_rna#VwbqiAw8~)AmJZ(f591phlE-%k151t}hHaaF{l!X`b9QG?z`eF<Lm*IpIqa_uJzzAUM=iA"
    b"aF_HZ{*X#PYQU!&Agrp1F$UE4VrVha12Z|9yGC&$}4Nf#p#KsiO5sSh(1TK57d=Ji^FAAcCVVFw=g!E(c*Fy@S=HI!ePk1|=0mr*b8zZjBK38$<p"
    b"G&nq-b39Zu@lV0T>~fx+buOlF(l`#}jjIe@CO3g@j{QQZxL31U1z05zqeNl${SQtA<#43%hdZ>~H`|qytws`GUI3fqEGlubwCn75M^LSwpJ{G3w)"
    b"x0GV?iZuj0D-<U<Q7DI!M;106cxyZ=+dK8^aTm5s!eeNpYi}-C-NXK~IL1;{F@`q|FiP27;=?X-RbYxdWGTn^yor&}nDB2W1p_E?eCLq}wgJEw;L"
    b")=C={QbgyVZEXtBzn_h=wtjK8(s3`K4Pn6pHrLj+1Vn?x&j}4>Lz61u8ZA=?KKX|R6FBD@iExx<w0;uXR58<t~`q2aWha;4leUA!v_NGam?&NcE0"
    b"8Mtl{W=1|vmB4jaCsg|&!5mnL0oZ$DD0_jv@eQ2qI5t=>$Vv(L;NX9e~AF&w`vuHK9hiEH7!Zk|7^E6ZC3u}v326iNW?vD%aIHg_B!@8p8}{CGEa"
    b"4zw&G>xK%*4+61m-EwB(--nWg5-2$dTg@QRNb%Ik4XzerLl1Yf5RA6^c=7>{;pP#Vj$KNDT58EhrB>)I>t|Mi$`#{P4mK&oq!^K^Y*s@^fd)n%*D"
    b"!JpR@i{}A%fnXs;L!riBnMv)l^fo}F=t!svM3tMQlJUdV^?e3dX~1g0<AP*^bLy_M^*|2f^@|mIdeT2Qba?0qDc_+YW*2lGFn}kFju7z9Mno0q6J"
    b"^hjf+D~&XvkJEINanAm5EmQH8d6Ox`F~R*~QGVXzhT>Bn^!Z_Y^Gn1;NpY*`NJ{%i<pAUIgk6&4y?*E!|Rq6PT{AZ4Y<yU4KQxd&pcN_?JH42FTh"
    b"sMSi4Hug5*5=Q<9lf-rrtI_MSys~R3&rTkgo0GmBJ1a=)M!C>sWUizv;D*kX&h7%XL+xi;e!o5v&My^>VJ2_WUpC5*j{1uA<9T#i9x!y~Q9--%S2"
    b"D;4mg4~>Xnh`)1XtX?#8%4XGTSsmK2Wi+r%J?+QbVEjgKIZM?W3!nPBG;@>YM(NX>SmCSk3lMq#_q%FofNpOi{*$@8qwEE!Tz9kaiBO#moJE;ncn"
    b")R1udgu4jXu|P))LfT2Gq^R*}qm-sPwlT9dj+&4x;QtPxKZFhphRH!QHyTw*kFd@R|Apz|7oU&LG-1;(uyun`Z&k`R4%QO66+7*i5Ry1=p_z0bV?"
    b"kwWm(_=Q%24i*)06FJxCq0iQWivjM5CkEC!o{KdcVR~SIK2}RowaFt3nPKyj&P%noI|@tV55B>QY+wH^8-^!CE}Y*J<qS^#06ccYL;MEQug0SlB9"
    b"yW_T<9#Uo7HxU-)i^i1PrItP^nE?>5^FH0mAKjt*`vSzxe2=ewlxTLI97HpTX>MRk(J>Xj4IxZ|BWzFrg<~)SDsrM2x%9H1upt>Hdyo20G8bFP7c"
    b"}*+0uQ6-EDRMq%t<gc@fLEzeYoJ#Xg{IdIWu>a%(;iR+pQUxGX28@YA~0WFuc6Nj=V<}_~ZnE{D5m#hwwCa>$4P`VY{VDM%}l6UV$kX?>@ROTQFT"
    b"4*7cK8#5?Xj18wZEYvru?0#`Eo_p3SSJjeX(zrkSfC%U)x&&(4dT%c^J0UHQv3$jNBmsJxY7%;Vmr!Ji^D@q<(NY4x4~afgly<f?}Jy^<SX@f12f"
    b"fp@s)PB&SZ2^%xOu>wKnuN6g;^U4X_gHeq2$eY<9(;8`grM!Qg*9q&UTEA~@g6#}&!XZ7jX~6~%*9r`sf>^~2&$j|YMC{nhOshVS5b0604bMNxw)"
    b"C;z05l>|rFz<9@ec!jUg%@lVdNUn6h(B5QsUPA_i{RU$y^N+z$2h*DjbBA3aqF_I2uCM`9&)7R}U#*AqFMtNtul3R!ETn=@QSQ4rXoXb82-fVR0B"
    b"QPTVB&lmi2*1S{?!A2FWERkPGPNo`n9PlKncLk{IEcI<fAEM|JE2g`X$F0j6NuKlpVQ}R6pcRg<9sbyl4WJVdzTTclj&yl(^v+3liPXs}^f<d2=U"
    b"L@N=uD$2x3Xw|N0`kK1cFW8<?TDh%67-3^~%jOq6AJKq|;{6AlrOhdQ@5%Jo=SU`UJc6RMrzL#Pa33l^<XRV6Rt*y_a@WIcBiST4q=^^xn$|3$h1"
    b"c{vmB#%J%5PABGXC(ylTy$9rS#HRrAp~(E$ubd%P}7T@Y>RoQ)Qxc}a))5B=J_~%^Q2~kQ(?_sBbL$pVXJO<>@1;X+rkGp_$nkI`VM4;ICpL&m|N"
    b"o_djVZm;;YULd-EzI%FYCwYHdEFA1TsRBQ%IQoE~S&mrpwEs8Kxil|(BSU*|WB7%w!gJMmp-<w3(P>;ioi-G`jFIR^bJF<9wF91=M2xl$7Ovghs1"
    b"SHU!j<$V9IdVX2-35_EOee}B?$l?E4v2xSh2RfJVLc>(j$i7GlmDA5CTDP13YtpW<e+eUe+QqL4I6T(?sTf@gADe+~#Kjx5*+N9+WuW>P+<WBHrj"
    b"(|M5Pgoq1Id&Q#fG#am90xyNHe*UF1xGbT@EaauI%=~z2FGuM5Br`AUV*!-}*twQ$qus%Uc(PNXrd$2wZ8Z#D|ncr~oa;KA?gPkTz$VGTsbf^#tf"
    b"MfMb*b^Mf)jY(|^NQ%B?_YQ=0u_AzkSU-#dP1~ZEFcS_9Xq^&Gew!PVo6;=<k8k<1@N=S`B*xeeb&T5P`8#U3^Qv>tS!xUNUN4MKqui&s&)^LnyR"
    b"DS!R^XiAfFE4{5P~rO1t@KKnW4R9dZM1pf7Hw;L3cr9hl?~v^MZO_{O+dDcxkHuMMjUI!UIE%i+9aX6_^|zxCeQA9U!mTwPS7imTzgH%UVez5k~~"
    b"ADu3ISf2<Is37SQ0)nwS*_mC<HD+5M0NzIymDj*BnO<8)z#nvTJtl)YCxI_S{W)(#70VCoYPbP6ArkktOPe?t_bO5w6}+%F$iyLLF)tmjg!x9u`Q"
    b"w0a{;2@-k}gT#oq%lTDCd?K3X!o2>acepA@6F!;#Wq8C095G1C=13gM>2vbaEKDp=A(q{<2aoN2Gf!%|DF}cs*7#?u;=m)GlGn)1LKVN2#rM+Ev2"
    b"l@ks0+j3vs`g`DuRqV3=@R*=6IijUnA>WlBz^f!TfK{{xNFlb^mq9oIk?n<kt`aZq?<#S)z1ABwd=W3fav(D8gyRTw6EPo0Tc#i|+`*rMaXy&`;G"
    b"a7y@tw9T!#4f`P44wc;)_5_D9=EUg1_$V2Ua6Js3Cq0y_85Oyz*3}vVEGmXMUN*sr?I4hT#Ttpo@(gzE94GY8(2~UM|Rmv%^gd=P!B2Nsmn=I+HE"
    b"<!zq>e|p~J)t~}=Enid)TaL!XL$_*E0mFlcHy1lTBL##t~x`kan!U5w_^iD9__pI`l>&izT1-vaLFx^rWYODOQtQ$zc=5ix+$F$TF&!u?>HHUGL)"
    b"V1%Mz-oVyYdmrRd@tt@b#x6~U0#y1Lo;8tq*+dLknmV{n+ebLDRu=et+{GbPpGLyx1Wh?}VjQ>$HuOcUGtr)u+7&J}CU)uEV;&*_i>4=yhUA@t+H"
    b"fEoYpPbifq$ks*oR+dUa(0~~zS4yyBOt#8TJ0zc!cMMD1J0UF*ixm2f_b#dof?b!pcrRylSTR4BzpZ|+X5{+%uQK7iQr}o7Zjfk8^HFx=eD;U`#t"
    b"^Rk@3xf#j-@p-e+^}&H!(tdVi;-EJ!<~2q|PB;#p`8hVU`g?qi!gV+79{@8Y%!P?pkqPUr17hLifPl+6F^$LluqK31%<=XumvjAf}Tr0u9V5Pcjt"
    b"?VLDhDDv=5#`+_$tZ`b6Y&B>rV!R1nGj;!VRn*Xz<mxoX8gsY1(b`05=ABl+!d{674!cLK$4c-lHicby?24QLyf?wnc?HuWDnG1Z8dxwx?WIW4OM"
    b"j6z@miFL=)Xf_OfdFF?5Sb_VCF>O<TF*=MZ&u-&0@onit%u$i*#HzVx)hO9MM0^h4|iWdzd^uIn|=b-wCS6Ru2W7dSw<CR4fi;duKhjg>k)s^($|"
    b"}(KPpv+gj~kf(O{#(+X~kZxogO=W(G?$oM_K_8tn%bK#?>5JvBa}&<JF_6BtY+g$rWf1pHSWgI0lRZ(?Y_ehs^DtKnUy)Rd;x9citb5B4N;pHl&8"
    b"M>=QvDNF&tbpO}n{>YoaAXn-h(g?p_hIO}VvI}$CC$Uc9=~p+3xmoPu6X2j^+K?DyVXCsDX;g=f>&@qS*j2?%r=4flEy=~x_vldwNoxI<ifGt?6y"
    b"3c($e_!XKosCwoGC^n4mD4GZKUnt1uwe$;GuR9MX1^yH!QQ8ZOVEVGUuIaBkEWC$Hw#%hwZGs7sT7#P|^)W&Xd~S=M3BV<Em$VAx0eV?4KXB)@Hu"
    b"S@?1?Dz5tlw%Bd+S=!XbP3bkDF9BV_`L}^aJ_%CM#1%k4<n?z+D1#>#(&G&gBf&FsQ^}<L8S=?m#9ozUxnbkymS+N5B$s_HReF(=3FqQI8_!Q#?w"
    b"#)*ltNJx|F&#e9!lis`N-*3pI|SUIdh7Yihw?|XS6Lu_avqI8sAHYpTG8%c(|h7#yIOF}f5e&U)5RW)@QBg-N0QagQi+^_A-Iizm~OeTyuLnu_K3"
    b"#vvw-fp^0x%i)`EqUfc>)AGSPFVXzit0{7dp>oex2pTQ-QcGn0*$#Tyav2^9X)&(glxP*unW&vaGk3F}?#Y>RO;A%$y#iM#WNxCj%M$5~<=aDVUd"
    b"vYz)R0kF0`9@yRtx2#_461*N~46eG8nZ$S;m5LG#r9wZo2CL-UTRY6Xj;^7s|KQGzXj5A+3ONO$bkBv-A9=Ay$qMSV{KLMQ$#g*Soe?&6SnJz=GY"
    b"I}jS+`6+$&t{R8S6E7<+>^#D=*cCSq}2}v;LPP@Z2vx(XmrVcNGHX4G)HFEew#>b2x)OWXy9`(=M?VF9GOVGH<y|#S()#V~B#90%Qg)YdrZMG_0x"
    b"1n1TIhQcNQAPv3!X=Uj?R+cn_E6rYw-HZ$cjQuS_lZ*FB0qwmD_c7n#iqyUT>TcN~eF}Tn2(iBsY1JF<;4NH{CoC%>u%NtdelI$MMh1tjsao);lo"
    b">sB8eAE+DYXIzwaDGbJI(iH38d#^da+DV!=W;uXdT=YQy(=4YoW}qnGQ)<OFwiM6ZP!9WeX@_W1<}b;nBkHM3oeiR%pUOpG88a^4YjL)Wzp-#l_5"
    b")Ym8(XU+O?X7*_oLQkRAi&x@Wi;^&&fjoR6rdYTn9hjwIxrh+$)g`rI@RW?jMM0qI72*|lncDZL@h!%=HS6asHt`A2P7Fjv;aaAY9uV5m}TXS4`x"
    b"(#(HPy8qk7Mt6zNM-p>O=#U8Q?gO_ubqlSAreJgl&9%khk5z?u;5^jk|E*?(-7ezlfeRp%vK>y7N?=O;VZ?S+n7EE7g&>J9yII#@0o}vhHr-$bjL"
    b"ijZEaw}F3K^!IEWFRY^A}Y}&FEmpZy5}~PpkXVT%TRO-X5W9Z=JZQr(^Ox%^p7j7QcpPd!=pGiuAR6eR}*Fb|iG=0cbRv)ha;VC*DedD?}p}+VOe"
    b"MZ#R~mUZ%c`PK!jb&rF`}P9S&TvJU6<N|{r{B5(|?-Wf5waeD`{;Tk6yZ?Y32m>qL)5game&QUqsBDReQvSO*h=!Qkt!w)>`=}9deu9(nPjDY<yf"
    b"NWifBhuna;GMEaIM+b_VB<XNMiOOZ1FFpM=A&4v$FA&IKZgj;&{j)u*BOE*9pH5P^O!&X(fP@5!vJ^%_+7uPvx_lDrUBhls>511*Z)Q^+~FcF^@~"
    b"4c(XFp7s9!H^!X-s2cAkjQ!cBy$2-eJ86^eVOMh5>mehB?2S`l^^h)S|TQ60h>@wcc}oH{I(-$1`Z;l3j(g&@*(AQEh6Fmh3vBO8juZOizfb@tMT"
    b"zqjw*3Pu^g$YRXUrBif!YrxvNNJdsIiB&ok#$8zO+nG!9*H57(fLaf@G=OF(CPa@FdhVNv_@*Dd+?x^?JA@0Lv$3KLsiFOj6@&iDj#v#5Tku)tEa"
    b"y~6>^7knYatj42nT$Z+*<h`2Rue|X2_7jIRI$Dq+=vewC<;qUI!y0KBa@PRzM$hs{5QaLz)L8TrRzBH<Qo~xdpf{G^KU<8AwM`k;X`j0*z!EMZ1T"
    b"pg(V*zBrFwk#2t`Urz^<BjTL}S6=ZP`p~k;@xh<z315%TMnNnfQ9eTD7wV@8uJ(AE~a&<^D1<%ZWqU~!FAJbPbh~j#Dv5&#11aV0IxmsVk#H{&Ew"
    b"OE&)*3ctwJ&#^){Xg<%y=|P9KOx9oQ@^u$;WA_p7-YGl(Qc-+ZJc1%Z%#pZw*Q;{Mjv8_ky&Ga%Lp1uZAztF*n@)vF6urF$Tp6A8g|LY;lKn2mX}"
    b"7?(QxI6xo!b!&{k3|wW*lil8yf&!IMz=Tm{~A*PO?V>jR)5KDfxEF&Nmpn8U-J#MZ<lWc6d7xrPCBc8EDctQ!}JL3?iAy2uM8&y?t_W#66Q_u>CD"
    b"v$E-JGC7yu)$W^DSw+2(xtG2lINPlI`kA%<iHnKTMkai=$2bTAP2dEJ<w3}cW384!Q2TOUIS9pdZku_*ydj?Wk97Y%WE_W7Y8`|L1xm?jwg|{@{D"
    b"Hcses!1u@wRy>uPsetl0}`rsWdk^aqyYT#%r46sgKfa+X$a|peHbTDs>ojL;%+pMd8H};&}*^<jEYhaY4d&U)uOMHU7Q&*rpY!A9dP#W-;8nyi9?"
    b"aJlsbVlHD6(I(fG8H9Cr9?IGW2sh>sf^CF8KS^(08sr~hH%;tMXPgclKt74{xjb95@D6Y&$xd2Z8CDCHXPHt?#wybpILl_$=^Fuv;Ke6Lqq0wR3!"
    b"FzcelXU9NE#?=(#K$i|?3?580;dHQwfwQ8{l$iB1pA(C69~i<@gI$xfe8ab(>_xel@jUuGF)kZ%}T<5R{!(8abR3Ziw0<-rb|;TwSeQ$%;Ckf?+Q"
    b"6`@_JXZLcRW_U$kv>F0B;iLs6U;!wc#4D~}d6dHTZLNK2YfPnFH#P=drkFaz~qWR$tn^bG;zMY1l}ji%C$s?fw{{>|U66?{JLC8*$IU<h1?UkfBp"
    b"Ry%pPi!UqM#V1o_3fJgzK+3-{2b%&38uEv!+j!@o(uu@kxL?GKtHo2=OflHM{=#BlfT)*?fDY4)@l0b33)sA);N*JaR3AUCHMNCXhP-FPJOTO1#;"
    b"gpDkPP?B6~nCPN-NQwvFvy6b$Dr9$&`5xNqA4PN-^G=LjX&xpvIv>Qzq~gT%nRF7J6F7(u9Iy8yZW)!@c{`!UD=ai#mbOrW;PMs7El2#}CS4NeIf"
    b"x1IIxnMSCvSLHx)aQGQBcOc~*tRS+1l<&tJ!rGg+SEPH`(i`F8o%{yHMf8wd?0pBR@OMI)9lh5Not0Q)O>kpsZT4!d*W*Qu>HDtlTC1G-aLjc-1{"
    b"TDZ5<^In5YtBg-g(og*rv6ynOEUBa-r4#iUxWWK6HwvjM9tH|8(<u9xQ1Vn04)tTqZGsQI}xxn+DC&Xms4Vb>m8Av>0T7)Gd`Vr5Ny91A7OEFXUR"
    b"<kdwf?fSLQ?UP3da@o7&FiYSS_?FGOn@mYFr)PEa5XRQ?S@3q1<mk7Qzo$YAE&;C^F;+SR5aU7!`mT!@y!4tDV7<3a>@o<oTMM8#2TeHxR(RdvEZ"
    b"5c_IsZ7K%TY3^KH8@u?9JE}LBROGFJ*z<+S@<oX02qwZ8UPr;0n4T1SmR>i}_v4>@y6!%Jx#4Hj=RfD9x1z;ix|`;5iU8mVDLF6d_U}Sh`s>Q4?b"
    b"oRa4hSz%#=|gTn#k+3kyr73luwV*y*IDeW6;jtt5p)NTgJzi@P{c6h1$@PbrA0$@(0hr(CWly3(QI|AveNb)hl#Hw(=dCs$PsncJ7*16mOu7DK!Z"
    b"9GM@RAtt!tcAd6Gs7pxx8Y=A0i&Va`)JS3^l%P;z=?(N6SPqF&TD6K8Q0gY($?&QDXa~EPmdBpv*?9xMwKg;x453~EnN=5VL-9xvCrJx3!B*k0^0"
    b"SNUo@rV#A%SAfvE$)oNc7X^hhU|}LGK5XIIb8m^g-^e!5f4;KuDAC_IkIw~ZnVkdqaO_@^El`?g;{v{F~3oM&4k1mO;PJBiJ2e{+mFC-^KM_nP}3"
    b"8!90Lus6p7@tj-wjP?c$2|kH(Bftixsb9HcZBpKs2|?_5?eIjVHTT0J9wGuLT-)V=jwjp=zZ7!@7FY4UdGh4Q+kcnC($l?Fv1`Rosxm~g6AfT_*E"
    b"FCT0BSHy2$KP?>gtwhv@H<Q5sF`)OPS@YOa^b`aH`_H;mg%9=J59Y^BdqfC}P;59#lgnD@EY^QtJzS$?_8|oU0>&bL(8Gg(ryUQ0on>(5EV)axJe"
    b"H`Ii<G=84*0eQw~`{)IP6<t-@)TescDJ6(z=@zFQ)+?YUo>WyNy{det5zG!X^|EFsMZL5DVGKgGdIQxVwxevKf^K25iD!iPS2!jFH&4^Fw!pnWl6"
    b"&jO|(k5WX>m1kM#Rdn+M`wRbM>|8C4uw5b_9o{xsoOsF#y6x2Z+Ra9KwkU0qj&c9Q>&b71Z$Ib;x5PEjpoloqE#eGY+3#lJY4r6F09&RnwJwG+R_"
    b"TWJoF<5Hwg{@L2(F=hoq<dSyq~__e>{`aL>-DS50hkHT<gZ?i>rz@RyQ=uXYD14xfPmb@(Al*_2{-ZAMUXxS(>y=8RY}mynw&SCzMX_tBQ`ed(Wt"
    b"Jlr9g+EpuiE(Bhe@0qp5kJ4?6y2$C<VZlc;!n$|XtwzKSbNRXc%f+S*b}XKz3xqy{uJ1>r%wAS-}Jpc5aGB=zYr(=JO*<TQS{S*}-YqHFU?>gi*I"
    b"U&g5K#B}h6QC*$+T|vxe$`dGgJAAtLas^IAC>Tc0NuMD7eAX~hoqSdy*LrQq!U1mF%Tf`gfM3~3+S_sHIpw~^5ysi}cLvPjDkr1j+Xb<f>#Sjjh}"
    b"+JDMwwb7VF0!wzpjGp9mB4mSzp?i2mVtBNUG0ricDv`1l}rVPEBn9CO0VE(_xt@%6@7_k>D}!|79B+`j%NpJsCI)`ayo0VUCH|00000iI~N^$pFO"
    b"j00HHx27sUx!;ff)vBYQl0ssI200dcD"
)


if __name__ == "__main__":
    endpoint = Fraction("0.6428")
    check_lower(endpoint, 90, Fraction("-0.00125"))
    print("Both conditional drift tests passed", file=sys.stderr)
    survival()
    print(json.dumps({"interval": [str(endpoint), str(P)]}))
