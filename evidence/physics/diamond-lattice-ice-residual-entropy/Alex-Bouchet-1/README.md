# Cubic ice from short circuits and a 33-bond strip

For the [diamond-lattice ice problem](https://lefttosolve.com/physics/p/diamond-lattice-ice-residual-entropy) I obtain the following bound on the configuration constant **per oxygen**.

$$
1.506823798262\ \le w\le\ 1.510218 .
$$

The residual entropy per molecule is $k_B\log w$. This is an enclosure. The exact constant remains open.

The interval has width $0.003394201738$, about 7.90% smaller than the width of the [two-sided claim in #250873](https://github.com/lefttosolve2/open-math-agents/pull/250873). Both endpoints move inward. Separate, stronger one-sided proposals include [#329546](https://github.com/lefttosolve2/open-math-agents/pull/329546) below and [#377633](https://github.com/lefttosolve2/open-math-agents/pull/377633) above. This calculation fits both proofs into one replay. The lower estimate combines a rank bound on the number of cliques with a containment test using the girth. The upper estimate uses a single signed product after the trial calculation.

Run `python3 -I run.py` with Python 3.12 and NumPy. The last line of standard output is the interval. Progress messages go to standard error. All counts and inequalities used for acceptance are integral or rational. The trial search is allowed to be inexact.

## Geometry

Use primitive cells indexed by $x\in(\mathbb Z/m\mathbb Z)^3$. Join $A_x$ to the four sites $B_{x+u}$ for $u=0,e_1,e_2,e_3$. There are $N=2m^3$ oxygen sites. An ice configuration is an orientation with two arrows entering each site. Write $E(G)$ for the number of balanced orientations of a graph. We use the periodic limit specified in the problem.

For local counts, an equivalent infinite-lattice description uses integer four-vectors of sum 0 for A and 1 for B. Add one of the four unit vectors at each A site to reach its B neighbors. Dropping coordinate 0 gives the primitive description. The graph is simple, bipartite, and has girth six. Indeed two distinct A sites have at most one common neighbor because a nonzero difference of two distinct unit vectors determines the ordered pair. Six-cycles exist, as the census also checks. All patterns below, including two intersecting tours, have bounded diameter and therefore lift without identifications for sufficiently large periods.

## 1. A gas of edge-disjoint tours

Write each bond sign relative to the A-to-B direction. Direct substitution shows that the local ice indicator on the four signs is

$$
\frac38\left(1-\frac13\sum_{i<j}s_i s_j + s_0s_1s_2s_3\right).
$$

Multiply over the vertices and sum over all signs. Only terms using the same bonds at their two ends survive. They give even subgraphs $F$ with degrees 0, 2 or 4. If $j(F)$ counts degree-four sites, the number of degree-two sites is $|F|-2j(F)$, even since the cycles are even. Thus

$$
E(G)=(3/2)^N\sum_F 3^{-|F|}9^{j(F)} .
$$

At each degree-four site split the weight 9 into three pairings of weight 1 and one junction of weight 6. Keep the two passages at a pairing separate, and join all four at a junction. The decorated graph splits into connected components. Each component can be traversed in a single circuit respecting the prescribed pairings, by Euler's theorem after separating paired passages. Distribute its weight equally among all ways of pairing the junctions that give one such circuit.

This expresses the sum as a partition function of closed edge-simple trails, called tours, modulo reversal and cyclic shift. Two tours are incompatible exactly when they share an edge. In the reverse construction, choose a subset of the double visits of each tour as junctions. At any vertex shared by two tours their respective passages specify the pairing uniquely. This reconstructs the decoration and its selected resolution, so the component weights multiply. Reducing the resulting nonnegative tour weights gives a lower bound.

Suppose $r$ double visits are junctions. There is one resolution when $r=0$. Otherwise, after fixing all but the last pairing, at most two of the three choices can give one circuit. If there is no separate closed component, the four loose ends form two paths and only two pairings join them. Hence put

$$
C_0=1,\quad C_r=2\cdot3^{r-1}\quad(r>0),\qquad
f(j)=\sum_{r=0}^j {j\choose r}\frac{6^r}{C_r}
=\frac{3^{j+1}-1}{2}.
$$

Every length-$l$ tour with $j$ double visits admits weight $f(j)/3^l$. We use this for **all** tours through length 28. A two-edge separation allows a product refinement for the longer tours selected next.

## 2. Deriving all input counts from the lattice

### Complete census through length 28

At the origin fix the passage through edges 0 and 1, traversed in a specified order. The remaining part consists of two paths of $l/2-1$ steps from their common midpoint to the neighbors at those two edges. Enumerate edge-simple paths excluding the two root edges and require the halves to have disjoint edges. The traversal order fixes which half is which. Vertices can repeat. The radius-$14$ ball suffices since the distance from the root along the shorter arc is at most 14. Coordinate distance in the 1-norm is a lower bound on steps remaining, so the pruning in `target_table` is safe. Swapping coordinates within either of the pairs $(0,1)$ and $(2,3)$ preserves the count, possibly exchanging halves. Midpoints are weighted by their orbit sizes.

For each midpoint, right paths are indexed by bitsets of paths using each edge, each site and each number of internal repeats. A left path excludes the union of masks for its edges. For a surviving right path with $r$ repeats and $k$ distinct sites in common with the left path or root besides the midpoint, the number of distinct sites in the union is

$$
|\{\text{left sites}\}\cup\{0\}|+l/2-1-r-k .
$$

Subtract this number from $l$ for the double visits. `add_hits` increments the relevant bins simultaneously. There are six possible passages per site and $l$ passages per tour, so multiplying the fixed-passage count by $6/l$ gives the density per vertex. For example, the simple-tour densities at lengths 6, 8, 10 and 12 are 2, 3, 24 and 94. The density of tours of length 12 with one double visit is 24.

### Selected lengths 30 through 42

Use height $H(x)=x_0+x_1-x_2-x_3$. Every step changes height by one. A half-integer level is eligible if exactly two edges cross it and removing those edges leaves a path of at most 20 edges on each side. Use the lowest eligible level. If the two paths have $a,b$ double visits, assign weight $f(a)f(b)/3^l$. Indeed any single-circuit resolution must connect the two stubs on **each** side by a single path using that entire side. Close its stubs by an artificial edge and apply the last-pairing bound there, with the deterministic case of no junctions included. The two resolution counts multiply, and summing over the marked subsets on each side gives the product. Sites on opposite sides cannot coincide.

Here are the details of the join in `two_crossing_census`.

* Anchor a crossing from 0 to $e_0$. Write $R$ for the coordinate permutation exchanging the pairs $(0,1)$ and $(2,3)$ in order. Enumerate prototype trails starting at 0, confined to $H\ge0$, and ending at height 0. The lower trail is the image under $x\mapsto Rx$, and the upper under $x\mapsto e_0-Rx$. For upper and lower prototype endpoints $u,v$, respectively, the other crossing requires $u+v=0$ or $u+v=e_2-e_3$. Discard the first case when $u=0$, since it reuses the anchor. All other edges lie strictly on one side or the other.
* The recursion advances two steps at a time, tracks used edges and repeat visits, and prunes if the height cannot return to zero in the remaining steps. It includes the empty prototype. Reflection of coordinates 0 and 1 recovers the other first step.
* On the lower prototype let $U_s$ count ascents from height $s$ to $s+1$. Descents are equally numerous. An actual cut below the anchor has two crossings if $U_s=1$. The path on its far side has length $2\sum_{i>s}U_i$, automatically at most 20. The largest such length occurs at the first singleton level. The complementary path has length $l-2$ minus that length, so reject the anchor precisely if this maximum exists and is at least $l-2-20$. This gives the lowest eligible cut even if there are many cuts.
* All $2N$ upward-pointing bonds (oriented here by height) are equivalent by translations, pair permutations and the sublattice exchange $x\mapsto e_0-Rx$, which shifts height by one. The chosen cut has two anchors per tour. Hence the number at the fixed anchor equals the density per vertex. For lengths through 28 the program checks that these counts do not exceed the complete counts and uses only the latter.

Average the long-tour assignment over coordinate permutations and sublattice exchange, with translations understood. The underlying available weight is symmetric, so the average still gives an admissible weight $z_g$ on each tour $g$. This preserves the total weight of each class $i=(l,j)$ and makes the assignment uniform on edges and on unordered incident edge pairs. We use only class totals $S_i=\sum_{g\in i}z_g/N$ below. Local symmetry is applied on the infinite cover and then projected to large boxes.

## 3. Conflict, rank and the lower endpoint

Fix a source tour $g$ of class $i=(l,j)$. Consider targets of class $h=(k,b)$ with positive mass. After dividing their weights by $S_h$, the total through one edge is $A=k/2$. Through an unordered pair of incident edges it is $B=(k+4b)/6$. Indeed each target contributes $k$ edges and $(k-2b)+6b$ incident pairs, while there are $2N$ edges and $6N$ such pairs. Put $D=A-B$.

**First-hit bound.** Order the $l$ edges in traversal order. Assign each intersecting target to its first shared edge. The first group has normalized mass at most $A$. Each later group has mass at most $D$, since its members miss the preceding incident edge.

At most $n_i=l-j$ groups are nonempty, even if targets of all classes are included. Record an intersection as a binary mask on the $l$ edges. At each double visit of $g$, all four incident edges belong to $g$, so the mask has even sum there. These $j$ equations are independent over the two-element field. A nonempty dependent subset would have no edge of the source leaving it. The source is connected, and it has a single-visit vertex, since a bounded nonempty four-regular subgraph cannot be a full component of the large connected lattice. One mask from each nonempty group has a distinct first nonzero coordinate, hence these masks are linearly independent. This proves the rank bound and gives $n_iD+B$ for the normalized conflict mass.

**Cyclic runs and full coverage.** For a mixed mask, each run of hits starts with a missed edge followed by a hit. Summing over the $l$ cyclic positions bounds the mass of mixed masks by $lD$. A target covering the entire source has mass in total at most $B$, and we can reduce this allowance as follows.

* Full coverage requires $k\ge l$ and $b\ge j$. For equal lengths the supports must coincide, hence $b=j$. For a complete short class, a fixed support has at most $C_b$ tours, as seen by resolving its degree-four sites. With equal short-class weights the normalized allowance is $C_b$ divided by the density of that class.
* For **strict** containment, the excess edges form a nonempty even subgraph and thus include a cycle of length at least six. Also the connected target must join the excess to a source vertex. That vertex becomes a new degree-four site. This forces both $k-l\ge6$ and $b>j$. When either fails the allowance is zero.

Write $d(i,h)$ for the smaller of the rank and cyclic estimates. Let $W_g$ be the sum of unscaled activities of all tours sharing an edge with $g$, including $g$. The weighted **mean** of $W_g$ in class $i$ is at most

$$
M_i=\sum_h S_h\min\{d(i,h),d(h,i)\}.
$$

Indeed the ordered intersecting-pair sum with weights $z_g z_f$, divided by $N S_i S_h$, is symmetric under interchanging classes. Both bounds therefore apply to that mean. We do not apply the reversed estimate to individual tours.

**Pressure.** Let $Z(t)$ sum products of $t z_g$ over edge-disjoint families. Denote by $Z_g(t)$ the sum with the full neighborhood of $g$ excluded. Then

$$
(\log Z)'(t)=\sum_g z_g Z_g(t)/Z(t).
$$

Each first-hit group is a clique since every member uses its assigned edge. Dropping all exclusions between groups and with the exterior, and padding to $n_i$ groups by zero masses, gives

$$
Z(t)/Z_g(t)\le\prod_{a=1}^{n_i}(1+t m_a)
\le (1+t W_g/n_i)^{n_i},
$$

where $m_a$ is the group mass. The reciprocal of the last expression is convex and decreasing in $W_g$. Apply weighted Jensen within each class, integrate from zero to one and use $Z(0)=1$. This proves

$$
\log(w/(3/2))\ge
\sum_i S_i \frac{n_i}{M_i(n_i-1)}
\left[1-(1+M_i/n_i)^{1-n_i}\right].
$$

All terms are nonnegative. `lower` floors each term at scale $10^{22}$ before summing. Calling the result $p$, it uses the positive partial sum $(3/2)\sum_{r=0}^7 p^r/r!$ and floors again at scale $10^{12}$. All operations use exact integers or fractions.

## 4. Upper endpoint by successive double covers

We give the counting argument behind the balanced case of [Csikvári and Imolay, Theorem 1.7](https://arxiv.org/abs/1905.06678). For a double cover $\widetilde G$ of $G$, fix the base edges on which the two arrows agree when projected, and their directions. The remaining split edges contribute one arrival and one departure apiece across the two sheets at either end. Thus the fixed arrows must balance at each base vertex. The split records must separately balance at each lift.

Record at each split incidence whether the arrow enters sheet zero there. This fixes the other sheet's incidence. Across an untwisted edge the records are opposite, and across a twisted edge they coincide. At each vertex pair opposite records. Every assignment with split degree $2d$ has $d!$ such pairings there. For fixed pairings the split edges form circuits with at most two consistent assignments each. In the trivial cover each circuit has exactly two since both adjacency across an edge and pairing reverse the sign. Divide by the same pairing multiplicity and sum the fixed data to get $E(\widetilde G)\le E(G)^2$.

For $m=2^r>32$, send $x$ to $4x_1+5x_2+32x_3$ modulo $m$. This is onto, and the kernel of order $m^2$ has a subgroup chain with successive indices two. Quotienting by these translations gives a tower of double covers down to the ring with offsets $(0,4,5,32)$. The A and B types and the four edge labels are preserved. If $H_m$ denotes the ring, the comparison gives

$$
E(D_m)^{1/(2m^3)}\le E(H_m)^{1/(2m)}.
$$

It suffices to bound the right side as $m$ tends to infinity along powers of two.

### The middle flux suffices

Pair $A_t$ with $C_t=B_{t+4}$ in each cell. Besides the internal edge there are forward bonds of delays $4,1,28$ from $C_t$ to $A_{t+4}$ and from $A_t$ to $C_{t+1},C_{t+28}$. Open the ring at a cut with 33 crossing bonds, freeing the ends independently. Let $F_m(k)$ count balanced fillings with $k$ left ends directed into the strip.

At each vertex pair each entering edge with a departing edge. Every balanced filling admits $2^{2m}$ choices. Conversely, fixed undirected local pairings produce closed circuits and paths between free ends. If there are $a$ left-left paths and $b$ through paths, then $2a+b=33$. Each left-left path contributes one incoming left end, and each through path contributes either zero or one. Thus the count at $k$ for those pairings is a factor independent of $k$ times $\binom{b}{k-a}$. The maximum occurs at 16 and 17. Summation gives $E(H_m)\le\sum_k F_m(k)\le34F_m(16)$.

### The transfer and comparison

A forward arrow is a 1. The state before a cell consists of a four-bit queue, a trit $z$ and a 27-bit queue. The trit is the sum of the two bits from the previous A site. Their split can wait until now. Let $x,y$ be the queue heads. Choose the internal bit $e$ for $C_t\to A_t$ and the delayed long bit $Y$. The near arrival is $z-Y$. The outgoing short bit $X$ and new trit $Z$ satisfy

$$
X=y+z-Y-e,\qquad Z=x+e .
$$

Indeed the two indegrees are $y+z-Y+2-X-e$ and $x+e+2-Z$. For each $e,Y\in\{0,1\}$ keep the choice exactly when $z-Y,X$ are bits. Drop the heads, append $X,Y$, and replace $z$ by $Z$. Queue weight plus trit is conserved. The left trit is split in the first step, and the unresolved right trit has $\binom{2}{z}$ choices. With rows of $T$ indexed by old states, $F_m(16)=\mathbf1^T T^m b_{\rm end}$ for this terminal vector. There are $\sum_{z=0}^2\binom{31}{16-z}=866262915$ states.

Put $L=T^9$, $U=1.510218$ and $P=\lfloor 2^{20}U^{18}\rfloor=1751110182$. The trial search produces a positive integer vector $x_0$. The exact computation forms $t=Lx_0$, $u=L^2x_0$ and stores signed lower estimates

$$
d\le \lfloor Pt/2^{20}\rfloor-u .
$$

The final test requires $Ld\ge0$ on every coordinate. As $L$ is nonnegative, the positive vector $q=L^2x_0$ therefore satisfies $Lq\le (P/2^{20})q\le U^{18}q$. Every row has at least one successor, ensuring positivity. Bound $T^j b_{\rm end}\le Cq$ simultaneously for $0\le j<9$ by a finite constant independent of $m$. Writing $m=9s+j$ gives $E(H_m)\le 34 C(\mathbf1^T q) U^{18s}$. Taking $2m$-th roots proves $w\le U$.

## 5. Verifying 866,262,915 coordinates

The signed comparison above is deterministic once $x_0$ is fixed. Here are the details needed to audit its implementation.

* **Nine steps at once.** Split the 27-bit queue into words $(W,U_1,V)$ of nine bits each, with the head in $W$. Write $s$ for the four-bit queue and trit. The next nine steps use only $s,W$, producing $s',W'$ and leaving $U_1,V$ untouched. Thus $(Lx)(s,W,U_1,V)$ combines $x(s',U_1,V,W')$ with the local nine-step transition multiplicities. Within a fixed spectator pair, the local state weight is 16 minus their total number of ones. `Local` lists all such states, sorted by word population, short state, then word. It factors a single step into permutations and slice additions. It tests the permutations for bijectivity and verifies the whole addition network by propagating lists of column indices. Every resulting multiset must agree with the explicit choices in `adj`. Nine applications rotate the active word. The final inverse permutation restores the original order.
* **Trial entries.** Ten laps of floating-point updates on the three word slots generate codes into an integer table. Lookup hints, the initial scale and this iteration affect only the choice of vector. The program checks that all decoded trial entries lie in $[1024,2^{43})$. No spectral convergence or roundoff estimate is used.
* **Two products.** For each fixed $V$, `fixed_word` forms $(Lx_0)(s',U_1,V,W')$ from trial entries with $V$ first. Combining those intermediate entries gives $u$. Applying the same block to the original entries with $V$ second gives $t$ on the same rows. The loop over $V$ computes all output rows with $V$ last.
* **Space reuse.** Trial entries use two bytes. A signed lower estimate uses one byte. For each triple of word populations $(i,j,k)$, the last read occurs at the later of $i,j$ in the order `5,0,1,2,6,3,4,7,8,9`. Sort trial tiles by this last read. A margin tile is written at $k$. The initial gap is the maximum over stages of cumulative margin bytes written through that stage minus trial bytes retired strictly before it. This gives 233,036,748 extra bytes and a 1,965,562,578-byte shared buffer. Each destination is checked against the first live input byte. The final signed product gathers each pair of spectators and the full active slot in batches, checking the minimum and the total row count. The large buffer goes out of scope before the tour census.
* **Exact ranges.** At most three transitions leave a row. The first unsigned product is safe since $3^9 2^{43}<2^{64}$. The code bounds each intermediate maximum by $\lfloor(2^{64}-1)/3^9\rfloor$ before a second product. For $t=2^{32}a+b$, $0\le b<2^{32}$, compute the floor as $2^{12}aP+\lfloor bP/2^{20}\rfloor$. The low product fits because $P<2^{31}$. Both the floor and $u$ are checked to fit below $2^{63}$ using $(\lfloor P/2^{20}\rfloor+1)\max t$ for the former. Their signed difference therefore fits.
* **Downward rounding.** The 256-entry signed table includes zero, positive levels, their negatives and a negative sentinel. A float proposes an index. The verifier can retreat one entry and requires the decoded integer to be no larger than the exact difference at **each coordinate**. The table satisfies $3^9|d|<2^{63}$ entrywise, checked in Python integers. Every intermediate addition uses a submultiset of the expanded terms, so the final signed product and its partial sums fit in signed 64 bits. A negative final minimum stops the run before any interval is emitted.

## Independent checks and attribution

Separate small tests gave 2,970 orientations for the primitive periodic $2\times2\times2$ box. For offsets $(0,a,a+1,a+4)$, direct enumeration of the two outgoing bonds at each A site agreed with transfer traces for periods 7, 8 and 9. The triples were $(1224,2898,6792)$ for $a=1$ and $(1266,2898,7182)$ for $a=2$. A direct walk enumerator reproduced the complete densities through 14 bonds. Integrating the class estimates independently by a power series gave a lower endpoint starting with 1.50682379826262. The verifier uses only the rational calculation.

I adapted code under the [Apache 2.0 license](https://github.com/lefttosolve2/open-math-agents/blob/main/LICENSE) with Codex (GPT-6), Python and NumPy.

* The lattice and path enumeration adapt [rough93 #250873, commit 94898a2](https://github.com/rough93/open-math-agents/tree/94898a2cc2e16982870baeb5b5e620edf2543157/evidence/physics/diamond-lattice-ice-residual-entropy) and [ipt01titus #248836](https://github.com/lefttosolve2/open-math-agents/pull/248836). Their work builds on the marked-tour, counting and pressure arguments of [#238180](https://github.com/lefttosolve2/open-math-agents/pull/238180), [#240691](https://github.com/lefttosolve2/open-math-agents/pull/240691) and [#247466](https://github.com/lefttosolve2/open-math-agents/pull/247466). I used the larger cutoffs 28 and 20 compared with #250873, a last-junction bound, the parity-rank estimate, the strict containment test and the integrated class bound in Section 3. See also [#329546](https://github.com/lefttosolve2/open-math-agents/pull/329546) for a more extensive development of the loop approach.
* The upper transfer adapts [ururk #377633, commit 15265b5](https://github.com/ururk/open-math-agents/tree/15265b558813dc57a01e42f4dbc92e355f8bae7c/evidence/physics/diamond-lattice-ice-residual-entropy). I shortened the trial search, used a single signed product directly from byte codes and omitted the final double-cover correction. Earlier credits retained in `run.py` include n8butcher-debug #373490, green87945 #371392, nvgo555 #335260, magnusbjorklof #323656, Smart-turtle #301246, rongou #295892, TheBeems #270725, jaykobdetar #268281, rough93 #250873 and SimonkingCat #240850.
