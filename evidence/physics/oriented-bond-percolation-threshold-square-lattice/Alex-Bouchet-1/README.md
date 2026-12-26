# A two-sided interval for oriented square bond percolation

The result for [the problem as stated](https://lefttosolve.com/physics/p/oriented-bond-percolation-threshold-square-lattice) is

$$
\frac{1607}{2500}=0.6428\ \le p_c\le\ 0.6491=\frac{6491}{10000}.
$$

At the left endpoint the cluster dies out almost surely. At the right endpoint the survival probability from one site exceeds **0.33034**. The interval has width 0.0063. The exact threshold remains open.

The two endpoints use independent arguments in one replay. A shorter projected search and conditional averaging give a 90-bit extinction test. For survival, a hierarchy of cones lets us stop left extensions as soon as the sign is certified. This leaves enough time to propagate the single-site law through 18 generations and choose the better orientation of the survival bound for each resulting wet set. All decisions about signs use integer or rational arithmetic.

## Scope and credit

This improves both endpoints of the interval [0.636893, 2/3] in the brief, and both endpoints of the combined calculation in [#260597](https://github.com/lefttosolve2/open-math-agents/pull/260597). Separate pending proposals go further. In particular [#373929](https://github.com/lefttosolve2/open-math-agents/pull/373929) proposes a lower endpoint of 0.64348 and [#345150](https://github.com/lefttosolve2/open-math-agents/pull/345150) proposes an upper endpoint below 0.648785. The gain here is in the joint verification and the survival estimate at 0.6491.

The proof and program adapt Apache-2.0 contributions to lefttosolve2/open-math-agents. The extinction section is based on [MoistGavin #267266](https://github.com/lefttosolve2/open-math-agents/pull/267266) at 4d3fb3436e36, including nikcron's [#260597](https://github.com/lefttosolve2/open-math-agents/pull/260597) and [#260497](https://github.com/lefttosolve2/open-math-agents/pull/260497). Conditional thinning comes from mohui666 in #373929. Here the initial word has a single wet bit and we need no auxiliary prefix correction. The survival proof, program and witness data are based on [Cameron-Lyons #332834](https://github.com/lefttosolve2/open-math-agents/pull/332834) at 2a4a364f82ff, whose singleton check gives 0.33032. Its coefficients are unchanged. More attribution follows below.

Run `python3 -I run.py` with the project's Python 3.12 and NumPy. The last line gives the interval. Any failed verification stops the program.

# Part I. Extinction at 0.6428

## A stationary column at the edge

Fix $p=1607/2500$, $q=1-p$, $a=p/(1-pq)$ and $n=90$.
Use coordinates $t=x+y$, $j=x-t$. Each site has children at
$j,j-1$ on the next row. Call a site wet if reached from the origin.
We maintain an upper boundary $b$ and a binary word $w$ of length
$n$. All wet sites have $j\le b$ and bit $w_i$ dominates the wet
indicator at $b-i$, $0\le i<n$. Start at $b=t=0$ with $w_0=1$ and all other bits zero. The following transitions preserve this domination.

* If $w_0=1$, increase $t$ by one, retaining $b$. Use the independent
  bonds into the new window from parents marked one. Conditional on the
  exposed information this gives independent bits, with probability $p$
  at position zero and probability $1-q^{w_{i-1}+w_i}$ at $i>0$.
* If $w_0=0$, decrease $b$ by one, remove the initial zero and append
  an independent Bernoulli bit of mean $a$. Time does not change.

To justify the second rule, the entering position $j=b-n$ (old $b$)
is strictly negative and to the left of every window so far. Group all
bonds by the column of their **target**. Neither a previous advance
nor a previous drop has read a bond of this column. In particular the
choice of time and of the next column is measurable from information
outside it. More formally, at a given entering position all events
selecting it and the current time use only columns strictly to its right.

Start a binary chain in this column at time 0 with an independent
Bernoulli($a$) bit. At each row apply the actual incoming bonds, using
the preceding chain value for the same-column parent and allowing the
parent at $j+1$ to be wet unconditionally. This dominates true wetness
pathwise since the column is initially dry. The marginal update is
$z\mapsto p+qpz$. It fixes $a$, so at the chosen time we can use the
chain value as the fresh bit in the drop rule. Only bonds through this
time are needed, leaving all subsequent advances fresh. The domination
does not condition on the true cluster. It is a coupling using the
observations of the comparison process alone.

## Conditioning on flags

Denote this transition by $P$ and set $s_*=7/8$. The program checks $a,p(2-p)\le s_*$. A second binary word $f$ consists of flags. Given $f$, the channel $V$ produces $w$ with $w_0=f_0$ and $w_i=f_i Z_i$ for $i>0$, with independent Bernoulli variables of parameter $s_*$. Define a Markov step $Q$ on flags as follows.

* On a drop, the new first flag is $f_1 Z_1$, the other flags shift left, and the final flag is independently one with probability $a/s_*$.
* On an advance, draw $w$ from $V(f,\cdot)$. Conditional on $w$, independently set the new head with probability $p$ and each other new flag $i$ with probability $(1-q^{w_{i-1}+w_i})/s_*$.

By construction $QV=VP$. In the drop case the shifted flags are thinned when applying the final $V$. In the advance case the thinning restores the required independent child probabilities conditional on the old visible word. Let $J_e$ on either space retain only words with head $e$. Then $J_eV=VJ_e$ since the first bit is never thinned. Start the flags at the singleton word, whose image under $V$ is the singleton word as well. For any specified sequence of head bits, move $V$ through $J_{e_0}P J_{e_1}P\cdots J_{e_k}\mathbf{1}$ using both identities. Because $V\mathbf{1}=\mathbf{1}$ the two processes assign the same probability to that head history. Thus their full sequences of advances and drops have the same law.

Put $X=b+t/2$. Its increments are $r(0)=-1$ and $r(1)=1/2$. For a visible potential $H$ we verify that for every flag word
$$
D(f)=[V(r+PH-H)](f)=r(f_0)+[Q(VH)](f)-[VH](f)<0.
$$
This suffices even if a visible word by itself would have positive drift. There are finitely many flags, so $D\le-\delta$ uniformly for some $\delta>0$. At move $m$, subtract the initial value and the sum of the preceding conditional drifts from $X_m+(VH)(f_m)$ to get a martingale with bounded increments. Dividing by $m$ gives almost sure convergence to zero. Indeed, the second moment is $O(m)$ by orthogonality. Chebyshev and Borel–Cantelli give convergence along squares, and the bounded increments fill the gaps. The potential is bounded, so $\limsup X_m/m\le-\delta$ almost surely. By equality of head histories, this conclusion holds for the dominating strip too. Endless drops from any fixed move require an endless sequence of dry appended bits, which has probability zero. Taking the countable union, time advances indefinitely.

It follows that on every sufficiently late row any wet site has
$x-t/2<0$. Reflection gives $y-t/2<0$ eventually with probability one
as well. Since $x+y=t$, those rows are dry. This proves extinction,
and monotonicity in the bond probability proves the claimed lower bound.

## Forming the two products

Write $H(w)=T_0(w_0)\cdots T_{n-1}(w_{n-1})$, with a row first
and column last, and $L_i(z)=(1-z)T_i(0)+zT_i(1)$.
For a drop the future product shifts the remaining bits to positions
0 through $n-2$ and ends with $L_{n-1}(a)$. For an advance the
expectation is $L_0(p)$ times the $L_i(1-q^{w_{i-1}+w_i})$ in order
by conditional independence. The program carries the preceding bit
as a two-valued block index, starting at one for the advance. The new
input bit selects the outgoing block and the final factor eliminates
the block index. The present product absorbs the leading bit into the
first factor on the remaining word.

The code uses integer numerators throughout the verification. Let $p=P_0/Q_0$ in lowest terms, $u=2^{41}$ the scale of each potential letter. Advance letters have denominator $uQ_0^2$, except the first, which also absorbs the head with denominator $uQ_0$ for a combined $u^2 Q_0^3$. For drops the last pair is joined at denominator $u^2$ times the denominator of $a$. The present product starts at scale $u^2$. The centered product uses $c=-1/800$. After taking the block sum below, each letter pair $M_0,M_1$ with denominator $d$ becomes $8M_0,M_0+7M_1$ with denominator $8d$. Averaging these complete matrices preserves the shared parent in neighboring transitions. Independence of thinning across sites now gives exactly $D(f)-c$.

## How the finite inequalities are certified

Here are details of the numerical certificate. The integer change of basis
and ellipsoid method follow nikcron's [oriented bond
certificate](https://github.com/lefttosolve2/open-math-agents/pull/260597).
We use a signed comparison at the leaves so a large *negative* residual
cannot spoil a valid drift test.

For each leading bit, the remaining $m=n-1$ bits select one of two
rectangular matrices $A_i(0), A_i(1)$ at step $i$ for $0\le i<m$.
After thinning the product is the scalar $D-c$, where $D$ is the conditional drift
and $c<0$ is the chosen center. The goal is to show $D-c<-c$.
The function `difference` takes block direct sums with the constant
product 1, puts the signed coefficients into the first row, and adds the
last columns. Each cut has a common positive integer denominator
$d_i$ for the two letters, so $A_i=M_i/d_i$ with integer $M_i$.

All choices of the potential and coordinate systems are proposals.
The potential actually used has entries rounded to multiples of $2^{-41}$.
The verifier forms the letters afresh from these rationals. The cut
matrices $G_i$ are integers, with $G_m=[s]$, $s=2^{72}$ and
$g=G_0[0,0]/s>0$. Set
$$K_i=G_i^{-1}A_iG_{i+1}.$$
Thus $D-c=g\prod K_i$. The floating point proposal first estimates
typical prefix directions, then encloses suffixes by a sequence of
ellipsoids. No property of this fit, eigensolver or value iteration is
needed for the following checks.

### Certifying each pair of letters

Write $G=G_i$, $G'=G_{i+1}$, $d=d_i$, $h=2^{26}$, $B=2^{33}s$,
$\epsilon=2^{-16}$. Norms are Euclidean operator norms unless marked
F for Frobenius.

1. A proposed integer $V$ satisfies $\|VG-BI\|_F\le B/2$. Applying this
   inequality to vectors shows $G$ is invertible and
   $\|G^{-1}\|\le2\|V\|_F/B$.
2. For an integer $X$ approximating $sK_i$, form
   $R=sM_iG'-dGX$. Check
   $4\|V\|_F^2\|R\|_F^2\,2^{38}\le(Bsd)^2$.
   It follows that $\|K_i-X/s\|\le2^{-19}$. The joint check
   concatenates the two letters, so each one obeys this bound.
3. For each letter check the integer rounding $Z$ satisfies
   $\|Z/h-X/s\|_F<2^{-18}$. With a proposed integer slack factor $W$,
   each absolute row sum of $ZZ^\top+WW^\top$ is checked to be at
   most $h^2(1+\epsilon)^2$. The symmetric matrix has operator norm
   bounded by this row sum, and $WW^\top$ is positive semidefinite.
   Hence $\|Z/h\|\le1+\epsilon$. Combining errors gives
   $\|K_i-Z/h\|<\epsilon$ and $\|K_i\|\le\rho=1+2\epsilon$.

### A finite check covering every suffix

Let $v_i$ be the prefix row after $i$ exact $K$ factors. Start with
$u_0=[h]$ and round $u_iZ/h$ to integers to obtain $u_{i+1}$.
Then $\|v_i\|\le\rho^i$ and $\|u_i/h-v_i\|\le i\epsilon$.
The letter error is at most $2^{-19}+2^{-18}=3\epsilon/8$, and rounding contributes at most $\sqrt{256}/(2h)=\epsilon/128$. A previous error grows by at most $1+\epsilon$. Summing these errors bounds the total by $i\rho^i(3/8+1/128)\epsilon$, which is at most $i\epsilon$ since $\rho^m\le4/3$ is checked.

Drop a prefix only when
$$
\|u_i\| < h\left(\frac{-c}{g\rho^{m-i}}-i\epsilon\right).
$$
Even after the worst suffix this makes the absolute centered drift
strictly smaller than $-c$. For the integer squared norm we retain
values at least the ceiling of the positive squared cutoff. Every
retained prefix is expanded both ways. At $i=m$ the row is a scalar
and the same strict inequality on $u_m$ itself suffices, since only
an upper bound is required. Any failure aborts the computation.

### Arithmetic safety and reproduction

All final inequalities use integers or fractions. For the prefix products
and the Gram matrices the signed 64-bit operands have magnitude at most
twice the grid size. With at most 256 terms the sum of absolute products
is at most $2^{62}$, including for squared row norms. The rounding offset
also fits. Gram matrices are converted to unbounded integers before addition.

For larger integer products the code uses signed digits of magnitude
at most $2^{25}$ in base $2^{26}$. For a dot product of length $k$
and operand lengths $u,v$ in digits, the absolute contributions to any
one convolution diagonal sum to at most $k\min(u,v)2^{50}$. The program
checks this is below $2^{63}$. Carries and reconstruction use Python integers.

The potential search uses relative value iteration with weighted tensor compression, extrapolation and projected sweeps starting at rank 30. The final stage uses 175 updates at rank 80. The floating-point search and proposed bases may depend on the platform. Failure to find a suitable candidate would stop the replay. Acceptance depends only on the integer tests.

# Part II. Survival at 0.6491

In this part set $p=6491/10000$ and use the following notation independently of Part I.

## Criterion

Write a site in layer $t$ as $(i,t-i)$. A site reached by a directed open path is wet. A child at index $i$ has parents at indices $i-1,i$. Conditional on the current wet set, children are independent since their incoming bonds are disjoint. The probabilities of a dry and a wet child with $j$ wet parents are
$$
P_0(j)=(1-p)^j,\qquad P_1(j)=1-P_0(j).
$$
Write $Tq(u)$ for the expected value of $q$ at the next generation from the finite wet set $u$.

The certificate supplies a nonnegative function $q$ on finite sets satisfying
$$
q(\varnothing)=1,\qquad 1-q(\{0\})>4129/12500,\qquad q\ge T^2q .
$$
Consequently the probability of an empty generation after $2m$ steps is at most $T^{2m}q(\{0\})\le q(\{0\})$, by positivity of the expectation operator. Emptiness is absorbing. These events increase to extinction, so the survival probability is at least $1-q(\{0\})$. An infinite path exists on survival by finite branching. The same argument from any finite seed bounds its extinction probability by the potential. We will apply it to a random seed after 18 generations.

## A positive potential

Read a finite set as its indicator word $u$, with zero padding on either side. Bits of each tuple are written most significant first. Let $o$ be the coordinate vector at zero and $\mathbf1^t$ the summation row. We act on columns of finite support, indexed from zero.

Set $D=2^{48}$, $R_D=2^{28}$ and $S=R_D D$. Write $r_i=R_{\min(i,6)}/R_D$, with the list `R` in the program. The symmetric tridiagonal $L$ has diagonal $r_i+r_{i+1}$ and adjacent entries $L_{i,i+1}=L_{i+1,i}=-r_{i+1}$. For each binary word $e$ of length five put
$$
A_e=I-L K_e .
$$
Here $K_e$ is symmetric. Its leading six by six block is `CORE[e]` divided by $D$. Other entries with $|i-j|\le2$ are `TAIL[abs(i-j)]` divided by $D$, and the remaining entries vanish. The function is
$$
q(u)=\mathbf1^t A_{e_1}\cdots A_{e_m}o ,
$$
using every consecutive length-five window in left-to-right order from the first to the last that meets the support. Interior all-zero windows are included. The first row and column of $K_0$ vanish. Since $\mathbf1^t L=r_0 o^t$, we have $\mathbf1^t A_0=\mathbf1^t$ and $A_0o=o$. Padding is immaterial and $q(\varnothing)=1$. Also $A_e L=L A_e^t$.

For a singleton the windows are $1,2,4,8,16$. Starting at zero, the row $\mathbf1^t-\mathbf1^t\prod A_e$ updates by right multiplication by $A_e$ followed by addition of $r_0o^tK_e$. Its zeroth coordinate after these five steps is the certified survival lower bound before rounding down. `validate_operators` checks it by clearing denominators.

Let $w_i$ be `w(i)` for $i\ge1$. Consider nonnegative columns satisfying $x_1\le5x_0$ and $x_i/w_i\ge x_{i+1}/w_{i+1}$ for $i\ge1$. This cone is generated by $o$ and columns $g_k$ with zeroth entry $w_1$ and entries $5w_i$ for $1\le i\le k$, all others zero. In fact, with $d_i=x_i/w_i$,
$$
x=(x_0-x_1/5)o+\tfrac15\sum_{i\ge1}(d_i-d_{i+1})g_i .
$$
Every $A_e$ preserves the cone. For nonnegativity through output row 10, the first inequality and the ratio tests through $i=9$, the code checks $o$ and $g_1,\ldots,g_{16}$. Longer generators agree on the required indices by half-bandwidth six.

Starting in row 7 the integer matrix $S A_e$ has a common stencil $c_d$ at offsets $-3\le d\le3$. The verifier checks its symmetry, nonnegativity and sum $S$. For the ratio comparison in rows $i,i+1$ with $i\ge10$, all weights encountered are affine with slope $R_D$. The vector $o$ contributes zero. On $g_k$ put $t=k-i$. For $t<-3$ both ratios vanish and for $t>3$ they agree by symmetry of the stencil. Otherwise their difference times $S w_i w_{i+1}/5$ is
$$
c_t w_{i+t} w_{i+1}+R_D^2\sum_{d<t}d c_d .
$$
Indeed the common offsets give $w_{i+d}w_{i+1}-w_{i+1+d}w_i=R_D^2d$. This expression is nondecreasing in $i$, so checking $i=10$ suffices. Cone preservation proves $q\ge0$.

## The two generations

Let $t_i,b_i$ be the first and second generations from $u$ at site index $i$. Just before index $i$, retain
$$
s_i=(t_{i-1}, b_{i-4}, b_{i-3}, b_{i-2}, b_{i-1}) .
$$
Given $s=s_i$, choose $t_i$ from $u_{i-1},u_i$ and then $b_i$ from $t_{i-1},t_i$ by the child rule. Write $U_i(s,f)$ for the transition probability to $f=s_{i+1}$ and $E_i(s,f)$ for the emitted window $(b_{i-4},\ldots,b_i)$. Only consistent transitions are used. All new bonds are fresh.

The marginal $\pi_i$ of $s_i$ depends on six preceding input bits. `channel` enumerates the five first-generation bits $t_{i-5},\ldots,t_{i-1}$ and the four indicated second-generation bits. It verifies the total mass and $\pi_i U_i=\pi_{i+1}$ on all overlaps.

Write $z_i=(u_{i-7},\ldots,u_{i-1})$ and let $D_i$ consist of its first five bits. From $o$ far on the left propagate $x_{i+1}=A_{D_i}x_i$. Starting at any state $s$ before step $i$, let $y_i(s)$ be the expected product of all subsequent emitted matrices applied to $o$. Even an unreachable starting state is eventually flushed by the zero padding. Then
$$
y_i(s)=\sum_f U_i(s,f) A_{E_i(s,f)} y_{i+1}(f).
$$
Both $x_i$ and $y_i(s)$ are in the cone.

## A telescoping correction

Align the input matrix $A_{D_{i+1}}$ with the emission matrix $A_{E_{i-1}}$. Take a finite interval large enough to include all nonzero windows and the padding needed below. In the difference of the two products, replace a single factor at a time, with the input factors to its left and the output factors to its right. The difference of the aligned factors is $L(K_{E_{i-1}}-K_{D_{i+1}})$. Moving $L$ to the left through the input prefix yields $r_0 x_{i+1}^t$ by the transpose identity. Taking the expectation, the later emissions depend on earlier draws only via $s_i$. Hence with
$$
\Delta_i(s)=\sum_j \pi_{i-1}(j) U_{i-1}(j,s)
   (K_{E_{i-1}(j,s)}-K_{D_{i+1}}),
$$
we obtain
$$
(q(u)-T^2 q(u))/r_0=\sum_{i,s} x_i^t A_{D_i}^t \Delta_i(s)y_i(s).
$$

For $s=(t,a,b,c,d)$ set $\hat s=(t,b,c,d)$. The two tables in `DATA` give a finite block $G(z,s)=\mathrm{base}[z\bmod64,\hat s]+\mathrm{offset}[z]$ of size six by six, extended by zero. Let $J_*(a,b)$ be `J[5+b-a]` if $|a-b|\le5$ and zero elsewhere. Put
$$
C_i(s)=\pi_i(s)(G(z_i,s)+J_*)/D,\qquad
F_i=\sum_s x_i^t C_i(s)y_i(s).
$$
At $z_i=0$ the code checks that only $C_i(0)$ can be nonzero and it has zero first row and column. Thus $F_i=0$ far to the left where $x_i=o$, and far to the right where $y_i(0)=o$.

Add the zero sum of $F_{i+1}-F_i$ and expand both recurrences. Then
$$
(q(u)-T^2q(u))/r_0=\sum_{i,f} x_i^t B_i(f)y_{i+1}(f)
$$
where
$$
 B_i(f)=A_{D_i}^t C_{i+1}(f)+
 \sum_s U_i(s,f)(A_{D_i}^t\Delta_i(s)-C_i(s)) A_{E_i(s,f)}.
$$
These residuals depend on the eight bits $z_i u_i$. Each fits inside a twelve by twelve block. Indeed the common tail cancels in $\Delta_i$. Terms from finite blocks fit by half-bandwidth six. By marginal consistency the rest consists of weighted differences $A_{D_i}^t J_*-J_* A_{E_i}$. For a row index $a\ge12$ the first term uses only the common stencil, since rows 0 through 6 of $A_e$ cannot reach past column 9. The second term uses only rows numbered at least $a-5\ge7$. These two convolutions commute because the stencil is symmetric and both products are clear of the boundary. Transposing and using $J_*^t$ proves the same for columns. Intermediate indices 0 through 17 therefore suffice in `corners`.

## The finite sign test

To prove nonnegativity of each local sum over $f$, fix the eight input bits and the next two. Extend the future two spatial steps by the recurrence for $y$, reaching $j=i+3$. At $j$ the state is $h=(t,r,v,w,k)$ with $t=t_{j-1}$ and four second-generation bits. Expose the fresh bonds producing all $t_\ell$ for $\ell\ge j$ and all $b_\ell$ for $\ell\ge j+1$. Leave the two incoming bonds of $b_j$ unexposed. The law of what has been exposed is common to every $h$. In particular $b_{j+1}$ uses $t_j,t_{j+1}$ and does not need $t$ or $b_j$.

Fix the exposed bits $a=t_j$ and $c,d,e,g=b_{j+1},\dots,b_{j+4}$. Given $h$ the missing bit $b_j=b$ has probability $P_b(t+a)$. For a common suffix column $v_*$ the conditional product starting from $h$ is
$$
Y_j(h)=\sum_{b=0}^1 P_b(t+a)
 A_{rvwkb}A_{vwkbc}A_{wkbcd}A_{kbcde}A_{bcdeg} v_* .
$$
Here subscripts denote bit concatenation. The next window starts at $b_{j+1}$, so the remaining product applied to $o$ really is the same $v_*$ for all $h,b$. It lies in the cone. No independence of this column from the five exposed bits is needed.

For fixed $(a,c,d,e,g)$ propagate $Y$ backwards at steps $j-1,j-2$ by
$$
Y_\ell(s)=\sum_f U_\ell(s,f)A_{E_\ell(s,f)}Y_{\ell+1}(f).
$$
It suffices to check the following inequality for every such choice and every input context.
$$
\sum_f x_i^t B_i(f)Y_{i+1}(f)\ \ge\ 0 .
$$
Averaging over the exposure gives the required sign. It is legitimate to take this common expectation even though individual $B_i(f)$ can have mixed signs.

Every row of index at least 7 has half-bandwidth three and earlier rows reach at most column 9. Thus $m$ output entries need at most $m+3$ input entries for $m\ge9$. The seven future multiplications need only the first $12+3\cdot7=33$ entries of $v_*$. The 33 projected rays are $o,g_1,\dots,g_{32}$. In `right_tables`, `start` computes both five-factor products for each choice of exposed bits, then `prior` applies the backward recurrence twice. Only the last three bits of the ten-bit input determine these steps. Each resulting table has 384 rows (32 states times 12 coordinates) and 1,056 columns (32 exposures times 33 rays).

For the left column at the deepest level, the most recent earlier window prepends an unknown bit to the first four bits of $z_i$. Repeat seven times, retaining the first four bits of each new window. `project` starts with twelve identity rows and multiplies on the right, most recent window first. Thus each of the $2^7$ choices maps the same 33 projected generator possibilities into twelve entries. Every actual prefix is a nonnegative combination of such images, since the earlier column belongs to the cone. There are $4,224$ left columns per four-bit prefix.

### Adaptive left extensions

By bilinearity the full test would involve $2^{10}\cdot 4224\cdot 1056=4{,}567{,}597{,}056$ pairs. Instead, for each fixed input word and each right generator column independently, try left depths $d=0,3,5,7$ in order. At depth $d$ the earlier column lies in the same cone. Its first $12+3d$ coordinates are therefore a nonnegative linear combination of the projected rays, since longer rays give identical projections. Multiply through every consistent choice of $d$ preceding windows. Each table with $(12+3d)2^d$ rows is sufficient on its own. At depth zero this just uses the rays of the cone on the first twelve coordinates. We discard a right column only when every left row at that depth has a nonnegative lower bound. If any row is in doubt, the entire column passes on to the next, more specific table. The choice of depth may vary with the right column, since the argument is linear in that column. At depth seven all remaining doubtful pairs need the fine test. Inputs and exposures of zero probability are also covered.

## Exact computation and rounding

For $p=n/d$ in lowest terms set $H=d^2$, $B=H^2$ and $M=H^9$. The letter $B$ without a subscript denotes a scalar. Child probabilities use denominator $H$, transitions $B$ and marginals $M$. The code represents $A_e$ multiplied by $S$, $C_i$ by $MD$, $\Delta_i$ by $MBD$ and the residual $B_i(f)$ by $M D B^2 S^2$. The payload in `DATA` decodes to signed little-endian 64-bit integers. First come $64\cdot16$ six-by-six base blocks in context and projected-state order, then 128 such offsets in context order. Entries within a block are in row-major order. All these operations and cone checks use unbounded integers.

### Simultaneous projection

The right computation uses scale $H B^2 S^7$. Multiply the first generator $o$ by $w_1$ so that all generator columns have that same entry in row zero. `right_tables` packs the 33 columns as the coefficients of a polynomial evaluated at a positive integer base, a power of 256. The arithmetic is linear in these columns, so it commutes with evaluation. The intermediate integers can be signed and there is no digit extraction at intermediate steps.

Let $W=\max_{1\le i<33}5w_i$ and $N$ be the largest absolute row sum of $S A_e$ over the used rows (sum of absolute values). The absolute value of any final coefficient is at most $W N^7 H B^2$ by the triangle inequality and the total masses of the three probability steps. The code chooses its base strictly above this integer. Final coefficients are nonnegative by cone preservation. Reading the fixed-width digits therefore recovers them exactly.

### Sign-preserving lower bounds

Let $R=2^{26}$ and $Q=R^2$. Rescale each exact left and right column and each entire residual matrix by its own positive factor so its maximum absolute entry is $Q$ (leave a zero object zero). Such scalings do not affect signs. Denote the rescaled objects by $\bar x,\bar y,\bar A$, with the 32 blocks side by side in $\bar A$. Use floors $X,Y,A$ and for the columns store indicators $I_x,I_y$ of nonzero remainders. Write $A^-=\min(A,0)$ entrywise. Since $\bar y\ge0$,
$$
Z=\left\lfloor\frac{AY+A^- I_y}{Q}\right\rfloor
   \le \frac{\bar A\bar y}{Q}.
$$
Thus it suffices that $\bar x^t Z\ge0$. Each use of flooring is towards minus infinity, also for negative entries.

`lower_image` evaluates this bound with signed 64-bit operations. Decompose $A=R h+l$, $Y=R u+v$ by arithmetic right shift and masking. Low parts are in $[0,R)$, high parts have absolute value at most $R$. The exact floor is
$$
 h u + \left\lfloor
 \frac{h v+l u+\lfloor(l v+A^- I_y)/R\rfloor}{R}
 \right\rfloor .
$$
Products here are matrix products. Each product sum has 384 terms and absolute partial sums at most $384Q$, including $A^- I_y$. The inner sum is bounded by $768Q$, the next by $768Q+768R+1$, and the full result by $384Q+768R+770$. All are below $2^{62}$. In particular taking absolute values of $Z$ is safe.

For the coarse test use $X_c=\lfloor X/2^{23}\rfloor$ and $Z_c=\lfloor Z/k\rfloor$ for $k=1+\lfloor\max |Z|/2^{29}\rfloor$ computed separately per column. Let $E$ record a nonzero remainder of $\bar x/2^{23}$, from both the discarded bits and $I_x$. Then
$$
 \frac{\bar x^t Z}{2^{23}k}\ge X_c^t Z_c+E^t\min(Z_c,0).
$$
Both coarse operands have absolute entries at most $2^{29}$, giving the bound $12(2^{58}+2^{29})<2^{62}$ on all partial sums and their combination. For every negative coarse bound at the last depth the checker requires
$$
 X^t Z+ I_x^t\min(Z,0)\ge0
$$
using ordinary Python integers. This is still a lower bound for $\bar x^t Z$. If any test is inconclusive the program stops. No floating-point value is involved in this survival test.

## The survival probability after a finite start

Let $U$ be the random wet set after 18 steps from a single site and let $\bar U$ reverse the order of its 19 possible sites. Reflection exchanges the two coordinate directions and preserves the law of future bonds. Conditional on $U$, either orientation gives a valid lower bound, so
$$
\theta(p)\ge \mathbb{E}\max\{1-q(U),1-q(\bar U)\}.
$$
We can choose the larger number separately for each seed because no information about later bonds enters the choice.

`seed_bound` computes the distribution by replacing bits from high to low. To grow from $m$ sites to $m+1$, append a high dry parent. At position $i=m,\ldots,0$, all higher bits record children and all lower bits still record parents. For each fixed setting of the other bits, let $x,y$ be the masses for old bit $i=0,1$ respectively and $j$ the old bit at $i-1$ (zero off the left end). The two new numerators are
$$
z=H\left(xP_0(j)+yP_0(j+1)\right),\qquad H(x+y)-z.
$$
This is exact marginalization over the discarded parent. Its other child, at $i+1$, has already been processed using different incoming bonds. The denominator gains a factor $H$ per position. Each row is checked for nonnegativity and total mass.

The mass table numbers sites by bit position from the low bit up. The matrix evaluation reads the same integer from the high bit down, so it sees the reversed word first. Both orientations enter the maximum and their order is immaterial. The split in `seed_bound` assumes at least two generations. It is called only at 18.

Each 19-bit word with zero padding has 23 five-bit windows, including all that can meet the support. Write the product as $A_L A_R$ split after 11 windows. The left input consists of the first 11 sites, the right input of the last 12, with four shared bits. For each prefix cache the scaled row $\ell=S^{11}(\mathbf{1}^t-\mathbf{1}^t A_L)$ using the singleton recurrence. For each suffix cache $v=S^{12} A_R o$ by applying the matrices in reverse window order. The integer numerator of $1-q(U)$ is
$$
S^{23} - S^{11}\mathbf{1}^t v + \ell v.
$$
A vector of support length $k$ fits in length $\max(9,k+3)$ after an update, by the stencil. The row and column have implicit zeros beyond their stored lengths, so only their common indices contribute to the dot product. All seed calculations use unbounded integers. The final strict comparison after clearing denominators gives
$$
\mathbb E\max\{1-q(U),1-q(\bar U)\} > 16517/50000 = 0.33034 .
$$
Thus the upper endpoint follows. Monotonicity in $p$, by using one uniform random variable per bond, gives the stated interval together with Part I.

## Earlier survival calculations

The proof and verifier adapt the Apache-2.0 work in [RickyDash's five-bit implementation](https://github.com/RickyDash/open-math-agents/tree/0982160637a5398f43dffdeeddce3474bca8c887/evidence/physics/oriented-bond-percolation-threshold-square-lattice/RickyDash-1), including the common-exposure argument and initial coefficients. The common tail, conductances, cone and Toeplitz correction come from [rongou's proposal](https://github.com/lefttosolve2/open-math-agents/pull/295318). The two-generation method and earlier grouping build on [TheMemeticist](https://github.com/lefttosolve2/open-math-agents/pull/273163) and [Ajaypal260](https://github.com/lefttosolve2/open-math-agents/pull/286076). Other earlier proposals include #260597, #263658, #268288 and #294635.
