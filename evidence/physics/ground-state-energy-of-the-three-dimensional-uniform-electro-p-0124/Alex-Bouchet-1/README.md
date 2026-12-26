# Ground-state energy of spin-balanced jellium at $r_s=1$

**Proposed interval in Hartree per electron**

$$
 0.50338082\ \le\ \varepsilon\ \le\ 0.61171315 .
$$

This is progress on [the certified problem](https://lefttosolve.com/physics/p/ground-state-energy-of-the-three-dimensional-uniform-electro-p-0124). The width is $0.10833233$, still above $10^{-4}$. Both bounds use fixed density and exactly $N/2$ electrons of each spin. The lower estimate bounds the liminf. The trial estimate bounds the limsup along a sequence of symmetric closed shells and hence the thermodynamic limit specified in the problem. No finite-size fit or numerical estimate of the actual energy is used.

The previous pending [PR 377196](https://github.com/lefttosolve2/open-math-agents/pull/377196) claimed $[0.50334577,0.61201147]$. Both endpoints are recomputed here. The present upper endpoint includes a correction to the density power in the far tail of $M_{22}$. The earlier claims are used only for comparison.

## What changes

* On the lower side, a symmetric matrix mixes the three components of each pair creation row without changing its orthogonality to the density row. Each matrix has its own norm check. The pair-momentum cutoffs, the chemical potential and the zero-mode coefficients are changed with these matrices.
* On the upper side, retain correlations between terms in the eighth moment, bound the Palm variance and its mean together, and use the half-space sign of a difference of radial Gaussians. The coefficients in the moment and Palm estimates are derived below.
* Integrate $E_2$ and the absolute third spatial moment with Gaussian formulas. Use the monotonicity of a radial convolution for exchange. Split each lune into rings and integrate the unscreened angular dependence exactly before applying a weighted Jensen inequality to the screening factor. Refine the three-ball calculation and both radial meshes.

## Sources and license

Modified by Alex-Bouchet with Codex (gpt-6), Apache-2.0. Code and proof sections are adapted from the following open contributions. The original implementation for both stages and all fixed base witness data come from [nobody519, PR 377196](https://github.com/lefttosolve2/open-math-agents/pull/377196), [commit fe9c4c06](https://github.com/nobody519/open-math-agents/commit/fe9c4c065e94e27a291dad4fe6779f1fcc78b405), program blob c8aa40610a3fc05366af61daff96bc54d2b83194. That revision includes the signed compact smearing, optimized multichannel data, the four-Gaussian trial, the corrected projector series and tail estimates, and the outward arithmetic.

The lower argument and its verification notes adapt [green87945, PR 371787](https://github.com/lefttosolve2/open-math-agents/pull/371787), including the use of pair rows, radial primitives and polynomial enclosure. The upper calculation builds on [laurilehtinen, PR 375873](https://github.com/lefttosolve2/open-math-agents/pull/375873) and [toasty-sunbeam, PR 371791](https://github.com/lefttosolve2/open-math-agents/pull/371791). The underlying arguments, data and cumulant expansions are due to [chelindos-eng, PR 369666](https://github.com/lefttosolve2/open-math-agents/pull/369666), [jjoshua2, PR 352629](https://github.com/lefttosolve2/open-math-agents/pull/352629) and [detochenko, PR 350635](https://github.com/lefttosolve2/open-math-agents/pull/350635). The following sections give the bounds used here, including changes to those sources.

## Analytical lower bound

The starting points are detochenko's density-wave estimate (#350635, Theorem A) and the signed smearing and zero-mode refinement of jjoshua2 (#352629). We give the details to specify all constants. Use Hartree units, the torus $\Lambda$ of side $L$, volume $V=L^3$, and $n=N/V=3/(4\pi)$. Write $\int_k$ for the measure $d^3k/(2\pi)^3$ in momentum space, or $s^2 ds/(2\pi^2)$ after angular averaging. The corresponding torus notation is $V^{-1}\sum_k$ with $k\in(2\pi/L)\mathbb Z^3$.

### A signed smearing with nonnegative Coulomb remainder

Take real weights $w_j$ with sum one and radii $r_j>0$. Let $\rho$ be the sum of these weights times the respective unit-mass uniform ball densities. Its Fourier transform is real,
$$
 \eta(q)=\sum_j w_j\,j_0(r_j|q|),\qquad
 j_0(x)=3(\sin x-x\cos x)/x^3,\qquad j_0(0)=1 .
$$
For $v_1=\rho*\rho*|\cdot|^{-1}$ we have $\widehat v_1(q)=4\pi\eta(q)^2/|q|^2\ge0$. Write $W(x)=1/|x|-v_1(x)$. The signed radial density of $\rho*\rho$ is $D(s)$, including the radial Jacobian. For each ordered pair of balls of radii $a,b$, set $m=\max(a,b)$, $l=|a-b|$, $u=a+b$. Its contribution to $D(s)/s$, before multiplying by the two weights, is
$$
 \begin{cases}
 3s/m^3,&0\le s\le l,\\
 3(u-s)^2(s^2+2us-3l^2)/(16a^3b^3),&l<s<u,\\
 0,&s\ge u .
 \end{cases}
$$
Indeed multiply their intersection volume by $4\pi s$ and divide by the two ball volumes. For partial overlap the two cap heights are $a-(s^2+a^2-b^2)/(2s)$ and $b-(s^2+b^2-a^2)/(2s)$, and a cap of height $h$ on radius $a$ has volume $\pi h^2(a-h/3)$.

The spherical average of $1/|x-y|$ over $|y|=s$ is $1/\max(|x|,s)$ by direct angular integration. Thus
$$
 rW(r)=\int_r^\infty(s-r)\frac{D(s)}s\,ds,
$$
a compactly supported piecewise polynomial. Because the weights may have either sign, we check nonnegativity directly. The checker integrates the polynomial pieces backwards, verifies total mass one, and on each subinterval linearly rescaled to $[0,1]$ writes the degree-$d$ power coefficients $p_k$ in the Bernstein basis with coefficients $\sum_{k\le j}p_k\binom jk/\binom dk$. These identities follow by expanding $(x+(1-x))^{d-k}x^k$. Nonnegative coefficients suffice since the basis functions are nonnegative. Subdivision only replaces one required inequality by both child inequalities.

Integrating the larger ball's potential $(3/m-r^2/m^3)/2$ over the smaller ball gives the self coefficient. Expanding $\eta(q)$ to second order at zero gives the background coefficient:
$$
 C_{\rm self}=\frac{v_1(0)}2
 =\frac12\sum_{i,j}w_i w_j
 \left[\frac{3}{2m_{ij}}-\frac{3\min(r_i,r_j)^2}{10m_{ij}^3}\right],
 \qquad
 C_{\rm back}=\frac n2\int W(x)\,d^3x
 =\frac3{10}\sum_j w_j r_j^2 ,
$$
where $m_{ij}=\max(r_i,r_j)$ and $j_0(x)=1-x^2/10+O(x^4)$.

The periodic neutral interaction uses the mean-zero Green function $\varphi_L$ with Fourier coefficients $4\pi/|q|^2$ for $q\ne0$, and self term $N\xi_L/2$ with $\xi_L=\lim_{x\to0}(\varphi_L(x)-1/|x|)$. Subtracting the mean-zero periodic $v_1$ from $\varphi_L$ gives the periodization of $W$ minus $V^{-1}\int W$. In a sufficiently large box there are no image terms near zero, so the mean-zero periodic $v_1$ at zero equals $\xi_L+2C_{\rm self}+V^{-1}\int W$. Discard the nonnegative periodization of $W$ on pairs. Completing the square for the periodic $v_1$ cancels the Ewald self term, and the pair and diagonal means together cost $N^2\int W/(2V)$. Therefore
$$
 H_N\ge \mathcal T+\frac1{2V}\sum_{q\ne0}\widehat v_1(q)b_q^\dagger b_q
       -N(C_{\rm self}+C_{\rm back}),
 \qquad b_q=\sum_j e^{iq\cdot x_j},
$$
with $\mathcal T$ the kinetic energy. The $v_1$ Fourier series converges absolutely since $\eta(q)=O(|q|^{-2})$ at infinity.

### One-body commutators

Let $f_{i\alpha},g_{i\alpha},h_{i\alpha}$ be real continuous piecewise affine functions of momentum magnitude on $[0,T]$, extended by zero above $T$. No sign conditions are imposed. Require
$$
 2\sum_\alpha\int_k f_{i\alpha}^2<1\quad\text{for each }i.
$$
Let $c(q)$ be a real unit vector and $\beta(q)\in[0,1]$, piecewise constant on finitely many radial shells. Take $\beta=0$ beyond the cutoff. Define
$$
 \kappa_i(s,t)=\sum_\alpha(f_{i\alpha}(s)g_{i\alpha}(t)+h_{i\alpha}(s)f_{i\alpha}(t)),
 \qquad \kappa_q=\sum_i c_i(q)\kappa_i.
$$
For a normalized $N$-particle state $\Psi$, write expectations as angle brackets. With spin label $\sigma$ and occupation $n_{k\sigma}=a^\dagger_{k\sigma}a_{k\sigma}$, set
$$
 A_{q,i}=\sum_{k,\sigma}\kappa_i(|k|,|k+q|)a^\dagger_{k+q,\sigma}a_{k\sigma},\qquad
 A_q=\sum_i c_i(q)A_{q,i}.
$$
The same sum with coefficient one gives $b_q$. From $\{a_r,a_s^\dagger\}=\delta_{rs}$ and $\{a_r,a_s\}=0$ the commutators $[b_q^\dagger,A_q]$, $[A_q^\dagger,A_q]$ are respectively
$$
 \sum_{k,\sigma}\kappa_q(|k|,|k+q|)^j(n_{k\sigma}-n_{k+q,\sigma}),\qquad j=1,2.
$$
Call their expectations $M_q,B_q$, and let $\alpha_q=\|A_q^\dagger\Psi\|^2$, $X_q=\|b_q\Psi\|=\|b_q^\dagger\Psi\|$. The latter equality holds because $b_q$ is multiplication. Thus
$$
 |M_q|\le X_q(\sqrt{\alpha_q+B_q}+\sqrt{\alpha_q}),
 \qquad
 \beta(1-\beta)(\sqrt{\alpha_q+B_q}+\sqrt{\alpha_q})^2
 \le \alpha_q+\beta B_q
$$
by Cauchy–Schwarz. With $w(q)=\sqrt{8\pi\beta(1-\beta)}\,\eta(q)/|q|$ it follows from $2xy\le x^2+y^2$ that
$$
 \tfrac12\widehat v_1(q) X_q^2\ \ge\ w(q) M_q-\beta(q)B_q-\alpha_q .
$$
This holds also for either sign of $\eta$, at its zeros and at $\beta=0,1$. We can sum only on the bounded support of the test functions, dropping other nonnegative density energies.

### Local row and zero Fourier mode

The unit vector inequality gives $\alpha_q\le\sum_i\|A_{q,i}^\dagger\Psi\|^2$. For each row $i$ suppress the index and put
$$
 F_{\alpha\sigma}(x)=V^{-1/2}\sum_k f_\alpha(|k|)e^{ik\cdot x}a_{k\sigma},
 \qquad
 Z(x)=\sum_{\alpha,\sigma}(F^\dagger_{\alpha\sigma}G_{\alpha\sigma}-F_{\alpha\sigma}H_{\alpha\sigma}^\dagger),
$$
with $G,H$ defined in the same way. Anticommuting $F$ and $H^\dagger$ changes only a spatial constant. Thus $\int_\Lambda e^{-iq\cdot x}Z(x)\,dx=A_{q,i}^\dagger$ for $q\ne0$. The zero coefficient is
$$
 Z_0=\sum_{k,\sigma,\alpha}\big[f_\alpha(g_\alpha+h_\alpha)n_{k\sigma}-f_\alpha h_\alpha\big].
$$
By Parseval, extending the nonnegative row costs over all nonzero momenta gives $\int_\Lambda\|Z(x)\Psi\|^2dx-\|Z_0\Psi\|^2/V$. For a real number $a_i$ use $\|Z_0\Psi\|^2/V\ge2a_i\langle Z_0\rangle-Va_i^2$ by completing the square. The operator row $(F^\dagger,-F)$ times its adjoint is the scalar $2V^{-1}\sum_{\alpha,k}f_\alpha^2\le1$ for sufficiently large boxes by the strict continuum bound. Consequently
$$
 \int_\Lambda\|Z(x)\Psi\|^2dx\le
 \sum_{k,\sigma,\alpha}
 [g_\alpha^2\langle n_{k\sigma}\rangle+h_\alpha^2(1-\langle n_{k\sigma}\rangle)]
$$
by applying the row to $(G\Psi,H^\dagger\Psi)$ and using spatial orthogonality.

### Radial reduction and filling

Define
$$
 C_g(s)=\sum_{i,\alpha}g_{i\alpha}(s)^2,\quad
 C_h(s)=\sum_{i,\alpha}h_{i\alpha}(s)^2,\quad
 Z_a(s)=\sum_{i,\alpha}a_i f_{i\alpha}(s)(g_{i\alpha}(s)+h_{i\alpha}(s)),
$$
$$
 C_H=\int_k C_h+2\sum_{i,\alpha}a_i\int_k f_{i\alpha}h_{i\alpha}
            +\tfrac12\sum_i a_i^2 .
$$
For each $s,t$ let $K(s,t)$ denote
$$
 \int_{|s-t|}^{s+t}
 \left[
 \sum_i\kappa_i(s,t)c_i(q)\sqrt{8\pi\beta(q)(1-\beta(q))}\,\eta(q)
 -q\beta(q)\sum_{i,l}\kappa_i(s,t)\kappa_l(s,t)c_i(q)c_l(q)
 \right]dq,
 \qquad I(s)=\int_0^T t[K(s,t)-K(t,s)]\,dt .
$$
The radial one-body energy is
$$
 \lambda(s)=s^2/2-C_{\rm self}-C_g(s)+C_h(s)+2Z_a(s)+I(s)/(4\pi^2s)
$$
for $0<s\le T$, and $s^2/2-C_{\rm self}$ beyond. Indeed the coefficient produced by the two commutators at $k$ is the momentum sum divided by $V$ of $w\kappa_q-\beta\kappa_q^2$ at $(|k|,|k+q|)$ minus its value at $(|k-q|,|k|)$. After changing to $t=|k\pm q|$, $q\,dq=st\,|d\cos\theta|$ gives precisely $I(s)/(4\pi^2s)$ with the radial measure. This coefficient is bounded even near zero by the original three-dimensional integral. The sums converge uniformly in external momentum on the support. A ball $|q|\le r$ contributes $O(r^2)$ uniformly to both integral and lattice sum by the $C/|q|$ majorant and counting lattice shells, omitting $q=0$. Outside this ball there are bounded derivatives off finitely many spheres, whose lattice boundary cubes have total volume $O_r(1/L)$ uniformly under translation. Let $L$ tend to infinity and then $r$ to zero. Other compact momentum sums use ordinary Riemann convergence.

Summing these estimates gives a total energy lower bound $\sum_{k,\sigma}\lambda(|k|)\langle n_{k\sigma}\rangle-2VC_H-NC_{\rm back}-o(V)$. For $\mu<T^2/2-C_{\rm self}$, use $\sum\langle n_{k\sigma}\rangle=N$ and $0\le\langle n_{k\sigma}\rangle\le1$ and take the thermodynamic limit. With $Y(s)=s(\mu-\lambda(s))$, this gives
$$
 \varepsilon\ge\mu-C_{\rm back}
 -\frac2n\left[C_H+\frac1{2\pi^2}\int_0^T s\,Y(s)_+\,ds\right].
$$
The factor two counts the spins. This is a lower bound in the required balanced sector, without imposing a Fermi sea or any prescribed occupations.

### Symmetric mixing in the pair creation rows

Here we change the pair construction of green87945. Fix the density-row index $i$ and suppress it. Use one group $J$ containing all three channels and a real symmetric matrix $M=M_i$. Set $\widetilde F_{\alpha\sigma}=\sum_\gamma M_{\alpha\gamma}F_{\gamma\sigma}$ and likewise $\tilde f=Mf$. The original density row keeps $F$. Symmetry is essential to the following orthogonality identity. Require $d_J\sum_{\alpha}\int_k\tilde f_\alpha^2<1$. Write
$$
 B=(F_{\alpha\sigma}^\dagger,-F_{\alpha\sigma})_{\alpha,\sigma},
 \qquad \xi=(G_{\alpha\sigma}\Psi,H_{\alpha\sigma}^\dagger\Psi)_{\alpha,\sigma},
 \qquad B\xi=Z\Psi.
$$
For each spin take a row $D_{J,\sigma}$ supported on its second slots only, with entries $\sqrt{d_J}\,\widetilde F_{\alpha\sigma}^\dagger$. By the canonical anticommutation relations,
$$
 D_{J,\sigma} B^\dagger
 =-\frac{\sqrt{d_J}}2\sum_{\alpha,\gamma} M_{\alpha\gamma}
 \{F_{\gamma\sigma}^\dagger,F_{\alpha\sigma}^\dagger\}=0,\qquad
 D_{J,\sigma}D_{J,\sigma}^\dagger
 \le \frac{d_J}{V}\sum_{\alpha,k} \tilde f_\alpha(|k|)^2\le 1
$$
for sufficiently large boxes by strictness and Riemann convergence. The two spins use disjoint slots. Stacking $B$ and all these rows gives a contraction, since its product with its adjoint is block diagonal and bounded by the identity. Thus the previous upper bound on $\int_\Lambda\|Z\Psi\|^2 dx$ may be decreased by
$$
 \sum_{J,\sigma}d_J\int_\Lambda
 \Big\|\sum_{\alpha\in J}\widetilde F_{\alpha\sigma}^\dagger(x)H_{\alpha\sigma}^\dagger(x)\Psi\Big\|^2dx.
$$
This uses none of the separate zero Fourier mode saving, which was a subtraction from the integral of $\|Z\Psi\|^2$.

Write
$$
 L_J(s,t)=\sum_{\alpha\in J}
 [\tilde f_\alpha(s)h_\alpha(t)-h_\alpha(s)\tilde f_\alpha(t)] .
$$
For one spin the Fourier coefficient of the pair creator with total momentum $p$ (integral against $e^{ip\cdot x}$) is
$$
 P_p^\dagger=\frac12\sum_k L_J(|k|,|p-k|)\,a_{k\sigma}^\dagger a_{p-k,\sigma}^\dagger .
$$
The half removes double counting. The fixed point $k=p/2$ contributes zero. For fixed $p$, distinct unordered pairs are disjoint, so their even monomials commute. For a single pair the commutator of annihilator with creator is $1-n_{k\sigma}-n_{p-k,\sigma}$. Consequently
$$
 \|P_p^\dagger\Psi\|^2\ge\langle[P_p,P_p^\dagger]\rangle
 =\tfrac12\sum_k L_J(|k|,|p-k|)^2
        (1-\langle n_{k\sigma}\rangle-\langle n_{p-k,\sigma}\rangle).
$$
Parseval gives $V^{-1}\sum_p\|P_p^\dagger\Psi\|^2$. Before applying the commutator bound, retain only $|p|>Q_J$ for a chosen cutoff. This is legitimate because each norm square is nonnegative, regardless of the signs of the commutators. After substitution, exchange $k$ and $p-k$ in one occupation term. Both spin copies contribute to the constant term, whereas the coefficient at a given spin occupation comes from one copy.

Restoring all groups and row indices, put
$$
 R(s)=\sum_{i,J}d_{iJ}\int_t L_{iJ}(s,t)^2 p_{Q_{iJ}}(s,t),\qquad
 p_Q(s,t)=\frac{((s+t)^2-Q^2)_+-((s-t)^2-Q^2)_+}{4st},
$$
where now $\int_t=\int_0^T t^2\,dt/(2\pi^2)$. The fraction is the angular proportion with $|\mathbf s+\mathbf t|>Q$ since the cosine of the angle is uniform on $[-1,1]$. Values on zero radii can be defined by angular averaging directly. The discrete expression uses $V^{-1}\sum_{k'}$ and $\mathbf 1_{\{|k+k'|>Q\}}$ instead. It converges uniformly in the external lattice momentum on the bounded support, since the exceptional spheres have uniformly bounded area and the integrands are bounded with bounded derivatives off them. Hence the gain in the **total energy** is bounded below by
$$
 V\int_s R(s) - \sum_{k,\sigma}R(|k|)\langle n_{k\sigma}\rangle - o(V).
$$
Thus use $\lambda(s)-R(s)$ and $C_H-\tfrac12\int_s R(s)$ in place of $\lambda(s)$ and $C_H$ in the filling bound. In particular $Y(s)$ increases by $sR(s)$ **before** taking the positive part. No assumed occupations enter this step.

For radial integration write
$$
 J_Q(s,t)=\tfrac12\left[((s+t)^2-Q^2)_+-((s-t)^2-Q^2)_+\right],\qquad
 K_{iJ}(s)=\int_0^T t\,L_{iJ}(s,t)^2 J_{Q_{iJ}}(s,t)\,dt.
$$
Then $sR(s)=\sum d_{iJ}K_{iJ}(s)/(4\pi^2)$ and the subtraction from $C_H$ is $\sum d_{iJ}\int_0^T sK_{iJ}(s)\,ds/(16\pi^4)$. If the knots and $Q$ align with a common mesh, at an aligned $s$ the integrand is piecewise polynomial of degree at most five in $t$ on that mesh. The three-point Gauss rule is exact there. More generally $K_{iJ}$ has degree at most eight on each open mesh cell in $s$. Split $t$ at the original knots and moving lines $t=Q-s,s-Q,s+Q$. Their order inside the interval changes only at mesh boundaries. The joint polynomial degree is at most seven and integration with affine limits adds at most one.

### Parameters and final inequality

For each $i=1,2,3$ take one group consisting of all three $\alpha$ and $d_J=2$. Use the three rows of PAIR_DATA, divided by $10^{11}$, in the order $M_{11},M_{22},M_{33},M_{12},M_{13},M_{23}$. The code applies the shell integral below a second time to the integer matrix times the original field ordinates, multiplying by the squared row scale and dividing by $10^{22}$. This verifies each mixed norm strictly by exact rationals. The three pair cutoffs are $183h,197h,89h$, where $h=0.0199912$ is the mesh spacing (distinct from the functions $h_{i\alpha}$). In the program the array K at the outer nodes sums the three $K_{iJ}$ without their common factor two. Denote the new radial argument by $Y_*(s)=s(\mu-\lambda(s)+R(s))$. The bound evaluated below is

$$
 \varepsilon\ge \mu-C_{\rm back}-
 \frac{2}{n}\left[
 C_H-\underbrace{\frac{1}{4\pi^2}\int_0^T s\,[sR(s)]\,ds}_{\text{pair credit}}
 +\underbrace{\frac{1}{2\pi^2}\int_0^T s\,(Y_*(s))_+\,ds}_{\text{filling loss}}\right].
$$

The program sets $\mu=2.680699074794-C_{\rm self}$ and $a=(0.001293066340,0.000531242582,-0.000106239537)$. The tabulated functions are divided by $10^8$ and interpolated linearly in radial momentum. Both $g,h_{i\alpha}$ are also multiplied by $b=1$. Each $f$ row is rescaled as specified below. The piecewise constants $\beta$ are the stored integers divided by $10^9$, and $c$ is the indicated integer vector divided by its Euclidean norm, with nonzero norm and $0\le\beta\le1$ checked. The retained pairs can have momentum beyond the support of the density-wave weights, and are integrated all the way to $2T$ in pair momentum.

## Certification of the lower endpoint

### Normalization

A shell with integer endpoints $A,A+D$ has physical radii $h(A+D x)$ for $x\in[0,1]$. In the square of a linear interpolant the three moments required are
$$
 60\int_0^1(A+Dx)^2 x^j\,dx
 =60A^2/(j+1)+120AD/(j+2)+60D^2/(j+3),
 \qquad j=0,1,2.
$$
All divisions here are exact in integers. Multiply the integrated squares by the shell length in mesh units and the common factor $h^3/(60\cdot 2\pi^2\cdot 10^{16})$. This computes the three initial row norms and the unscaled $C_h$ integral. Use the lower endpoint of $\pi$ in those positive expressions. The code takes a downward multiple of $10^{-12}$ for each $f$ scale via integer square root and rechecks strict normalization exactly. It uses polarization for $\int f h_{i\alpha}$ and interval division by $\pi^2$ for the signed cross term. Thus in the final calculation CH is an enclosure of an **upper surrogate** for $C_H$. The unscaled squared-norm component uses the rational upper estimate, scaled by $b^2$.

### Arithmetic conventions

The tests assume ordinary IEEE-754 binary64 arithmetic with gradual underflow and conventional sums and dot products of the displayed terms in any order (FMA is also safe). Invalid operations, division by zero and overflow are set to raise. Rationals are bracketed by comparing with the exact binary value and adjusting by one neighbor if necessary. The integral data loaded as binary64 integers are exactly representable, with squared norms evaluated using Python integers. Machin's identity $\pi=16\arctan(1/5)-4\arctan(1/239)$ with successive alternating partial sums brackets $\pi$. Square root endpoints are checked by outward squaring, widening separately for very small arguments.

The interval type V uses adjacent outward neighbors for elementary operations. With $u=2^{-52}$ and $\gamma_m=mu/(1-mu)$, accumulation errors are bounded by $\gamma_m$ times the sum of absolute terms, by expanding the products of the elementary rounding factors. The upper bound on the sum of magnitudes is itself inflated using $1/(1-\gamma_m)$. For a nonnegative dot of length $k$ use $m=4k+20$, and for cumulative or ordinary sums of $k$ elements use $m=k+4$. Positive and negative parts give general matrix products and prefixes. The auxiliary $2^{-900}$ covers accumulated additive underflows (fewer than $10^6$ terms in any one reduction, with error per operation at most $2^{-1074}$ in addition to the relative bound). The other operations of V widen individually.

For the dense panel calculations only, Ball represents a centre $x$ and absolute radius $r$. Conversion uses the maximum distance of the computed centre to the endpoints rounded outwards. For the extra pair products each transformed field has modulus below 20 since the maximum absolute row sum of every mixing matrix is below two. The density derivatives are unchanged. The following bounds explain the constants.

* For basic operations include $2^{-50}$ times the absolute computed centre. This exceeds the error relative to the rounded result for normal values. For input radii $r,t$ add $r+t$ for sums and differences, or $|x|t+r(|y|+t)$ for a product.
* For a length-three dot product use the corresponding sum of product radii plus $2^{-47}\sum |xy|$, which dominates $\gamma_6\sum|xy|$. All radius calculations here combine nonnegative terms and have under 32 rounding steps on a path, so inflation by $1+2^{-40}$ covers downward rounding, including the inflation operation.
* For a signed sum of fewer than 4096 centres the allowance is $2^{-39}$ times their computed absolute sum, in addition to the sum of radii. This dominates $\gamma_{4096}$ and both positive sums are inflated by $1+2^{-36}$ before outward conversion to interval endpoints.
* Each of these three bounds includes a further absolute $2^{-850}$, more than enough for additive underflow. Within one bound at most 4096 terms are accumulated, with at most 32 local operations per term, and a local underflow in a radius sum before multiplication can be enlarged by at most $2^{128}$ (the only such factors are enclosed nodal fields of size at most 20 or their dot-product radii). For scale, all panel primitives are bounded by $2T\cdot6$ or $(2T)^2/2$, each original kernel by 600, the mixed pair kernel by 1200, and the other weighted factors by $20h$. Subsequent operations propagate the complete radius.

### Evaluating the signed charge transform

At $0\le x\le1.1$ the series of $j_0$ starts at 1 and successive signed terms are obtained by multiplying by $-x^2/(2k(2k+3))$ for $k\ge1$. Their magnitudes decrease, so the partial sums through 12 and 13 bracket the value. Otherwise the lower endpoint is checked to exceed 1. Reduce by an integer multiple of $\pi/2$, checking the absolute reduced argument is below 1. The chosen integer need not be optimal. Evaluate sine through degree 25 and cosine through 24 with absolute Lagrange remainders bounded by $1/26!$ and $1/25!$, then use the quadrant to recover the two functions. This proves the primitive table bounds below without relying on library trigonometric rounding.

### Primitive tables and the nodal quadrature

Use $d=h/8$. For each primitive, tabulate values at integer multiples of $d$ from zero to $2T$ using prefix sums. A full table interval is inside one transfer cell, and any derivative jump at its boundary is irrelevant to the integral. The quadratic primitives integrate $q\beta c_i c_j$ directly. The pair primitive $\tfrac12(q^2-Q^2)_+$ is explicit. For the linear primitives the code integrates $\eta$ before multiplying by the constant factor on that cell. Its sixth derivative is bounded by 1 using the checked sixth absolute charge moment. The three-node Gauss error is therefore at most $d^7/2016000$ per step before multiplication. Signed prefix sums are computed as differences of two nonnegative prefix sums with separate outward bounds.

For the four Gauss points needed below, evaluate each primitive at a general argument by degree-8 Lagrange interpolation on its own $h$-cell from the nine table values. The primitives are extended evenly using the absolute table index. No interpolant crosses a change of formula in its interior. The quadratic and pair primitives are interpolated exactly apart from interval arithmetic. For $\Phi_i$, the ninth derivative has modulus at most 3, so even the crude bound $3h^9/9!$ on the interpolation error suffices. The routine adds this pad to all three kinds of primitive.

For a fixed radial node $s=(8m+r)d$, $0\le r<8$, write $t=(8j+x)d$ with $0\le j<952$ and $0\le x\le8$. Split this panel at the distinct sorted values in $\{0,r,8-r,8\}$. Each subpanel stays within fixed cells for both $s+t$ and $s-t$. In fact on an open subpanel $(l,u)$ their cell indices in units of $h$ are respectively
$$
 m+j+\lfloor(r+l)/8\rfloor,\qquad
 m-j+\lfloor(r-u)/8\rfloor .
$$
Thus for each residue and subpanel the fractional offsets at the quadrature points are independent of $m,j$, allowing reuse of the interpolated tables. The factors $f,g,h$ in $t$ are affine there, so $t\kappa_i\kappa_j\Delta_{ij}$ and $tL^2J_Q$ have degree at most five. The four-node Gauss rule is exact for them.

For a smooth subpanel of length $a$, the $n$-point Gauss error bound is $a^{2n+1}(n!)^4\sup|F^{(2n)}|/((2n+1)((2n)!)^3)$. This follows by integrating the remainder of Hermite interpolation at the nodes and using the squared norm of the monic shifted Legendre polynomial. For the remaining terms $t k\Phi_i$, $|k|\le600$, $|\partial_t k|\le60000$ by the six-product formula. The first three derivative bounds of $tk$, beginning at order zero, are $20\cdot600$, $600+20\cdot60000$, and $2\cdot60000$, with higher orders zero. Derivatives of $\Phi_i(s+t)$ and $\Phi_i(|s-t|)$ through order eight starting at order six have modulus at most 3. Using $\sum a^9\le20h^8$, Leibniz's rule gives the nodal error in $I$ bounded by
$$
 \frac{(4!)^4}{9(8!)^3}\,20h^8\cdot3\cdot2\cdot2\cdot3\,
 [20\cdot600+8(600+20\cdot60000)+28\cdot2\cdot60000]<1.35\cdot10^{-13}.
$$
The discrete factors count the three modes, two orientations, two primitive arguments and the derivative bound. The primitive evaluation errors are already included separately in the interval node values.

### Radial interpolation without a curvature majorant

Here $Y$ denotes the updated function $Y_*$ in the final inequality. Put $h=0.0199912$. There are 150 radial shells ending at $T=952h=19.0316224<20$, and 180 momentum-transfer cells ending at $1102h$. All their edges are integer multiples of $h$. Divide the outer radial integral into 952 intervals $[mh,(m+1)h]$. In each, interpolate the updated $Y(s)=s(\mu-\lambda(s)+R(s))$ at the nine equally spaced points $s_i=(m+i/8)h$, $0\le i\le8$. At zero use the continuous extension and at $T$ use the value from inside. The following argument controls the interpolation remainder even though the primitives have derivative jumps.

Write $\Phi_i(x)=\int_0^x c_i(q)\sqrt{8\pi\beta(q)(1-\beta(q))}\,\eta(q)\,dq$ and $\Phi_{ij}(x)=\int_0^x q\beta(q)c_i(q)c_j(q)\,dq$. Consider **one primitive at a time**, with argument $s+t$ or $|s-t|$, in each term of $I(s)$. Cut $0\le t\le T$ at the radial shell edges and at the boundaries of the primitive's pieces. For $s+t$ the moving cuts are $q_j-s$ of slope $-1$. For $|s-t|$ they are $s\pm q_j$ of slope $+1$, including $s$ itself. Here $q_j$ includes zero and the end of the support, beyond which the primitive is constant. Within the open outer interval no two distinct moving cuts in this single list cross and none can cross a fixed edge, because every possible crossing with a fixed edge is a multiple of $h$. There are at most $150+2\cdot180+1<520$ pieces. On a piece $[a(s),a(s)+w(s)]$, change variables to $t=a(s)+u w(s)$, $0\le u\le1$. At fixed $u$, the width $w$, the argument $q$ and $t$ are affine in $s$, with all three slopes of modulus at most one. In particular the sign of the slope of a moving boundary in each list ensures $|q'|\le1$. The integral uses the factor $w$; pieces which shrink to zero at endpoints pose no problem.

On this parametrization each kernel $k=\kappa_i(s,t)$ or $\kappa_i(t,s)$ has degree at most two. The quadratic primitive $\Phi_{ij}$ has degree at most two on each piece. Hence $wt k_i k_j\Phi_{ij}$ has degree at most eight, and the local kinetic and one-body terms in $Y$ have degree at most three. Each term in $sR(s)$ has degree at most eight by the aligned pair argument above. These parts have zero ninth derivative. For a linear primitive $\Phi_i$, its first derivative on each transfer cell is a constant of modulus at most 3 times the signed charge transform $\eta$. For every integer $d\ge1$, $|\eta^{(d)}|\le\sum_r |m_r|r^d\le1$ by the characteristic-function representation and the checked first absolute moment with radii $r<1$ and weights $m_r$. Thus at fixed $u$ every derivative of $\Phi_i(q)$ of order 2 through 9 has modulus at most 3.

Here are explicit Taylor-coefficient bounds around an arbitrary interior $s$, at fixed $u$. Each radial function on the piece has absolute value at most 10 and slope in $s$ of modulus at most 1000 (also for a function of $t$, since $|t'|\le1$). Each $k$ sums six products. Summed over the pieces, the absolute Taylor coefficients of $wt k$ are bounded coefficient by coefficient by $6P$, where
$$
 P(x)=(20+520x)(20+x)(10+1000x)^2.
$$
Indeed the widths at the expansion point sum to $T<20$ and their absolute slopes sum to at most 520. Multiplying coefficients, integrating over $u$ and counting three modes, two orientations and two primitive arguments gives
$$
 \frac{|I^{(9)}|}{9!}\le 3\cdot2\cdot2\cdot6\cdot3
 \sum_{j=0}^4\frac{[x^j]P(x)}{(9-j)!}
 =\frac{85916144525}{21}<4.1\cdot10^9.
$$
The piece formulas extend one-sided to the outer endpoints, and give the continuous values of $I$ there. Differentiation used only finite sums and smooth integrands on fixed compact $u$ intervals.

For $s_i\le s\le s_{i+1}$, $\prod_{j=0}^8|s-s_j|\le(h/8)^9(i+1)!(8-i)!\le(h/8)^9 8!$. By the interpolation remainder theorem the exact nodal interpolant $p$ of $Y$ thus satisfies
$$
 |Y-p|\le \frac{4.1\cdot10^9}{4\pi^2}\left(\frac{h}{8}\right)^9 8! < 1.61\cdot10^{-11}.
$$

### Positive part in Bernstein form

Use $x=(s-mh)/h$ on an outer interval. Convert the nine nodal values to Bernstein coefficients of degree 8 by inverting the matrix $[B_{8,j}(i/8)]_{i,j=0}^8$ in rational arithmetic, where $B_{8,j}(x)=\binom8j x^j(1-x)^{8-j}$. This matrix is nonsingular by uniqueness of interpolation. Enclose signed matrix products with the computed nodal intervals, and add the uniform remainder to each upper coefficient (the basis sums to one). Subdivision by the de Casteljau recursion preserves an upper polynomial, since every step is a convex combination. On each resulting interval $[l,r]$ with upper coefficients $b_j$, the nonnegative Bernstein basis gives
$$
 (Y(s))_+\le\sum_{j=0}^8 (b_j)_+ B_{8,j}\left(\frac{s-l}{r-l}\right).
$$
Integrate this bound with the radial factor $s$. Each basis function contributes $(r-l)((9-j)l+(j+1)r)/90$, by the elementary beta integral. Sum these contributions and divide by $2\pi^2$. Thus a possible zero crossing inside any cell needs no numerical root selection.

For tighter bounds the first four bisections are applied to **all** cells. The program composes the de Casteljau maps with the inverse nodal matrix over the rationals before converting their entries to intervals. For each of the 16 subcells this yields the same interpolant restricted to the subcell, with less interval overestimation. The code adds $2\cdot10^{-11}$ to the updated $Y$ coefficients there and bisects up to eight more times when their upper endpoints have mixed signs. The pair credit instead integrates $sR(s)$ against the same radial weight using its signed coefficients, without clipping or a remainder pad, by the polynomial exactness above.

---

## Variational upper bound

We adapt the Apache-2.0 arguments in lefttosolve2/open-math-agents PRs
[#350635](https://github.com/lefttosolve2/open-math-agents/pull/350635)
(detochenko, trial state and projection process),
[#369666](https://github.com/lefttosolve2/open-math-agents/pull/369666)
(chelindos-eng, separated remainders and eighth cumulant),
[#352629](https://github.com/lefttosolve2/open-math-agents/pull/352629)
(jjoshua2, real singular vectors),
[#371791](https://github.com/lefttosolve2/open-math-agents/pull/371791)
(toasty-sunbeam, exchange and density splitting),
[#375873](https://github.com/lefttosolve2/open-math-agents/pull/375873)
(laurilehtinen, Gaussian screening), and
[#377196](https://github.com/lefttosolve2/open-math-agents/pull/377196)
(signed cross term, Palm estimate, three-ball derivative and sixth cumulant).
We give the reduction here, including a different eighth-moment estimate.

### The finite state and energy identity

Put $n=3/(4\pi)$, $\nu=n/2$, $k=(9\pi/4)^{1/3}$ and
$\int_q=\int_{\mathbb R^3}d^3q/(2\pi)^3$. In the box use $V^{-1}\sum_q$
over $q\in(2\pi/L)\mathbb Z^3$, with transforms
$\widehat f(q)=\int_\Lambda e^{-iqx}f(x)\,dx$. The periodic potential
$v_L$ has coefficients $v(q)=4\pi/|q|^2$ for $q\ne0$, zero at zero.
On the centered cube $v_L(z)=|z|^{-1}+O(L^{-1})$ uniformly by scaling
the unit torus Green function after removing its Coulomb singularity.
The Ewald self term per electron is $O(L^{-1})$.

Fill all integer points in a ball of increasing integer radius, calling
their number $M$. Set $V=L^3=M/\nu$ and $N=2M$ exactly. The corresponding
physical momenta form a symmetric closed shell $B$ of limiting radius $k$.
Write $P$ for its projector, $Q=1-P$ and $\Phi$ for its normalized Slater
determinant, chosen real by pairing opposite waves. We use the same letters
for continuum limits. By ball volumes and Fourier transformation,
$$
 P(z)=3\nu\,\frac{\sin t-t\cos t}{t^3},\quad t=k|z|,\qquad
 S(q)=\frac{3x-x^3}{2},\qquad x=\min(1,|q|/(2k)).
$$
Here $P_L(z)=V^{-1}\sum_{p\in B}e^{ipz}$ and
$S_L(q)=M^{-1}\#\{p\in B:p+q\notin B\}$.
Under the density $|\Phi(Y)|^2=\det[P_L(y_i-y_j)]/M!$ of down spins,
$\rho_q=\sum_j e^{-iqy_j}$ has mean zero and
$\mathbb E|\rho_q|^2=M S_L(q)$ at $q\ne0$, by the two-point determinant.
Different modes are orthogonal by translation invariance.

Use the positive rational tuples $c_i,b_i$ and $a_G$ specified by
C_FRAC, B_FRAC and A_G_FRAC in the certificate. Set
$$
 a_i=1/(2b_i^2),\qquad U(r)=\sum_i c_i e^{-a_i r^2},\qquad
 u(q)=\widehat U(q)=\sum_i I_i e^{-|q|^2/(4a_i)},\quad
 I_i=c_i(\pi/a_i)^{3/2}.
$$
Periodize $U$ by summing its images. With $w(x)=-\sum_j U(x-y_j)$
and $R=P-iQ$, take
$$
 \Psi(X,Y)=\Phi(Y)\left[R^{\otimes M}
        e^{i\sum_j w(x_j)}\Phi\right](X).
$$
The bracket is a normalized determinant for every $Y$, symmetric as a
function of the down labels. This smooth unit vector is antisymmetric in
each spin species and belongs to the prescribed sector. Its conditional
up projector is $G=Re^{iw}Pe^{-iw}R^*$. Put
$\Delta=G-P$, $D(x)=\Delta(x,x)$, $\rho=\sum_j\delta_{y_j}$.

The reference product of free seas has limiting energy per electron
$e_{\rm HF}=3k^2/10-3k/(4\pi)$ by integrating $p^2/2$ over the two
balls and subtracting $\nu\int_q v(q)(1-S(q))/n$ for exchange.
For up spins $R$ commutes with the kinetic energy. The phase adds
$\nu\mathbb E\int|\nabla w|^2/2$ since the reference current vanishes.
For down spins the mixed derivative term vanishes by reality of $\Phi$
and normalization of the bracket. Differentiating the phase with respect
to one $y_j$ gives the mean square of $\sum_i\nabla U(x_i-y_j)$ under
the free up sea. The mode variance above gives the same total increment
as for up spins. Together the change per volume is
$\int_q \nu^2 q^2 S_L(q)u(q)^2$ in box notation.

The down marginal is unchanged. The two-point determinant of $G$ gives
the potential change
$$
 \mathbb E\left[\langle\rho,v_L D\rangle+\tfrac12\langle D,v_L D\rangle
 -\iint v_L(x-x')P(x-x')\operatorname{Re}\Delta(x,x')\,dx\,dx'
 -\tfrac12\iint v_L(x-x')|\Delta(x,x')|^2\,dx\,dx'\right],
$$
where brackets use convolution. We bound the two exchange terms below.

### Density expansion

Write $X_z=w(x)-w(x-z)$ and $K=e^{iw}Pe^{-iw}-P$ with kernel
$P(z)(e^{iX_z}-1)$. Its diagonal is zero. Expanding $\Delta=RKR^*$
in blocks therefore gives for real $\psi$
$$
 \int\psi D=-2\operatorname{Re}\big[(1+i)\operatorname{Tr}(P\psi QKP)\big].
$$
Split $K=K_1+K_2^{\rm op}+K_3^{\rm op}$ by the factors
$iX_z,-X_z^2/2,r_3(X_z)$, where $r_3(t)=e^{it}-1-it+t^2/2$.
Write $D=\ell+m_2+m_3$ accordingly. Since $QK_1P=iQwP$,
$\widehat\ell(q)=-2\nu S_L(q)u(q)\rho_q$. Set $m=m_2+m_3$ and
$\psi=v_L*(\rho+\ell)$, with $\widehat\psi(q)=v(q)s_L(q)\rho_q$,
$s=1-2\nu S u$. The certificate verifies $0<s\le1$ in the limit.
The kinetic increment and the first two direct terms with $D=\ell$
have combined limit per volume
$$
 E_2=\int_q \left(\nu^2 q^2 S u^2-2\nu^2 v S^2 u+2\nu^3 v S^3 u^2\right).
$$
There remain $\mathbb E\int\psi m$ and
$\mathbb E\langle m,v_L m\rangle/2$.

Let $q_1+q_2+q_3=0$, all nonzero, and write $S_i=S(q_i)$, $u_i=u(q_i)$.
For the three balls with centers $0,-q_1,-q_1-q_2$ let $V_3$ be the
common volume in the momentum measure. Define
$$
 \eta=\sum_i S_i-2+2V_3/\nu.
$$
In the box let $o_i=M(1-S_{L,i})$ and let $t$ count the common points.
The three-point determinant including coincidences gives
$\mathbb E\rho_{q_1}\rho_{q_2}\rho_{q_3}=M-\sum o_i+2t=M\eta_L$.
Indeed a single repeated point gives $M$, pair coincidences give
$-\sum o_i$, and only the two three-cycles survive for distinct points.
The same count occurs in the quadratic density. The trace for this part is
$\operatorname{Tr}(P\psi Q(w^2P-2wPwP))$. Symmetrizing the two transfers
counts
$$
 \sum_{p\in B,\ p+q_1+q_2\notin B}
 (1-1_B(p+q_1)-1_B(p+q_2))=M-o_3-(o_1-t)-(o_2-t),
$$
since reflection interchanges the intermediate momenta. Hence for $q\ne0$
$$
 \widehat m_2(q)=V^{-1}\sum_{q_1+q_2=q}g(q_1,q_2)\rho_{q_1}\rho_{q_2},
 \qquad g=\nu\eta_L(q_1,q_2,-q)u_1u_2 .
$$
Terms with a zero incoming transfer vanish by the count. We obtain
$$
 E_3=\lim V^{-1}\mathbb E\int\psi m_2
    =\nu^2\int_{q_1}\int_{q_2}v(q_3)s(q_3)u_1u_2\eta^2.
$$
From $o_i+o_j-M\le t\le o_l$ for every permutation,
$|\eta|\le \sum S_i-2\max S_i\le\min S_i$. These bounds apply also
in the box.

### Three-ball refinement

Here $a,b,c$ denote the side lengths between the three centers.
At fixed $a,b$, for $c<2k$ and a nondegenerate triangle,
$$
 \partial_c\eta=S'(c)f\left(
 \frac{(a^2+b^2-c^2)c}
 {\sqrt{(4a^2b^2-(a^2+b^2-c^2)^2)(4k^2-c^2)}}\right),
 \quad f(\sin\theta)=\frac{2\theta+\sin(2\theta)}{\pi}
 \quad (|\theta|\le\pi/2),
$$
with $f$ clipped to $\pm1$ outside $[-1,1]$. For $c\ge2k$ the derivative
is zero. To see the formula, put the endpoints of side $c$ at
$(\pm c/2,0,0)$ and the third center at $(l,d,0)$, $d>0$.
Move the right center by rotation about the third, at unit rate of
increase of $c$. The velocity field is divergence-free, tangent to the
third ball and has first component $1-y/d$. The boundary of the moving
ball inside the left ball lies in the left half-space. Apply the divergence
theorem to the intersection of the moving and third balls in that half-space.
The derivative of the ordinary triple volume is minus the flux through
the common disk region in the bisector plane. This follows by integrating
the normal velocity on the moving spherical patch, since edges have zero
surface measure.

The two disks have centers $0,d$ along $y$ and radii $\rho_*=\sqrt{k^2-c^2/4}$
and $\sqrt{k^2-l^2}$ (empty if $|l|>k$). Their chord has ordinate
$y_*=(a^2+b^2-c^2)/(4d)$. The flux equals the area of the first disk above
$y_*$, since the first moments about the respective centers of its upper
segment and the other disk's lower segment cancel. In fact they are
$\pm 2(\rho_*^2-y_*^2)^{3/2}/3$ when the circles intersect. For nested
or disjoint disks the flux is the full first area or zero, by the same
linear velocity field. Dividing by the full area gives $(1-f(y_*/\rho_*))/2$,
and the two-ball overlap loses the full area per unit $c$. Using
$2cd=\sqrt{4a^2b^2-(a^2+b^2-c^2)^2}$ proves the formula. Continuity
covers degenerate endpoints.

For $a\le b\le c$ the derivatives in $a,b$ are nonnegative. Starting at
$a=c-b$ gives $\eta\ge S(c-b)+S(b)-S(c)\ge0$ by concavity of $S$.
For a grid box with separate $b,c$ bins, increase $a,b$ to their bin
tops, raising $b$ first. For equal bins first raise $b$ to $c$, increase
the equal sides together to their top, then raise $a$. These moves remain
triangles and preserve the derivative signs. At fixed upper $a,b$ start
at $c=\min(a+b,4)$ with $\eta=S(a)+S(b)-S(c)$, since the middle ball
contains the extreme lens in the collinear case and $4>2k$ otherwise.
Integrating a lower bound for $\partial_c\eta$ backwards bounds $\eta$
above on each included subinterval, taking the larger endpoint of the
linear upper bound. The fallback $f\ge-1$ is valid even at singularities.

### Phase moments and the direct remainder

For fixed $z$ put $h=h_z$, $h_z(u)=U(u-z/2)-U(u+z/2)$.
Then $X_z=\sum_j h_z(x-z/2-y_j)$ has the law of $\sum_j h(y_j)$ by
symmetry. All its odd moments vanish. Set
$$
 K_{2j}=\tfrac12\iint P(v-v')^2(h(v)-h(v'))^{2j}\,dv\,dv'
       =\tfrac12\|\operatorname{ad}_h^j P\|_{\rm HS}^2,\qquad v_2=K_2.
$$
Write $H\ge\|h\|_\infty$, and take $\omega\ge\|QhP\|_{\rm op}^2$.
We prove the bounds
$$
 \begin{aligned}
 \mathbb E X_z^2&=v_2,\\
 \mathbb E X_z^6&\le F_6=15v_2^3+15v_2 K_4+K_6,\\
 \mathbb E X_z^8&\le F_8=105v_2^4+210v_2^2 K_4+35K_4^2
             +28v_2 K_6+8\omega K_6+8H^2 K_6 .
 \end{aligned}
$$

In this calculation only, uppercase letters denote real rectangular
blocks, lowercase their transposes, $[W]=\operatorname{Tr}W$, and norms
are Hilbert–Schmidt unless indicated. Tilt the probability by
$e^{\theta X_z}$ and normalize. This multiplies every occupied orbital
by $e^{\theta h/2}$ before orthonormalization, so the new projection is
$P_\theta$ onto $e^{\theta h/2}\operatorname{Ran}P$. Suppress $\theta$
and put
$$
 Y=QhP,\quad \mathcal L Z=QhQ Z-ZPhP,\quad
 A=\mathcal L Y,\quad B=\mathcal L A,\quad D=\mathcal L B,\quad
 T_j=[(yY)^j],\quad Z_0=\|Ay\|^2+\|yA\|^2,\quad t_0=[AyAy].
$$
The log moment generating function $\kappa$ has $\kappa'=[hP_\theta]$.
Differentiating the span and using $P_\theta^2=P_\theta$ gives
$P_\theta'=(Y+y)/2$. In the frame transported by $(Y-y)/2$ this gives
$(PhP)'=yY$, $(QhQ)'=-Yy$, $Y'=A/2$ and
$(\mathcal L Z)'=\mathcal L Z'-YyZ-ZyY$. In particular
$$
 A'=B/2-2YyY,\qquad B'=D/2-3(AyY+YyA)+2YaY.
$$
Here $\mathcal L$ is self-adjoint on rectangular matrices. On alternating
products it differentiates factors with a minus sign on transposes,
by telescoping the intermediate terms. For instance
$\langle B,YyY\rangle=\langle A,\mathcal L(YyY)\rangle=Z_0-t_0$.
Starting with $\kappa''=[Yy]$ and differentiating gives
$$
 \kappa^{(4)}=\|A\|^2-2T_2,\qquad
 \kappa^{(6)}=\|B\|^2-13 Z_0+4t_0+16T_3 .
$$
At zero tilt, the blocks of $\operatorname{ad}_h^2P$ are $2yY,-2Yy$
on the diagonal and $A,a$ off it. The third commutator has lower-left
block $B+4YyY$ and diagonal blocks $3(yA-aY)$ and $3(Ya-Ay)$.
Taking norms gives
$$
 v_2=\|Y\|^2,\quad K_4=\|A\|^2+4T_2,\quad
 K_6=\|B\|^2+17Z_0-26t_0+16T_3 .
$$
Thus $\kappa^{(4)}=K_4-6T_2$ and
$\kappa^{(6)}=K_6-30(Z_0-t_0)$. Since $2|t_0|\le Z_0$ by Cauchy–Schwarz,
$\|B\|^2\le K_6$. The sixth-moment formula follows by expanding
$e^\kappa$.

For clarity, the eighth derivative identity used here can be reproduced
by the following intermediate steps. Put $U_0=AyY+YyA$, $W=YaY$,
$d_0=\langle D,U_0\rangle$, $e_0=\langle D,W\rangle$,
$u_0=[AaAa]$, $p_0=[AbAy]$, $z_0=[AaBy]+[AbYa]$,
$b_1=[BbYy]+[ByYb]$, $b_2=[ByBy]$,
$L_1=[AaYyYy]+[AyYyYa]$, $L_2=[AyAyYy]$, $L_3=[AyYaYy]$.
The product rule above gives
$$
 \begin{aligned}
 \kappa^{(7)}={}&[Bd]-19([AyYb]+[AbYy])+8[AyBy]+136[AyYyYy]-22[AaAy],\\
 \kappa^{(8)}={}&\|D\|^2-\tfrac{25}2d_0+6e_0-\tfrac{27}2b_1
 -\tfrac{23}2z_0-36p_0+2b_2-11u_0\\
 &+128[ByYyYy]+169L_1+56L_2+198L_3-272T_4 .
 \end{aligned}
$$
In the last line use
$D'=\mathcal L D/2-4(ByY+YyB)+5(AaY+YaA)-6AyA-2YbY$
and $\langle B,\mathcal L D\rangle=\|D\|^2$.
The trace of a commutator vanishes. The alternating
product rule and self-adjointness of $\mathcal L$ give
$$
 z_0=u_0+p_0,\quad d_0=b_1-z_0+2p_0,\quad e_0=z_0-b_2,
 \quad [ByYyYy]=L_1+L_3-2L_2 .
$$
Explicitly, the first identity comes from $[\,\mathcal L(AyAa)\,]=0$
with $\mathcal L$ on a square block interpreted as a commutator.
The other three follow from
$\langle B,\mathcal L U_0\rangle$, $\langle B,\mathcal L W\rangle$
and $\langle A,\mathcal L(YyYyY)\rangle$, respectively. Substitution yields
$$
 \kappa^{(8)}=\|D\|^2-2\langle D,13U_0-2W\rangle
 -34u_0-32p_0+297L_1-200L_2+326L_3-272T_4.
$$

Now $|p_0|\le\|B\|\|AyA\|\le\|B\|\sqrt{\omega u_0}$ by Schatten
Hölder with exponents $4,\infty,4$. Thus $-34u_0-32p_0\le8\omega K_6$.
The lower-left block of the fourth commutator is $D+7U_0-10W$.
Completing a square and using $\|C-F\|^2\le2\|C\|^2+2\|F\|^2$
bounds the first two terms by
$$
 2K_8+2\|20U_0-12W\|^2-\|13U_0-2W\|^2 .
$$

Choose a real singular value decomposition $Y=\operatorname{diag}(\sigma_i)$
in these two spaces, padding by zeros for rectangular blocks. Reflection
commutes with $P,Q$ and anticommutes with $h$. Thus $yY$ preserves parity
and we choose right singular vectors of definite parity. For $\sigma_i>0$
the corresponding left vector has opposite parity. Since $A$ preserves
parity, $A_{ii}=0$ at every such index. This holds in every finite box.

For $x=\sigma_i^2+\sigma_j^2$, $w=\sigma_i\sigma_j$, we have
$(U_0)_{ij}=x A_{ij}$ and $W_{ij}=w A_{ji}$.
Adding $297L_1-200L_2+326L_3$ to the two squared norms with their
coefficients above gives precisely
$$
 \sum_{ij}\big[(928x^2+16w^2)A_{ij}^2-1008xw A_{ij}A_{ji}\big].
$$
Indeed $L_1,L_3$ have diagonal coefficients $x^2-2w^2,w^2$ and $L_2$
has mixed coefficient $xw/2$ after pairing $i,j$.
Only $i\ne j$ matters, so $x\le v_2$, $x^2\le2T_2$.
For each pair put $p=w/x$ and
$r=2A_{ij}A_{ji}/(A_{ij}^2+A_{ji}^2)$, omitting zero contributions.
Then $0\le p\le1/2$, $|r|\le1$, and
$$
 928+16p^2-1008pr\le210+840(1-pr)
$$
because $16p^2-168pr\le88$. Summing gives at most
$420T_2\|A\|^2+840v_2(Z_0-t_0)$.

Finally the eighth moment is
$105v_2^4+210v_2^2\kappa^{(4)}+35(\kappa^{(4)})^2+
28v_2\kappa^{(6)}+\kappa^{(8)}$. Relative to using $K_4,K_6$, the
fourth- and sixth-cumulant terms save
$1260T_2(v_2^2-T_2)+420T_2 K_4+840v_2(Z_0-t_0)$.
This absorbs the preceding sum because $v_2^2\ge T_2$.
Dropping $-272T_4$ and using $K_8\le4H^2K_6$ proves $F_8$.

Both $v_2$ and $\sqrt{K_4}/2$ dominate $\|QhP\|_{\rm op}^2$. Thus
one can use $v_2$ or $(t+K_4/t)/4$ for any $t>0$. In the continuum,
$H=\sum c_i\min(1,|z|\sqrt{2a_i/e})$ works by the Gaussian gradient
bound. Use these choices after passage to the limit, or add the vanishing
image error on bounded $z$ in a box.

Define $X_j=\int P(z)^2F_j(z)\,dz$ for $j=6,8$. The mode variance gives
$$
 \lim 2V^{-1}\mathbb E\|P\psi Q\|^2
   =\phi_2=16\nu^2\int_0^\infty \frac{s(q)^2 S(q)^2}{q^2}\,dq .
$$
Write $K_3^{\rm op}=K_e+iK_o$ with real symmetric and antisymmetric
parts, bounded in absolute value by $|P|X_z^4/24$ and $|P||X_z|^3/6$.
The density trace uses $K_e-K_o$ since both traces are real. Each
off-diagonal block has at most half the full squared norm by transposition.
Cauchy–Schwarz therefore bounds $\mathbb E\int\psi m_3$ per volume by
$$
 R_o+R_e=\sqrt{\phi_2 X_6}/6+\sqrt{\phi_2 X_8}/24
$$
in the limit.

### Direct self-energy of the density correction

For any symmetric complex statistic $F$ of a rank $r$ projection process,
$$
 \operatorname{Var}F\le\mathbb E\sum_j|F(Y)-F(Y\setminus y_j)|^2 .
$$
Here is a short proof. Given $y_1=y$, the other points have projection
$\Pi_y=\Pi-|e\rangle\langle e|$, $e=\Pi(\cdot,y)/\sqrt{\Pi(y,y)}$,
by the determinant Schur complement. Let $\mathcal E$ be the sum of
expected conditional variances given all but one label. Induction on
$r$ gives $\mathbb E\operatorname{Var}(F\mid y_1)\le(r-1)\mathcal E/r$.
On centered symmetric statistics the adjoint of conditioning on $y_1$
maps $g$ to $r^{-1}\sum_j g(y_j)$. Its squared operator norm is at most
$1/r$ by the two-point determinant, since the subtracted kernel
$|\Pi(x,x')|^2$ is positive semidefinite (a sum of rank-one products).
Variance decomposition gives $\operatorname{Var}F\le\mathcal E$ for
$r>1$, with equality at rank one. Measuring each conditional second
moment about the value after deletion proves the assertion.

For a complex linear statistic with multiplier $f$, the same determinant
gives variance $\|(1-\Pi)f\Pi\|^2$. After conditioning, splitting the
new complement into $1-\Pi$ and the line $e$ bounds the variance by
$$
 \|(1-\Pi)f\Pi\|^2+\|\Pi f^*e\|^2-|\langle e,fe\rangle|^2 .
$$

At fixed $q\ne0$ take $F=\widehat m_2(q)$, whose expectation is zero.
By translation set the deleted point at zero, up to a common phase.
Write $g_k=g(q-k,k)$, $G_\pm=V^{-1}\sum_k(\pm g_k)_+$,
$G_*=G_++G_-$, $d=G_+-G_-$. Deletion removes
$d+2\sum_{\rm remaining} f(y_j)$ with $f(x)=V^{-1}\sum_k g_k e^{-ikx}$.
Since $g_0=0$ the conditional mean of that sum is $-a$,
$a=\langle e,fe\rangle$ real. Its unconditioned variance is
$K_*=V^{-1}\sum_k\nu S_L(k)g_k^2$.
In the plane-wave basis $e=P(\cdot,0)/\sqrt\nu$ has constant coefficient
$1/\sqrt M$ on $B$. Each Fourier coefficient of $P f^* e$, multiplied
by $\sqrt M$, is a partial sum of $g_k/V$ in $[-G_-,G_+]$.
The mean of these real numbers is $a$, so
$\|P f^*e\|^2\le da+G_+G_-$ from $x^2\le dx+G_+G_-$.
Consequently
$$
 V^{-1}\mathbb E|\widehat m_2(q)|^2
 \le\nu\big[4(K_*+da+G_+G_--a^2)+(d-2a)^2\big]
 =\nu(4K_*+G_*^2).
$$
In the limit $G_*=\int_p|g(q-p,p)|$ and
$K_*=\int_p\nu S(p)g(q-p,p)^2$. Thus the second-order part costs
at most
$$
 M_{22}=\frac1{\pi n}\int_0^\infty \nu(4K_*+G_*^2)\,dq
$$
per electron.

For the third-order part put $F_z(x)=r_3(X_z)$ and
$c(q)=V^{-1}\int P(z)^2\mathbb E|\widehat F_z(q)|^2\,dz$.
The density trace gives
$\widehat m_3(q)=-2\sum_{p\in B,\ p+q\notin B}(K_e-K_o)_{p+q,p}$.
After Cauchy–Schwarz extend the sum of squares to all $p$.
The mixed terms cancel by $p\mapsto-p-q$ (transpose), so one may replace
$K_e-K_o$ by $K_e+iK_o$. Parseval in $p$ now yields
$\mathbb E|\widehat m_3(q)|^2\le4M S_L(q)c(q)$. The cost per electron
is bounded by $V^{-1}\sum_{q\ne0} v(q)S_L(q)c(q)$.
Parseval in $q$ and $|r_3(t)|\le|t|^3/6$ give
$V^{-1}\sum c(q)\le X_6/36+o(1)$.

We also need a uniform cap. Use $|r_3'(t)|\le C|t|$, $C=63/50$.
This follows from the quadratic Taylor bound for $|t|\le2$, from
$|r_3'(t)|^2\le t^2+2|t|+4$ for $|t|\ge7$, and the certificate's
interval check in between. Apply the deletion inequality to
$\widehat F_z(q)$, centered for $q\ne0$. At one deletion write
$X_z=X'+h$ with $h$ the removed translate. Integrating the derivative
along the segment and using Cauchy–Schwarz with weight $|h|$ bounds
the squared deletion by
$$
 C^2\|h\|_1\int |h|(X'^2+X'h+h^2/3).
$$
With $p=P^2/\nu$, the conditional mean of $X'$ is $-p*h$.
The linear variance bound gives $\mathbb E_y X'^2\le K_2+p*h^2$.
Retain the sign of the mixed term when passing to the continuum.
There
$$
 \int |h|(p*h^2)-\int |h|h(p*h)\le\int |h|^3 .
$$
Indeed, symmetrizing the left integrand against $p(x-y)$ gives zero
for equal signs of $h(x),h(y)$ and $ab(a+b)\le a^3+b^3$ otherwise,
where $a=|h(x)|$, $b=|h(y)|$. The sign of $h_z$ is the sign of
$x\cdot z$ by radial decrease. For each fixed $x$, the opposite
half-space has $p(x-\cdot)$ mass at most $1/2$ by evenness. Thus
uniformly for nonzero $q$,
$$
 c(q)\le C^2\bar c+o(1),\qquad
 \bar c=\nu\int P(z)^2\|h_z\|_1
 \left(K_2\|h_z\|_1+\tfrac43\|h_z\|_3^3\right)\,dz .
$$
Since $vS\le3\pi/(kq)$, filling the smallest momenta first under the mass
and cap constraints gives the upper cost
$$
 M_{23}=\frac{3}{4\pi k}(C^2\bar c)^{1/3}
                \left(\frac{\pi^2 X_6}{6}\right)^{2/3}.
$$
Equivalently, bound $1/q$ by $(1/q-1/Q)_++1/Q$ and optimize $Q$.
The two costs combine as $(\sqrt{M_{22}}+\sqrt{M_{23}})^2$ by the
triangle inequality for the mean-square Coulomb form.

### Exchange

The convolution operator with kernel $v_L P$ commutes with $R$.
Thus the term linear in $\Delta$ is unchanged on replacing $\Delta$
by $K$. Its integrand becomes $v_L P^2(1-\cos X_z)$, bounded after
division by volume and averaging by
$$
 J=\tfrac12\int P(z)^2K_2(z)|z|^{-1}\,dz
   =\int_q \nu S(q)u(q)^2 j_0(q)
$$
up to a vanishing error. Here $K_2(z)=2\nu\int_q S(q)u(q)^2(1-\cos(qz))$
and $\widehat{P^2}(p)=\nu(1-S(p))$. For $a\ge0$ define
$$
 v_a(p)=v(p)e^{-a^2p^2/2},\qquad
 j_a(q)=\nu\int_p v_a(p)(S(|p+q|)-S(p)).
$$
The convolution of the two decreasing radial functions $v_a$ and $1-S$
decreases radially by integration of intersections of balls. So $j_a$
increases from zero, and $j_a\le4\nu k/\pi$ by dropping the translated
overlap. For the one-dimensional evaluation let $T(t)=\int_0^t p S(p)\,dp$.
Angular averaging gives
$$
 j_a(q)=\frac{2\nu}{\pi}\int_0^{q+2k}
 e^{-a^2p^2/2}\left(\frac{T(p+q)-T(|p-q|)}{2pq}-S(p)\right)\,dp.
$$
Write the parenthesis as $D(p)$ and put $L_*=3/(4k)$.
Then $|D|\le1$, $|D'|\le2L_*$, $\operatorname{TV}(D')\le4L_*$.
Indeed for fixed directional cosine $\mu$, the radius
$r=(p^2+2pq\mu+q^2)^{1/2}$ has increasing derivative of modulus at most
one. The variation of $S'(r)r'$ is at most $2L_*$ on each monotone
branch by the product rule. There is one branch for $\mu\ge0$ and at
most two otherwise. Averaging then subtracting $S'$ proves the bound.
For $g=e^{-a^2p^2/2}$, $\int|g'|\le1$, $\int|g''|\le2a/\sqrt e$.
Thus $\operatorname{TV}((Dg)')\le8L_*+2a/\sqrt e$. The composite
midpoint error is at most the squared mesh times the derivative
variation divided by eight, by integration of the piecewise quadratic
Peano kernel whose maximum is the squared mesh divided by eight.

For the negative quadratic exchange use
$\phi_G(r)=\operatorname{erf}(r/(\sqrt2 a_G))/r\le1/r$ on the centered
cube. Its Fourier transform is $v_G=v_{a_G}$ by Gaussian convolution,
and $\phi_G\le\phi_G(0)=\sqrt{2/\pi}/a_G$. Define the squared seminorm
$$
 \mathcal N(F)^2=(2V)^{-1}\mathbb E\iint \phi_G(x-x')|F(x,x')|^2\,dx\,dx'.
$$
The exchange contribution per volume is at most $-\mathcal N(\Delta)^2+o(1)$.
For computing inner products one can use the periodic zero-mean kernel
with coefficients $v_G$ instead. Indeed subtract from $v_L$ the
periodization of $(1/r-\phi_G)$ and restore its mean. This difference
potential has Gaussian decay, so the resulting kernel equals
$\phi_G+O(1/L)$ on the centered cube. All kernels used here have
expected squared Hilbert–Schmidt norm $O(V)$ by the phase moments.

Put $A_j=R K_j^{\rm op} R^*$, including $A_1=QwP+PwQ$.
Unitarity gives $\mathcal N(A_3)^2\le\phi_G(0)X_6/72+o(1)$.
The plane-wave coefficient of $A_1$ at transfer $q$ is
$\widehat w(q)\chi_q(p)/V$, where $\chi_q(p)$ indicates that exactly
one of $p,p+q$ is occupied. Consequently
$$
 N_1=\lim\mathcal N(A_1)^2=\tfrac12\int_q\nu S(q)u(q)^2(2j_{a_G}(q)+I_{AB}(q)),
 \qquad
 I_{AB}=4\int_{p,p'\in\mathcal A(q)}v_G(p+p'+q),
$$
with $\mathcal A(q)=\{p\in B:p+q\notin B\}$ and product momentum measure.
In fact the bracket is $\int_p\int_{p'}v_G(p-p')\chi_q(p)\chi_q(p')$.
Replacing $\chi_q$ by $1_B(p)-1_B(p+q)$ gives $2j_{a_G}$ by the overlap
formula. The two opposite-lune terms change sign, yielding $I_{AB}$
after reflection $p'\mapsto-p'-q$.

To bound $I_{AB}$ below on a cell $[q_l,q_h]$, keep a subset of
$\mathcal A(q_l)$, which lies in every such lune since $p_z\ge-q_l/2$
along the transfer axis. Slice in $p_z$ and subdivide each annulus into
equal fractions of its squared-radius range. Denote the transverse radius
by $r$. Its square is conditionally uniform, so volumes and the moments
of $p_z,p_z^2,r^2,r^4$ reduce to polynomials of degree at most six on
slabs avoiding clipping points. If $r\ge r_0$ and $m=\mathbb E r^2$,
$$
 \mathbb E r=\sqrt m-\frac{\mathbb E(r-\sqrt m)^2}{2\sqrt m}
 \ge \sqrt m-\frac{\mathbb E r^4-m^2}{2\sqrt m(\sqrt m+r_0)^2}.
$$
For each pair of pieces and fixed relative azimuth $\theta$, apply
Jensen to the convex decreasing function $4\pi e^{-a_G^2 u/2}/u$ of
squared distance. The mean squared distance is
$A-B\cos\theta$ after azimuth reversal, with
$A=\mathbb E[(p_z+p'_z+q)^2+r^2+r'^2]$ and $B=2\mathbb E r\,\mathbb E r'$.
The identity $\mathbb E_\theta (A-B\cos\theta)^{-1}=1/\sqrt{A^2-B^2}$
follows by the tangent half-angle substitution. Jensen for the
exponential with weights proportional to $(A-B\cos\theta)^{-1}$ now
gives a lower bound of $4\pi e^{-a_G^2 d/2}/d$,
$d=\sqrt{A^2-B^2}$. An upper bound for $A$ at $q_h$ and a lower bound
for $B$ suffice since $p_z+p_z'+q\ge0$.

For twice the real inner product of $A_1,A_2$, the off-block parts of
$A_2$ carry factors $\pm i$ multiplying real kernels and drop out.
The remaining parts are $QwPwQ$ and $-PwQwP$. At fixed transfers
$q_1,q_2$, each part restricts its initial momentum to paths crossing
both boundaries in specified directions, hence to volume at most
$B_*=\nu\min(S_1,S_2)$. The other momentum has volume $A_*=2\nu S_3$.
The third density moment is the same real factor for both terms.
The absolute difference of the two nonnegative kernel integrals is
bounded by the larger. Integrating a decreasing radial function on
a set of given volume is maximized by a centered ball. Thus twice the
absolute real inner product has limiting upper bound
$$
 T_3^{\rm ex}=\nu\int_{q_1}\int_{q_2}u_1u_2u_3|\eta|
 \min\{A_*b_G(B_*), B_*b_G(A_*)\},
 \quad b_G(v)=\phi_G(0)\operatorname{erf}
       \left(a_G k(v/\nu)^{1/3}/\sqrt2\right).
$$
Here $b_G$ is exactly the ball integral of $v_G$. Projection onto
$A_1$ in the screened seminorm, followed by Cauchy–Schwarz for $A_3$,
therefore supplies the exchange credit
$$
 E_{\rm ex}=\left[\sqrt{N_1}
 -\frac{T_3^{\rm ex}}{2\sqrt{N_1}}-\sqrt{\phi_G(0)X_6/72}\right]_+^2
$$
when $N_1>0$. This expression increases with $N_1$.

### Passage to the limit and integral bounds

For bounded momentum arguments all shell intersections used above
converge to the corresponding volumes. Covering lattice points by their
mesh cubes bounds the volume discrepancy by the volume of a shrinking
neighborhood of finitely many sphere boundaries, uniformly under
translations on compacts. Also $S_L(q)\le C\min(|q|,1)$ at nonzero
lattice points by the shell of thickness $|q|$ plus one mesh.
The $q=0$ Coulomb modes are omitted. Removing a radius $\delta$ around
a singularity of order $|q|^{-2}$ costs $O(\delta)$ uniformly by lattice
shell summation. This applies also to the internal $v_G(p-p')$ in the
exchange integrals before rearrangement. Gaussian decay controls the
large momenta, with the remaining $\phi_2$ integrand bounded by
$C\min(|q|^{-2},|q|^{-4})$ in three dimensions. For $M_{23}$, truncate
first to $\delta\le |q|\le Q$ when replacing $S_L$ by $S$. The uniform
cap bounds the omitted small ball by $O(\delta^2)$ and the total mass
bounds the large tail by $O(Q^{-2})$.

In position space $P_L\to P$ locally uniformly and
$\int_\Lambda P_L^2=\nu=\int_{\mathbb R^3}P^2$ by Parseval. Thus the
mass outside a fixed large centered ball is uniformly small as $L$
increases. The periodized Gaussian differences have uniformly bounded
supremum and integral norms and converge locally with Gaussian tails for
bounded $z$. The same truncation gives convergence of $K_{2j}$ and the
signed convolutions in the deletion estimate by expansion, using
$\int P_L^2=\nu$ for terms supported in only one variable. Their uniform
bounds for all $z$ follow from these norms and
$|h(v)-h(v')|\le2\|h\|_\infty$. At $z=0$, $K_2(z)=O(|z|^2)$ uniformly
by bounded Gaussian gradient norms. These facts justify all position
integral limits, including $J$ and the continuum half-space estimate.

For clarity, the following bounds specify how the unbounded domains
are handled. For the triangle variables $a=|q_1|, b=|q_2|, c=|q_3|$,
angular integration replaces the double momentum measure by
$abc\,da\,db\,dc/(8\pi^4)$ on $|a-b|\le c\le a+b$,
and the inner measure at fixed $c$ by $ab\,da\,db/(4\pi^2 c)$.
In $K_*$ symmetrize $S$ to $(S(a)+S(b))/2$.
Put $I_j^*=\int_q u(q)^j$, $t_j(R)=\int_{|q|>R}u(q)^j$ in that measure.
The bounds $G_*\le\nu L_* c I_2^*$,
$K_*\le\nu^3(L_* c)^2 I_4^*$ follow by Cauchy–Schwarz. Omitting either
incoming radius beyond $R$ costs at most $2\nu\sqrt{I_2^* t_2(R)}$ and
$2\nu^3\sqrt{I_4^* t_4(R)}$, respectively.
For $c>2R$ one radius exceeds $c/2$, so
$K_*\le2\nu^3 I_2^*u(c/2)^2$ and $G_*^2\le4\nu^2 I_2^*t_2(c/2)$.
Hence the tail before the factor $1/(\pi n)$ in $M_{22}$ is at most
$$
 16\nu^4 I_2^*\int_R^\infty u(r)^2\,dr+
 \frac{8\nu^3 I_2^*}{2\pi^2}\int_R^\infty r^3 u(r)^2\,dr .
$$
For $E_3$ use $\eta^2/c\le L_*$ and the interval length at most $2b$
for $a>R$. For $T_3^{\rm ex}$ use $\int c\,dc=2ab$ over the triangle,
$u(c)\le u(0)$ and cost at most $\nu\phi_G(0)$. Double both for the
other incoming tail and use $\int_0^\infty b^2u(b)\,db=2\pi^2U(0)$.
All remaining one-dimensional Gaussian tails follow by integrating
$r^j e^{-\lambda r^2}$ by parts, with the $j=0$ tail bounded by
$e^{-\lambda R^2}/(2\lambda R)$.

For the phase integrals one may compute $K_{2j}$ by binomial expansion.
The pure terms equal $\nu\int h^{2j}$. Each mixed integral
$\iint P(v-v')^2 h(v)^l h(v')^{2j-l}$ equals
$\nu\int_q(1-S(q))\widehat{h^l}(q)\widehat{h^{2j-l}}(-q)$.
Gaussian products are again shifted Gaussians by completing the square,
and angular averaging of each phase gives $\sin t/t$. Also
$\|h_z\|_1=2\sum I_i\operatorname{erf}(|z|\sqrt{a_i}/2)$ by the
half-space sign. Along the positive axis write $z=|z|$. For the exact
cubic integral expand $h_z(v)^3$ into terms
$w\exp(-A|v|^2+mzv_3-Az^2/4)$ and integrate against
$\operatorname{sgn}(v_3)$. Completing the square gives each term's
contribution to $\|h_z\|_3^3$ as
$$
 w(\pi/A)^{3/2} e^{-(A-m^2/A)z^2/4}
 \operatorname{erf}\!\left(mz/(2\sqrt A)\right).
$$
The terms at $m,-m$ contribute equally by oddness. The signed integral
also defines its analytic continuation in $z$ with absolute value
bounded by the squared complex supremum norm of $h_z$ times its
complex $L^1$ norm.

For large $z=|z|$, the variance formula and integration by parts give
$$
 K_2\le 2\nu\int_q S u^2+
 \frac{2\nu}{\pi^2 z^2}\int_0^\infty(q S(q))'u(q)^2\,dq ,
$$
since the total variation of $qSu^2$ is at most twice the last integral.
Let $\Omega(z)=\int U(v)U(v-z)\,dv$, decreasing radially by Gaussian
convolution, $x=kz/2$. For $j=2,3$ the bound is
$$
 K_{2j}[h_z]\le2K_{2j}[U]+(2^{2j}-2)U(0)^{2j-2}
 \left(\nu(\Omega(z)+\Omega(z/2))+
 \left(\frac{k^3}{2\pi^2}\frac{1+x}{x^3}\int U\right)^2\right).
$$
Indeed expand the two translated differences. In each mixed term bound
all but one factor of each difference by $U(0)$, and each remaining
difference by the sum of its two nonnegative values. Equal-position
products give $\nu\Omega(z)$. For cross-products split
$|v-v'|\le z/2$ and its complement, using $\Omega(z/2)$ and the explicit
pointwise envelope for $P$, respectively. Finally
$\|h\|_1\le2\int U$, $\|h\|_3^3\le2\int U^3$.

Combining the estimates, the variational principle along the exact
balanced sequence, and the thermodynamic limit specified in the problem,
gives the claimed upper-bound functional
$$
 \boxed{\displaystyle
 \varepsilon\le e_{\rm HF}
 +\frac{E_2+J+E_3+R_o+R_e-E_{\rm ex}}{n}
 +(\sqrt{M_{22}}+\sqrt{M_{23}})^2 .}
$$

## Numerical certification of the upper endpoint

Use $\nu=n/2$, $n=3/(4\pi)$, $k_F=(9\pi/4)^{1/3}$ and the radial measure $q^2dq/(2\pi^2)$. Put $L=2k_F$, $x=\min(1,q/L)$, $S(q)=(3x-x^3)/2$. The potential is $U(r)=\sum_i c_i e^{-a_i r^2}$ with $a_i=1/(2b_i^2)$ and
$$
 c=(9394,16853,10533,2861)/10^5,\qquad
 b=(2764,6972,16058,42660)/10^4 .
$$
Thus $\widehat U(q)=\sum I_i e^{-b_i^2q^2/2}$ with $I_i=c_i(\pi/a_i)^{3/2}$. The exchange test uses $a_G=21/100$. All trial parameters are exact rationals. Mesh points chosen with floating arithmetic are used as exact binary numbers after checking ordering and endpoints.

### Line integrals

For the term $E_2$ integrate the following on the half line with measure $dq/(2\pi^2)$
$$
 \nu^2q^4S\widehat U^2+8\pi\nu^3S^3\widehat U^2-8\pi\nu^2S^2\widehat U .
$$
For each Gaussian rate $a$ define $M_j=\int_0^L q^j e^{-a q^2}dq$. Start at $\sqrt{\pi/a}\,\mathrm{erf}(L\sqrt a)/2$ and $(1-e^{-aL^2})/(2a)$ for $j=0,1$. Use
$$
 M_{j+2}=\frac{(j+1)M_j-L^{j+1}e^{-aL^2}}{2a}.
$$
The complete moments have the same formula with the boundary term zero and erf replaced by one. Expand $S^p$ by the binomial theorem on $[0,L]$. Add the complete moment minus its truncated value above $L$. This includes the Gaussian tails without a cutoff in $E_2$.

Write $s=1-2\nu S\widehat U$. The code verifies positivity of $s$ on the 100,000-cell mesh through 60 and in the remaining tail by monotonicity of $\widehat U$. It bounds $\phi_2=16\nu^2\int_0^\infty(sS/q)^2dq$ from above using the left endpoint of the decreasing ratio $S/q$, an upper bound on $s$ and the tail $1/60$. The limiting ratio at zero is $3/(4k_F)$.

By the convolution monotonicity proved in the exchange argument, use the right node for the upper estimate of $j_0$ and the left node for the lower estimate of $j_{a_G}$. The first left value is zero. Use 580 equal inner midpoint panels and 14,000 outer cells through 40. For the omitted $J$ tail use $j_0\le4\nu k_F/\pi$. In $N_1$ retain only nonnegative lower contributions, using 720 coarse cells through 18 for the inner lune.

For $q\in[q_l,q_h]$ restrict both internal momenta of the nonnegative $I_{AB}$ integrand to the lune for $q_l$. At axial coordinate $z$, use the inner and outer squared radii
$$
 u=\max(0,k_{F,+}^2-(z+q_l)^2),\qquad v=k_{F,-}^2-z^2
$$
with the certified low and high Fermi radii. Use only slabs where $z\ge-q_l/2$, the formula for $u$ has a single branch, and $0\le u\le v$ throughout. This gives a subset of the true lune for every $q$ in the cell. Slivers and the cells below the numerical cutoff for $q_l$ may be discarded. Conditional on $z$, squared transverse radius is uniform on $[u,v]$. Subdivide this interval into five equal rings. For a ring $[a,b]$ in squared radius the volume measure is $(b-a)dz/(8\pi^2)$ and the conditional second and fourth moments of radius are $(a+b)/2$ and $(a^2+ab+b^2)/3$. These and the first two axial moments require polynomials of degree at most six including the volume factor. Four-point Gauss is exact.

In a slab and ring write $m=\mathbb E r^2$ and take $a_0\le\inf r$ from the endpoint bounds on $u,v$. A lower bound on mean radius is
$$
 \mathbb E r\ge\sqrt m-\frac{\mathbb E r^4-m^2}
 {2\sqrt m\,(\sqrt m+a_0)^2}.
$$
Indeed $2\sqrt m(\sqrt m-\mathbb E r)=\mathbb E(r-\sqrt m)^2$. Express each squared difference through $r^2-m$.

Use the weighted azimuthal average derived above. Sum the unordered ring pairs with off-diagonal multiplicity two, their two volume factors and the multiplier four. The code checks that no fine cell overlaps more than two coarse ones and takes the smaller lower estimate when a boundary cuts a fine cell.

### Discrete triangle bounds

The three-ball argument uses bins of width $1/64$ through 4 with four equal backward integration substeps. The monotone segment lookup has angular spacing $\pi/16384$ and uses upper abscissae and lower ordinates. Each pair overlap dominates the triple overlap, so $\eta\le S(a)+S(b)-S(c)\le S(a)$ for sorted sides. This justifies the additional caps. For each third-side bin $[l,h]$ include every incoming rectangle that can meet the triangle inequalities. Symmetry gives multiplicity two away from the diagonal. Incoming weights $\int q\widehat U(q)^p\,dq$, $p=1,2$, are evaluated by Gaussian differences. Use the smallest of the overlap estimates above and the applicable table bound. The outgoing $1/q$ weight integrates to $\log(h/l)$ for $l>0$, while at zero use $\eta\le S(q)\le3q/(4k_F)$. Use the same linear bound whenever a convolution would divide by zero. The fine mesh is $1/256$ through 4 with increasing tail meshes through 40 on the incoming legs and 80 on the outgoing leg. For Gaussian tails of order $j$ and power $p$ use rate $b=p\min_i b_i^2/2$ and factor $(\sum I_i)^p$. With $w=e^{-bQ^2}/(2b)$ the tail moments obey $M_0\le w/Q$, $M_1=w$, $M_j=Q^{j-1}w+(j-1)M_{j-2}/(2b)$ for $j\ge2$ by parts.

### Phase quadrature

All one-dimensional Gauss nodes are proposals until bracketed by rational sign tests on the Legendre polynomial with disjoint intervals. The code controls the derivative over each bracket with $|P_m''|\le m^4$ by Markov's inequality twice and encloses the weights $2/((1-x^2)P_m'(x)^2)$. It checks positivity and the sum. For an analytic integrand bounded by $M$ on the Bernstein ellipse of parameter $\rho>1$ on a panel of half-width $a$, use the error
$$
 \frac{64}{15}\,a M\,\frac{\rho^{-2m}}{1-\rho^{-2}}.
$$
Indeed Chebyshev coefficients are bounded by $2M\rho^{-j}$ by the Laurent contour formula. Terms below $2m$ integrate exactly, odd terms cancel, and for even $j\ge2m\ge4$ the quadrature and integral of $T_j$ differ by at most $2+2/(j^2-1)\le32/15$.

In the radial phase integral use the measure $4\pi z^2P(z)^2dz$. The $z$-panels through 80 have length 2, order 32 and $\rho=2.4$. For each $q$-integral on $[0,2k_F]$ use $\rho=1.30$ and orders 88, 104 and 168 on the $z$ ranges ending at 16, 28 and 80, respectively. The powers in the expansions are collected using exact rational keys. Each transformed mixed term contains a factor $e^{-bq^2}\operatorname{sinc}(d z q)$ with $0\le d\le1$. For $|\Im q|\le Y$ and $|q|\le R$ bound this by $e^{bY^2+Y z_{\max}}$. Multiply by
$R^2(1+3R/(2L)+(R/L)^3/2)/(2\pi^2)$
from the polynomial branch of $1-S$. The code verifies the resulting absolute quadrature allowance before multiplying each term by its coefficient, and adds the error of the weight intervals and dot products. The one-center integrals use this same conservative bound without a phase.

For the complex $z$-panels let $Y$ and $R$ be bounds on $|\Im z|$ and $|z|$. Then $|P(z)|\le\nu e^{k_FY}$ by its Fourier integral. Put
$$
 H=2\sum c_i e^{a_iY^2/4},\qquad H_1=2\sum I_i e^{a_iY^2/4}.
$$
These bound the supremum and integral norms of the translated difference by the Gaussian formula. Thus the analytic integrals for $K_d$ are bounded by $\nu(2H)^{d-1}H_1$, using $\int P^2=\nu$ in the two-variable expression. The signed half-space integral for the third absolute moment has bound $H^2H_1$. For the first use $2R\sum I_i e^{a_iY^2/4}\sqrt{a_i/\pi}$ by integrating the erf derivative on a straight segment. Propagate these moduli through the nonnegative moment polynomials and the weight. Any choices of constant majorants are frozen across a panel. In particular use either $v_2$ or $(t+K_4/t)/4$ for the squared operator norm with $t>0$, since $\|Y_{\rm op}\|_{\rm op}^4\le T_2\le K_4/4$ in the notation of the cumulant argument. Here $Y_{\rm op}=QhP$ is unrelated to the ellipse height. From 28 on, use a panel-constant upper bound on $K_6$ as in the large-distance estimate. The real-axis upper bounds need hold only for real $z$. The analytic functions to which quadrature is applied are the chosen majorants with fixed coefficients. The remaining mass beyond 80 comes from subtracting the enclosed integral of the weight from $\nu$. Apply the large-distance bounds to this residual mass.

### Floating-point enclosures for the upper calculation

The upper stage uses the same binary64 premises as the lower stage. It encloses input rationals, checks the constants $\pi,\log 2,e$ using Machin, atanh and exponential series with rational remainders, and brackets $k_F$ by exact cubing. Ordinary interval operations round outwards with adjacent floats. Square and cube roots are verified by powers, and log ratios use the atanh series after binary scaling. For a reduction of length $m<10^8$ use $2mu/(1-mu)$ times the sum of absolute upper magnitudes and $10^{-300}$ for accumulated underflow, with $u=2^{-53}$. This covers both the sum and the rounding of its error estimate. For the grouped sinc dot products use nonnegative lower weights with $6mu$ times the upper mass plus $2^{-900}$ for accumulation. Charge the full interval width of every weight since the true sinc has modulus at most one.

For sine and cosine the code checks reduction by multiples of $\pi/2$ to $|r|<0.79$ and uses Taylor polynomials through degrees 21 and 20. For the exponential it reduces by $\log 2$ to $|r|<0.36$ and uses degree 16 with exact binary scaling. The high part is a multiple of $2^{-26}$, its product with the checked small integer is exact, and the split error is below $2\cdot10^{-20}$. With multipliers below 1100 and arguments at most 1000 in absolute value after clipping, the reduction error is below $5\cdot10^{-13}$ by the elementary rounding bound. The absolute coefficient sums at the reduced arguments are below three, so even 100 rounding factors cost less than $4\cdot10^{-14}$. First omitted Taylor tails are below $10^{-18}$. The $10^{-11}$ pads (absolute for trigonometric functions, relative for exp) cover these errors. Below $-690$ bound exp between zero and $10^{-299}$. The sinc expansion through degree 14 on $[-1/2,1/2]$ uses a $10^{-13}$ pad. Elsewhere use division away from zero and $|\operatorname{sinc}'|\le 1/2$ or the global range. The projector kernel uses the removable series through degree 10 for $|k_F z|\le0.8$, with tail $42(0.8)^{12}/15!<3\cdot10^{-12}$. For erf on $[0,5.5]$ the positive series after factoring out $2e^{-x^2}/\sqrt\pi$ has 120 terms. The next ratio is at most $60.5/241$, so one last term bounds the remainder. The extra $10^{-11}$ relative pad covers the positive recurrence and sum (fewer than 1000 operations per path). Above 5.5 use $\operatorname{erfc}(x)\le e^{-x^2}/(x\sqrt\pi)<10^{-13}$.

## Reproduction and scope

Run with Python 3.12, NumPy 2.2.6 and mpmath 1.3.0, assertions enabled, using the project's physics runner. The program performs both stages in one process. It rounds the lower endpoint down and the upper up to multiples of $10^{-8}$ using the exact rational values of the final binary endpoints. The claim gives one additional unit on each side to allow for summation order. The sandbox compares the output with the claim exactly. This checks reproducibility. The operator inequalities and the error analysis require mathematical review.
