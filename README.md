# Third sound and acoustic horizons on a helium stick

These scripts accompany the one-dimensional film model. All examples run offline once the dependencies are installed. The manuscript includes all figures directly in the TeX source.

## Installation

The tested environment uses Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0 and python-flint 0.9.0. From the extracted `code136` directory run

```sh
python -m pip install numpy scipy sympy mpmath python-flint==0.9.0
```

## Proof of Theorem 11.2

```sh
python certify.py
```

Only python-flint is needed for the proof. The 15 pairs of exact decimal endpoints use radius 1e-12. The computation uses 9400-bit working precision, 1260 coefficients beyond the leading term and a convergent tail estimate. Use --jobs 1 for a single process or --jobs 5 for parallel execution. Failed checks raise ArithmeticError.

For each of s = 3/4, 4/5 and 9/10, the signs of the imaginary determinants must alternate from left to right, beginning with a negative sign at the first left endpoint. The script checks the disjointness of the intervals within each column, strictly opposite endpoint signs, absolute determinant above 1e-14 and each tail bound below 1e-23. This certifies existence at five distinct frequencies per speed. Uniqueness and simplicity are open. Claude proposed the additional intervals. The centers given here were refined and then checked by interval arithmetic.

## Algebra and physical scales

```sh
python symbolic.py
python checks.py
```

`symbolic.py` checks the cubic phase variation, the exceptional case in the inverse theorem, the mass-coordinate virial factorization and the low-frequency formulas with exact symbolic arithmetic. `checks.py` evaluates the retarded phase by quadrature, gives the two sets of physical scales in Section 12, tests the tall-pulse limit at six crest ratios and checks the scattering slopes by a separate numerical calculation. The examples describe ideal uniform films.

## Scattering matrix and figures

```sh
python scatter.py --s .9 --steps 24 --cutoff 16 --omega .0001 .001 .01 .03 .1 .3 --check
python scatter.py --s .9 --steps 32 --cutoff 15 --low
python checks.py --curves
python zeros.py
```

In `scatter.py` the background thickness, background speed of third sound and capillary coefficient are one. The far velocity is positive with m = sqrt(s), where 2/3 < s < 1. The input `--omega` is the frequency Omega in the paper. The coordinate `t` in `profile` is the parameter z of Theorem 2.1. The height is H/a and the corresponding Mach number is sqrt(s H/a), as in the first plot.

`scatter(s, omega, steps, cutoff)` returns two matrices, first in height units and then in flux units. Columns correspond to incidence from the left and right. Rows list outgoing waves on the left and right. A squared absolute entry of the second matrix is an energy fraction. The first command compares the flux matrix under mesh and cutoff refinement and prints the unitarity error. The second compares the four first derivatives in height units with the exact formulas. The third gives the log-log plot coordinates for Section 11, one series per line. The final command locates approximate transmission frequencies by following a real signed amplitude.

These four commands use floating-point arithmetic. Mesh differences, residuals and very small reflection amplitudes are diagnostics. `certify.py` is independent of the collocation method and supplies the interval enclosures used in the proof.


## Spectral weights, probe response and reconstruction

```sh
export OPENBLAS_NUM_THREADS=1
python probes.py --check --moments
python inverse.py --check
python scan.py --check
python scan.py --curves
```

All three scripts use the scattering solver in the same folder and require NumPy and SciPy. They reproduce the last part of Section 11 in the dimensionless units used for the transmission calculation. For the examples the background has s = 0.9 and positive velocity. All spectral integrations here have finite cutoffs. The errors displayed are numerical comparisons with independent spatial integrals or a different method of computing the same reading.

`probes.py` computes the driven outgoing response for a Gaussian spot and an odd difference of readings on its two flanks. It compares the imaginary part with the overlap of the two scattering solutions and with twice the outgoing power divided by the frequency. The small frequency limits use derivatives of the exact profile at fixed position. With `--moments` the program integrates the first and third powers of frequency times the loss up to 20, including the factor 2/pi. The corresponding terms in Section 8 are M0 and M2. The spatial value of M0 includes the correction from translation. The program prints this correction separately. The optional `--check` repeats the tests with a finer mesh and a larger spatial domain.

`inverse.py` moves the spot to X = 3 and tests the seven wave numbers 0, ±0.4, ±0.8, ±1.2. It reconstructs the signed current independently for each nonzero pair, and recovers the local weighted integral of the squared profile by polynomial interpolation in the squared wave number. The refined calculation extends to frequency 30. This test stops before spatial deconvolution. The uniqueness theorem assumes complete calibrated data.

For different drive widths or backgrounds, check the domain, mesh and integration range again. The default frequency subdivisions were chosen for the examples in the paper. These comparisons do not give certified bounds on the omitted spectral tails.

 
`scan.py` tests the reconstruction of the height itself by scanning a single unmodulated real Gaussian on the inverse cubic pulse. It extrapolates the loss times frequency from three frequencies, takes the odd signed square root and applies a Fourier cutoff when integrating and deconvolving. It uses a known center, the monotonicity on each flank and two independently integrated zeroth moments for the far height and the amplitude. It compares with the exact profile at all 960 grid positions. This noiseless test covers the shape and amplitude steps of the one-spot theorem. It does not fit the binding law. The curves option prints the three series used in the two panels of the final plot, in order of appearance in the TeX source.

## The spacing conjecture and the second reflection plot

```sh
python oscillations.py
python ladder.py --jobs 3 --samples
python ladder.py --jobs 3 --bits 600 --samples
```

The first command prints all three rescaled curves in the second reflection plot. The dots are square roots of midpoints listed in certify.py. The factor exp(A sqrt(Omega)) amplifies numerical errors as well as the reflected wave. Interpret the plot as a guide to the sign changes.

The next commands reproduce the numerical tests following Conjecture 11.3. They take several minutes. The complex phase integral and the additional candidate zeros are due to Claude. The high-precision solver in highprec.py is adapted from his report. The solver discards radii after taking midpoints, so the 28 sign changes in each sequence and the fitted decay rates are numerical evidence only. The bisection output is the offset B sqrt(Omega_n)/pi - n. No part of the proof of Theorem 11.2 uses these estimates.

## Independent tests by Claude

The independent subfolder contains Claude's shooting solver and two checks from the report on stick-3. Use a C compiler and run from the independent directory. The generated shared library is local to the test and is not included in the archive.

```sh
cd independent
gcc -O3 -shared -fPIC rk.c -o rk.so
python retarded.py
python sumrule.py ..
```

The first test uses physical position directly, computes a new profile for each set of parameters, and integrates backward from the right with fourth-order Runge–Kutta. It reproduces the ratios for the retarded film at two spot positions. The second uses the main collocation solver for the high-frequency expansion and compares a spectral integral with a finite-difference calculation of the static susceptibility. The shooting code is intended for the low-frequency examples. Its conditioning at high frequencies is poor.

These are floating point checks. The C compiler is optional for the main results. For a single-threaded BLAS installation the setting OPENBLAS_NUM_THREADS=1 can be omitted.


## Two films with the same wave

Run the following command from the `code136` directory.

~~~sh
python twofilms.py
~~~

This checks the example after Theorem 9.7. SymPy verifies the transformed binding law, the potential identity and the leading Gaussian coefficient in the proof. SciPy integrates both spatial moments and the predicted limiting ratio. The calculation uses the explicit pulse at s = 0.9 and epsilon = 1/4. The estimates use the unrounded moments. The test assumes exact knowledge of the profile and uses no scattering solver. The example illustrates the precision needed to distinguish the two films far out on a flank.
