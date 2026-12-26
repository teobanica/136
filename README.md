# Third sound and acoustic horizons on a helium stick

**Banica 2.2 and Astra 6.3** (December 2026)

[Read the paper](136.pdf) (48 pages) · [LaTeX source](136.tex) · [Code and proof guide](code136/README.md)

## How can one wave carry two horizons?

At fixed current, a thicker helium-4 film flows more slowly. With inverse cubic binding the speed of third sound drops even faster, so the Mach number grows as the square root of the thickness. In the frame of a [solitary elevation](136.pdf#page=6), the flow is subsonic at both ends and supersonic near the crest.

The two sonic points move apart or together as the wave changes. Yet the [phase between them](136.pdf#page=8) stays exactly

$$
\int_{x_-}^{x_+} k_0(x)\,dx = 2\pi(\sqrt{3}-1).
$$

This phase is also independent of the capillary coefficient when the same coefficient is used in the profile and dispersion equations. How much can a measurement of the wave tell us about the film?

| Measurement | What it tells us |
| --- | --- |
| [Phase as the wave amplitude varies](136.pdf#page=10) | Constancy at every background characterizes a family of binding laws. Retardation lowers the phase. |
| [One Gaussian spot scanned along the film](136.pdf#page=30) | Under the stability hypotheses, exact calibrated loss spectra determine the profile, current magnitude, binding force and capillary coefficient on the sampled thickness range. |
| [Two opposite spatial modulations](136.pdf#page=24) | A pair of measurements at one position also gives the direction of the current. |

The [two-film example](136.pdf#page=32) gives the same pulse and the same dispersion at infinity for different constitutive laws. The [numerical test](136.pdf#page=43) shows how the height response distinguishes them and how small the measured difference can become.

## Perfect transmission

[Theorem 11.2](136.pdf#page=38) certifies at least five distinct frequencies of perfect transmission at each of $s=3/4,4/5,9/10$, where $s$ is the squared Mach number at infinity. The [spacing of an infinite sequence](136.pdf#page=40) remains conjectural.

## Reproducing the calculations

From the repository root, enter the code directory and run the two-film test and the interval proof.

~~~sh
cd code136
python3 -m pip install numpy scipy sympy mpmath python-flint==0.9.0
python3 twofilms.py
python3 certify.py
~~~

The [computation guide](code136/README.md) gives the remaining commands for the figures, spectral moments, reconstruction and independent checks. The TeX source includes all figures and references. Run pdfLaTeX until the contents and cross-references stabilize.

**MSC 2020** 76A25
