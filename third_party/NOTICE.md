# Third-party code

## mtvlk_matlab/

MATLAB toolbox for the multivariate time-varying Liang–Kleeman information flow (MtvLK) of

> Zhou, F., Hagan, D. F. T., Wang, G., Liang, X. S., Li, S., Shao, Y., Yeboah, E., and Wei, X.: Estimating time-dependent structures in a multivariate causality for land–atmosphere interactions, J. Climate, 37, 1853–1876, https://doi.org/10.1175/JCLI-D-23-0207.1, 2024.

The files are included unchanged, as distributed in https://github.com/FareehaSiddique/Conditioners-LKIF (folder `Multi_LKIF`), under the following licence:

```
MIT License

Copyright (c) 2026 FareehaSiddique

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

In this repository the MATLAB code is used only by `code/china_regime.py`, which runs it in GNU Octave (when installed) to verify the Python port of `multiLK_code.m`.
