# Which wormholes share an extremal black hole's transmission probabilities?

Dhruvik Patel · Lagrangian Labs · 31 December 2026

The symbolic program optical_identities checks the signed kernels, high-order traces modulo total derivatives, optical sharp constant and radial cost coefficients. The five_modes calculation generates fitted examples and direct waves. The independent check_four program then uses the regenerated four_parameters.csv for Taylor propagation. The numbers in the fit are approximate. lapse_bounds includes interval checks. The other numerical examples test narrowing, large radii and energy costs.

## Replay

With Python 3.12 and the packages in requirements.txt installed, run the following commands inside this proofs directory. Use a new output path each time.

    python3 -m pip install -r requirements.txt
    python3 -B replay.py run-01

Keep assertions enabled. This writes to run-01 and leaves the supplied tables and logs unchanged. The complete test list appears below. Modules compute.py and scattering.py, where present, are imported helpers. Matplotlib uses a noninteractive backend. The scripts can generate diagnostic plots whose typesetting differs from the supplied publication figures.

The reference runs used Python 3.12.14 on Linux. Floating-point last digits and execution times can vary. A zero exit code means the requested checks completed. Only identified sign tests, enclosures and symbolic identities should be interpreted as such. Sampled floating-point calculations illustrate examples. No observational data or third-party datasets are needed.

## Programs

- code/check_four.py
- code/cost_constant.py
- code/five_modes.py
- code/lapse_bounds.py
- code/large_throats.py
- code/optical_identities.py
- code/shrink.py
