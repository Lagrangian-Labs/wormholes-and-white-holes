# A monotone family of capacities between area and conformal modulus

Dhruvik Patel · Lagrangian Labs · 31 December 2026

The symbolic check differentiates the normalized length, treating log I and log K as functions and comparing coefficients with the entropy expression. The radial check integrates the isotropic Reissner–Nordström model and compares its p-dependence, its neutral limit and its charged endpoint slope. The estimates for nonspherical geometries are analytical.

## Replay

With Python 3.12 and the packages in requirements.txt installed, run the following commands inside this proofs directory. Use a new output path each time.

    python3 -m pip install -r requirements.txt
    python3 -B replay.py run-01

Keep assertions enabled. This writes to run-01 and leaves the supplied tables and logs unchanged. The complete test list appears below. Modules compute.py and scattering.py, where present, are imported helpers. Matplotlib uses a noninteractive backend. The scripts can generate diagnostic plots whose typesetting differs from the supplied publication figures.

The reference runs used Python 3.12.14 on Linux. Floating-point last digits and execution times can vary. A zero exit code means the requested checks completed. Only identified sign tests, enclosures and symbolic identities should be interpreted as such. Sampled floating-point calculations illustrate examples. No observational data or third-party datasets are needed.

## Programs

- code/geometric_identities.py
- code/independent_checks.py
