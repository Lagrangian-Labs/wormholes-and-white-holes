# A sharp mass bound at fixed electric charge and harmonic capacity

Dhruvik Patel · Lagrangian Labs · 31 December 2026

The exact algebra verifies the tangent and deficit identities, the pole derivatives and the spherical shell equation. The outer_charge script also checks the dual square, expansion and six families of smooth source profiles for the partial exterior allowance. The radial integration checks the harmonic capacity in a charged two-ended example and the neutral limit. These checks do not establish the positive mass theorem, compactification or classification of all equality cases.

## Replay

With Python 3.12 and the packages in requirements.txt installed, run the following commands inside this proofs directory. Use a new output path each time.

    python3 -m pip install -r requirements.txt
    python3 -B replay.py run-01

Keep assertions enabled. This writes to run-01 and leaves the supplied tables and logs unchanged. The complete test list appears below. Modules compute.py and scattering.py, where present, are imported helpers. Matplotlib uses a noninteractive backend. The scripts can generate diagnostic plots whose typesetting differs from the supplied publication figures.

The reference runs used Python 3.12.14 on Linux. Floating-point last digits and execution times can vary. A zero exit code means the requested checks completed. Only identified sign tests, enclosures and symbolic identities should be interpreted as such. Sampled floating-point calculations illustrate examples. No observational data or third-party datasets are needed.

## Programs

- code/geometric_identities.py
- code/independent_checks.py
- code/outer_charge.py
