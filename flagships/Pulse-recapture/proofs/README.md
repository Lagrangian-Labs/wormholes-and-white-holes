# Escape and recapture of outgoing light in a Vaidya exterior

Dhruvik Patel · Lagrangian Labs · 31 December 2026

The stability file solves moment equations and compares direct trajectories with both sharp quadratic predictions. The probe file checks the smooth example. The limits file verifies algebraic elimination and evaluates the boundary. The energy file verifies bracket signs and the count file encloses the number of simple crossings for two selected amplitudes. The independent check uses backwards ODE integration on the discontinuous reference pair. See notes/energy-certificate.md for explanation of the fixed tests and diagnostic sweeps.

## Replay

With Python 3.12 and the packages in requirements.txt installed, run the following commands inside this proofs directory. Use a new output path each time.

    python3 -m pip install -r requirements.txt
    python3 -B replay.py run-01

Keep assertions enabled. This writes to run-01 and leaves the supplied tables and logs unchanged. The complete test list appears below. Modules compute.py and scattering.py, where present, are imported helpers. Matplotlib uses a noninteractive backend. The scripts can generate diagnostic plots whose typesetting differs from the supplied publication figures.

The reference runs used Python 3.12.14 on Linux. Floating-point last digits and execution times can vary. A zero exit code means the requested checks completed. Only identified sign tests, enclosures and symbolic identities should be interpreted as such. Sampled floating-point calculations illustrate examples. No observational data or third-party datasets are needed.

## Programs

- code/independent_checks.py
- code/recapture_count.py
- code/recapture_energy.py
- code/recapture_limits.py
- code/recapture_probe.py
- code/recapture_stability.py
