"""Rebuild the seven calculations in a fresh directory, with assertions on."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import sys


def main():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("Run with assertions enabled and PYTHONOPTIMIZE unset.")
    src = Path(__file__).resolve().parent
    out = Path(sys.argv[1] if len(sys.argv)>1 else "replay").resolve()
    if out.exists():
        raise SystemExit("Choose a new directory as first argument.")
    out.mkdir(parents=True)
    shutil.copytree(src/"code", out/"code", ignore=shutil.ignore_patterns("__pycache__"))
    for directory in ("data", "logs", "figures"):
        (out/directory).mkdir()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MPLBACKEND="Agg", XDG_CACHE_HOME=str(out/"cache"),
               MPLCONFIGDIR=str(out/"mpl"), PYTHONDONTWRITEBYTECODE="1")

    def run(program):
        args = [sys.executable, "-B", str(program)]
        if program.stem == "figure_geometry":
            args.extend(["--export", str(src.parent/"source"/"fonts")])
        with (out/"logs"/(program.stem+".log")).open("w") as log:
            result = subprocess.run(args, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(program.stem, "PASS" if result.returncode==0 else "FAIL", flush=True)
        return result.returncode == 0

    programs = sorted((out/"code").glob("*.py"))
    if len(programs) != 7:
        raise SystemExit("Expected seven programs in code/.")
    with ThreadPoolExecutor(3) as pool:
        ok = list(pool.map(run, programs))
    if not all(ok):
        raise SystemExit("Check failed. Inspect logs in "+str(out))
    print("All", len(ok), "entry points completed.")
    for directory in ("data", "logs", "figures"):
        for ref in sorted((src/directory).glob("*")):
            file = out/directory/ref.name
            if not file.is_file():
                raise SystemExit("Missing regenerated file "+str(file))
            if ref.read_bytes() != file.read_bytes():
                print(ref.name, "differs from reference. Inspect rounding and platform differences.")


if __name__ == "__main__":
    main()
