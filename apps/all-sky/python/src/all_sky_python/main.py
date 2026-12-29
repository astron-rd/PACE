import argparse
import json
import time

import h5py
import numpy as np

from all_sky_python.all_sky_jax import sky_imager_jax_ravel_real_jit
from all_sky_python.all_sky_numba import sky_imager_numba_ravel_real

BACKENDS = {
    "numba": sky_imager_numba_ravel_real,
    "jax": sky_imager_jax_ravel_real_jit,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the all-sky imaging kernel and emit benchmark measurements."
    )
    parser.add_argument("input", help="Input HDF5 file with visibilities and baselines")
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default="numba",
        help="Kernel backend to use (default: numba)",
    )
    parser.add_argument(
        "--npix-l", type=int, default=256, help="Image width in pixels (default: 256)"
    )
    parser.add_argument(
        "--npix-m", type=int, default=256, help="Image height in pixels (default: 256)"
    )
    parser.add_argument(
        "--freq", type=float, default=58593750.0, help="Frequency in hertz"
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        metavar="FILE",
        nargs="?",
        const="measurements.json",
        help="Write parameters and timings as JSON (default: measurements.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    backend = BACKENDS[args.backend]

    with h5py.File(args.input, "r") as test_data:
        start = time.perf_counter()
        visibilities = test_data["visibilities"][...]
        baselines = test_data["baselines"][...]
        input_s = time.perf_counter() - start

    # The kernels build the image pixel grid internally, so there is no separate
    # preprocessing step. n_pixels counts the unit-circle mask, matching the C++
    # app. Use the first time slice of visibilities like tests/dump_data.py.
    lt = np.linspace(-1, 1, args.npix_l)
    mt = np.linspace(1, -1, args.npix_m)
    l, m = np.meshgrid(lt, mt)
    c = l**2 + m**2 < 1
    n_pixels = int(np.sum(c))
    nant = int(baselines.shape[0])

    # Warm up once so jax/numba compilation cost is not folded into the
    # measured execution time, matching the Measure.warmup() pattern.
    backend(
        visibilities[0],
        baselines,
        args.freq,
        args.npix_l,
        args.npix_m,
    )
    start = time.perf_counter()
    backend(
        visibilities[0],
        baselines,
        args.freq,
        args.npix_l,
        args.npix_m,
    )
    execution_s = time.perf_counter() - start

    parameters = {
        "backend": args.backend,
        "nant": nant,
        "npix_l": args.npix_l,
        "npix_m": args.npix_m,
        "n_pixels": n_pixels,
        "freq": args.freq,
    }
    timings = {
        "input": input_s,
        "execution": execution_s,
    }

    output = {"parameters": parameters, "timings": timings}
    if args.json_output:
        with open(args.json_output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"wrote {args.json_output}")
    else:
        print(json.dumps(output, indent=2))
