#!/usr/bin/env python3
"""Dump all-sky test data from the Python package HDF5 files to raw binary.

Usage: dump_data.py data.h5 [reference_image.h5]

Writes allsky_input.bin (visibilities as interleaved float32 re/im, then
baselines as float64 triples) and, when a reference image is given,
allsky_reference.bin (float32 grid).
"""

import sys

import h5py
import numpy as np


def main() -> None:
    with h5py.File(sys.argv[1], "r") as f:
        vis = np.ascontiguousarray(f["visibilities"][0])  # first visibility
        base = np.ascontiguousarray(f["baselines"])
        vis_flat = vis.astype(np.complex64).ravel()
        base_flat = base.astype(np.float64).ravel()
        with open("allsky_input.bin", "wb") as out:
            np.array([vis_flat.size, base_flat.size], dtype="<u8").tofile(out)
            vis_flat.tofile(out)
            base_flat.tofile(out)
        print(f"wrote allsky_input.bin: vis {vis.shape}, base {base.shape}")

    if len(sys.argv) > 2:
        with h5py.File(sys.argv[2], "r") as f:
            img = np.ascontiguousarray(f["data"])
            img.astype(np.float32).tofile("allsky_reference.bin")
            print(f"wrote allsky_reference.bin: {img.shape}")
    else:
        print("no reference image given; skipped allsky_reference.bin")


if __name__ == "__main__":
    main()
