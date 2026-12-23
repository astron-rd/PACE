# All-sky Python

## Usage

### Unit tests

```sh
uvx pre-commit run --hook-stage manual --all -v pytest-all-sky
```

### Benchmark measurements

Run the imager and write spec-conformant measurements with the bundled CLI:

```sh
uv run --directory apps/all-sky/python all-sky tests/data/data.h5 --backend numba \
    --json measurements.json
uv run --locked --project bench record measurements.json \
    --application all-sky --language python --framework numba \
    --commit "$(git rev-parse --short=8 HEAD)"
```

Supported backends are `numba` and `jax`.

### Linting

```sh
uvx pre-commit run --all
```

### Packaging

```sh
uv build
```

### Configuring PMT

```sh
uv venv
source .venv/bin/activate
git clone https://git.astron.nl/RD/pmt.git
cd pmt
mkdir build
cd build
cmake -DPMT_BUILD_PYTHON=on -DPMT_BUILD_RAPL=on -DPMT_BUILD_ROCM=on -DCMAKE_INSTALL_PREFIX=../../.venv/ ../
make
make install
cd ../..
export LD_LIBRARY_PATH=.venv/
...
```

Use rapl as regular user:

`sudo chmod -R a+r /sys/class/powercap/intel-rapl`

Running pytest benchmarks with additional PMT backends:

`uv run pytest --pmt=rapl,cuda,rocm ...`
