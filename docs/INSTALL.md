# Installation

## Supported systems

ModalCast is platform independent and designed for Python 3.10--3.13 with
PyTorch 2.2 or later. Full multi-seed regional training uses CUDA GPUs; the
synthetic demo, unit test suite, and reference verification run on CPU.

## Virtual environment

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

For dataset download and NetCDF preprocessing scripts, include the optional
`data` extras:

```bash
python -m pip install -e ".[data,test]"
```

For a CUDA-specific PyTorch build, install the appropriate wheel from the
official PyTorch selector first, then run the editable installation command
above.

## Conda

```bash
conda env create -f environment.yml
conda activate modalcast
python -m pip install -e . --no-deps
```

## Installation check

```bash
python scripts/run_demo.py
python scripts/reproduce_reference.py
pytest
```
