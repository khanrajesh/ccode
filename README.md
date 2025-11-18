Project README
===============

Overview
--------
This project contains:
- Shared C++ components (math utilities in `Math.cpp`, linear regressor in `LinearRegressor.cpp`),
- A C++ CLI demo (`src_c/main.cpp`),
- A Python entry point that reuses the C++ linear regressor via a pybind11 module,
- A notebook mirroring the Python workflow.

Current structure
-----------------
- `build/` — build outputs and helper scripts/artifacts
  - `shared_c.exe` — C++ demo binary
  - `shared_c_ext.cp313-win_amd64.pyd` — pybind11 extension for Python
  - `_build_shared_c_ext.cmd` — helper to build the pybind module with MSVC
  - `.obj/.lib/.exp` from the pybind build
- `data/`
  - `common_linear_regression.csv` — shared dataset
- `shared_c/`
  - `math/Math.cpp` — math helpers (no header; included where needed)
  - `model/supervied/linear_regressor/LinearRegressor.cpp` — linear regressor
  - `model/Model.h`, `model/supervied/Supervised.h`
  - `pybind.cpp` — pybind11 bindings (builds `shared_c_ext`)
- `src_c/`
  - `main.cpp` — C++ demo loading the shared CSV
- `src_python/`
  - `main.py` — Python demo using `shared_c_ext`
- `src_notebook/`
  - `main.ipynb` — notebook version of the Python demo

Prerequisites (Windows)
-----------------------
- Python 3.13 with `pybind11` installed (`pip install pybind11`).
- Microsoft Visual C++ Build Tools 2022 (Desktop development with C++), so `vcvars64.bat` and `cl` are available for the pybind build.
- MinGW g++ (present) for the simple C++ CLI build as used below.

Build from scratch
------------------
From the repo root:
1) Ensure `build/` exists (created automatically).
2) Build the C++ CLI:
```powershell
g++ -std=c++17 -Ishared_c/model src_c/main.cpp -static -static-libgcc -static-libstdc++ -o build/shared_c.exe
```
3) Build the pybind11 extension (run inside an “x64 Native Tools Command Prompt for VS 2022”):
```cmd
build\_build_shared_c_ext.cmd
```
This produces `build\shared_c_ext.cp313-win_amd64.pyd` plus `.obj/.lib/.exp` in `build/`.

Run entry points
----------------
- C++ demo:
```powershell
./build/shared_c.exe
```
- Python demo (expects the pybind module in `build/`):
```powershell
py -3 src_python/main.py
```
- Notebook:
Open `src_notebook/main.ipynb` in Jupyter and run all cells. For headless execution, install nbconvert (`py -3 -m pip install nbconvert`) then run:
```powershell
py -3 -m nbconvert --to notebook --execute src_notebook/main.ipynb --output build/main_executed.ipynb
```

Notes
-----
- The folder name `supervied` is kept as-is; paths depend on it.
- Math is defined inline in `Math.cpp` (no header); it is included where needed.
- All ctypes code has been removed; Python now uses the pybind11 module `shared_c_ext`.
