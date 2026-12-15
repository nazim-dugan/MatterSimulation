# MatterSim Dashboard

An interactive web-based atomic structure builder and atomistic simulation dashboard powered by **FastAPI**, **ASE** (Atomic Simulation Environment), **MatterSim**, **PySCF**, and **3Dmol.js**.

## Features

- **Structure Generation & Import** (`structures.py`, `api.py`):
  - Built-in generators for **Graphene Sheets**, **Graphene Ribbons**, **Graphene Ribbons (Doped)**, **C20 Fullerene**, **Silicon Crystal**, **Silicon Crystal (Doped)**, and **Random Structure** (configurable element types, atom counts, box size, planar mode, supercell dimensions, and lattice dimensions).
  - Upload `.mol` files (`/upload_mol`) and modify atomic positions or lattice dimensions in place.
- **Atomistic Simulation Methods** (`methods.py`):
  - **BFGS Geometry Optimization** (`BFGS`)
  - **Langevin Molecular Dynamics** (`LangevinMD`), including a **Collision Mode** that duplicates a structure with opposing initial velocities
  - **Genetic Algorithm Global Optimization** (`GA_GlobalOpt`)
- **Calculators / Force Fields** (`methods.py`):
  - **MatterSim** (`default` or `5M` using `MatterSim-v1.0.0-5M.pth`)
  - **PySCF** (`pyscf`, Unrestricted Kohn-Sham DFT with PBE / `6-31g*`)
- **Interactive Web UI** (`index.html`):
  - Live 3D molecular visualization with **3Dmol.js**
  - Streaming simulation logs and energy / diversity plots with **Chart.js**
- **Local Structure Database** (`structures.db`):
  - Save structures with computed potential energy, chemical formula, and thumbnail previews, search by formula, sort by energy, and reload or delete saved entries.

## Project Files

| File | Description |
| :--- | :--- |
| `api.py` | FastAPI backend serving `index.html`, simulation endpoints, and SQLite database routes |
| `methods.py` | Simulation runners (BFGS, Langevin MD, GA global optimization) and calculator wrappers |
| `structures.py` | Built-in ASE structure generators and lattice helpers |
| `index.html` | Single-page frontend dashboard (Tailwind CSS, 3Dmol.js, Chart.js) |
| `start_server.sh` | Convenience startup script for WSL |
| `main.py` | Standalone example script for graphene optimization and Langevin MD |

## Prerequisites

- Python 3 (and WSL if running on Windows with `start_server.sh`)
- Python packages used by the codebase:
  - `fastapi`, `uvicorn`, `pydantic`
  - `ase`, `numpy`
  - `mattersim`
  - `pyscf` (required when using the `pyscf` calculator option or importing `methods.py`)

## Getting Started

1. **Create and activate a Python environment** (or use your existing environment) and install the dependencies above:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install fastapi uvicorn pydantic ase numpy mattersim pyscf
   ```

2. **Start the server:**

   ```bash
   python3 api.py
   ```

   Or on Windows via WSL using the included script:

   ```powershell
   wsl /mnt/c/nazim/antigravity/mattersim/start_server.sh
   ```

   *(Note: `start_server.sh` currently runs `cd /mnt/c/nazim/antigravity/mattersim` and `python3 api.py`; update the path or activate your virtual environment if needed.)*

3. **Open the dashboard:**

   Navigate to [http://localhost:8000](http://localhost:8000) in your browser.

   > **Note:** Selecting the `5M` model requires the `MatterSim-v1.0.0-5M.pth` checkpoint file to be accessible in the working directory.

## API Overview

- `GET /` — Serves `index.html`
- `GET /structures` — Lists available built-in structures
- `GET /structure/{name}` — Generates a structure and returns Extended XYZ
- `GET /current` — Returns the active structure state
- `POST /update_lattice` / `POST /update_positions` / `POST /upload_mol` / `POST /reset` — Modify or load structures
- `POST /run` — Runs `BFGS`, `LangevinMD`, or `GA_GlobalOpt` and streams NDJSON logs and final trajectories
- `POST /db/save`, `GET /db/list`, `GET /db/load/{id}`, `DELETE /db/remove/{id}` — Manage saved structures in `structures.db`
