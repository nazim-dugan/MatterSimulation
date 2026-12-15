from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import json
import queue
import threading
import structures
import methods
import io
import os
import sqlite3
import datetime
from ase.io import write, read

app = FastAPI()

# serve index.html
@app.get("/")
def read_index():
    return FileResponse("index.html")

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state to store current structure (in production, use proper session management)
current_structure_state = {
    "name": None,
    "atoms": None
}

# Database initialization
DB_PATH = "structures.db"

function_init_db = """
CREATE TABLE IF NOT EXISTS saved_structures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    timestamp TEXT,
    xyz_data TEXT,
    energy REAL,
    formula TEXT,
    image TEXT
)
"""

def init_db():
    conn = sqlite3.connect(DB_PATH)
    # Check if we need to migrate (add energy, formula, and image columns if they don't exist)
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(saved_structures)")
    columns = [row[1] for row in cursor.fetchall()]
    
    if "energy" not in columns:
        print("Migrating DB: Adding energy column")
        conn.execute("ALTER TABLE saved_structures ADD COLUMN energy REAL")
    if "formula" not in columns:
        print("Migrating DB: Adding formula column")
        conn.execute("ALTER TABLE saved_structures ADD COLUMN formula TEXT")
    if "image" not in columns:
        print("Migrating DB: Adding image column")
        conn.execute("ALTER TABLE saved_structures ADD COLUMN image TEXT")
        
    conn.execute(function_init_db)
    conn.close()

init_db()

class SaveDbRequest(BaseModel):
    image: Optional[str] = None

class UpdateLatticeRequest(BaseModel):
    lx: Optional[float] = None
    ly: Optional[float] = None
    lz: Optional[float] = None

class SimulationRequest(BaseModel):
    structure_name: str
    method: str
    params: Optional[dict] = {}
    use_current: Optional[bool] = False
    model_type: Optional[str] = "default"  # "default" or "5M"

@app.get("/structures")
def list_structures():
    return structures.list_structures()

@app.get("/structure/{name}")
def get_structure_xyz(name: str, nx: int = 10, ny: int = 10, nz: int = 2, lx: Optional[float] = None, ly: Optional[float] = None, lz: Optional[float] = None, 
                        n_atoms: int = 20, atom_type: str = 'C', n_atoms2: int = 0, atom_type2: str = 'H', box_size: float = 4.0, planar: bool = False):
    
    atoms = structures.get_structure(name, n_x=nx, n_y=ny, n_z=nz, lx=lx, ly=ly, lz=lz,
                                     n_atoms=n_atoms, atom_type=atom_type, n_atoms2=n_atoms2, atom_type2=atom_type2, box_size=box_size, planar=planar)
    if not atoms:
        raise HTTPException(status_code=404, detail="Structure not found")
    
    # Update current state
    current_structure_state["name"] = name
    current_structure_state["atoms"] = atoms.copy()
    
    # Write to Extended XYZ string to preserve cell/PBC
    out = io.StringIO()
    write(out, atoms, format='extxyz')
    return {"xyz": out.getvalue()}

class UpdatePositionsRequest(BaseModel):
    xyz: str

@app.post("/update_lattice")
def update_lattice(req: UpdateLatticeRequest):
    """Update lattice dimensions of the current structure in place"""
    if current_structure_state["atoms"] is None:
        raise HTTPException(status_code=400, detail="No current structure to update")
    
    atoms = current_structure_state["atoms"]
    structures.apply_lattice_dims(atoms, req.lx, req.ly, req.lz)
    
    out = io.StringIO()
    write(out, atoms, format='extxyz')
    return {"xyz": out.getvalue(), "status": "Lattice updated"}

@app.post("/update_positions")
def update_positions(req: UpdatePositionsRequest):
    """Update atomic positions from a provided XYZ string"""
    try:
        if current_structure_state["atoms"] is None:
            # If no current state, we'll try to initialize it from the XYZ
            atoms_io = io.StringIO(req.xyz)
            atoms = read(atoms_io, format='xyz') # Use simple xyz as fallback
            current_structure_state["atoms"] = atoms
            current_structure_state["name"] = "Deformed Structure"
    
        # Read the provided XYZ
        atoms_io = io.StringIO(req.xyz)
        new_atoms = read(atoms_io, format='xyz')
        
        # If count matches, just update positions and symbols (faster)
        if len(new_atoms) == len(current_structure_state["atoms"]):
            current_structure_state["atoms"].positions = new_atoms.positions
            current_structure_state["atoms"].set_chemical_symbols(new_atoms.get_chemical_symbols())
        else:
            # If count changed, we need to handle it. 
            old_atoms = current_structure_state["atoms"]
            new_atoms.set_cell(old_atoms.get_cell())
            new_atoms.set_pbc(old_atoms.get_pbc())
            current_structure_state["atoms"] = new_atoms
            print(f"DEBUG: Atom count changed: {len(old_atoms)} -> {len(new_atoms)}")
             
        # Log to terminal for user verification
        print(f"DEBUG: Structure updated. Atom count: {len(new_atoms)}")
        for i in range(min(5, len(new_atoms))):
            pos = current_structure_state["atoms"].positions[i]
            sym = current_structure_state["atoms"].get_chemical_symbols()[i]
            print(f"  Atom {i} ({sym}): {pos}")
        if len(new_atoms) > 5:
            print("  ...")
            
        return {"status": "Positions updated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update positions: {str(e)}")

class UploadMolRequest(BaseModel):
    mol_content: str

@app.post("/upload_mol")
def upload_mol_file(req: UploadMolRequest):
    """Upload and parse a .mol file"""
    try:
        # Parse the mol file content using ASE
        mol_io = io.StringIO(req.mol_content)
        atoms = read(mol_io, format='mol')
        
        # Set up periodic boundary conditions and cell
        atoms.set_pbc(True)
        atoms.center(vacuum=10.0)
        
        # Update current state
        current_structure_state["name"] = "Loaded from file"
        current_structure_state["atoms"] = atoms.copy()
        
        # Return as extended XYZ
        out = io.StringIO()
        write(out, atoms, format='extxyz')
        
        print(f"Successfully loaded .mol file with {len(atoms)} atoms")
        return {"xyz": out.getvalue(), "status": "File loaded successfully"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse .mol file: {str(e)}")

@app.get("/current")
def get_current_structure():
    """Get the current structure state"""
    if current_structure_state["atoms"] is None:
        raise HTTPException(status_code=404, detail="No current structure")
    
    out = io.StringIO()
    write(out, current_structure_state["atoms"], format='extxyz')
    return {
        "xyz": out.getvalue(),
        "name": current_structure_state["name"]
    }

@app.post("/reset")
def reset_to_original():
    """Reset current structure to the original from structures library"""
    if current_structure_state["name"] is None:
        raise HTTPException(status_code=400, detail="No structure selected")
    
    atoms = structures.get_structure(current_structure_state["name"])
    current_structure_state["atoms"] = atoms.copy()
    
    out = io.StringIO()
    write(out, atoms, format='extxyz')
    return {"xyz": out.getvalue(), "status": "Reset to original"}

@app.post("/run")
def run_simulation(req: SimulationRequest):
    # Determine which atoms to use
    # Prefer current state if explicitly requested OR if the structure name matches what's loaded
    # This ensures we use the customized/generated structure (e.g. Random, Graphene with params)
    # instead of re-generating a default one.
    if (req.use_current or req.structure_name == current_structure_state.get("name")) and current_structure_state["atoms"] is not None:
        atoms = current_structure_state["atoms"].copy()
        print(f"Using current structure state for {req.method}")
    else:
        atoms = structures.get_structure(req.structure_name)
        if not atoms:
            raise HTTPException(status_code=404, detail="Structure not found")
        # Update state with fresh structure
        current_structure_state["name"] = req.structure_name
        current_structure_state["atoms"] = atoms.copy()
        print(f"Starting fresh from {req.structure_name}")
    
    try:
        if req.method == "BFGS":
            fmax = req.params.get("fmax", 0.5)
            log_queue = queue.Queue()

            def log_callback(line):
                log_queue.put(line)

            def run_opt():
                try:
                    # Pass model_type
                    final_atoms, energies = methods.run_bfgs_optimization(
                        atoms, fmax=fmax, model_type=req.model_type, log_callback=log_callback
                    )
                    # Update current state with optimized structure
                    current_structure_state["atoms"] = final_atoms.copy()
                    
                    # Read trajectory
                    traj = read('opt.traj', index=':')
                    out = io.StringIO()
                    write(out, traj, format='xyz')
                    
                    # Put final result in queue
                    log_queue.put({"type": "final", "xyz": out.getvalue(), "status": "Optimization complete", "energies": energies})
                except Exception as e:
                    log_queue.put({"type": "error", "message": str(e)})

            # Start optimization in a thread
            thread = threading.Thread(target=run_opt)
            thread.start()

            def event_generator():
                while True:
                    try:
                        item = log_queue.get(timeout=1.0)
                        if isinstance(item, str):
                            yield f"{json.dumps({'type': 'log', 'line': item})}\n"
                        elif isinstance(item, dict):
                            yield f"{json.dumps(item)}\n"
                            if item.get("type") in ["final", "error"]:
                                break
                    except queue.Empty:
                        if not thread.is_alive():
                            break
                        continue

            return StreamingResponse(event_generator(), media_type="application/x-ndjson")
        
        elif req.method == "LangevinMD":
            steps = req.params.get("steps", 300)
            temp = req.params.get("temperature_K", 300)
            
            # Handle collision mode
            if req.params.get("collision_mode"):
                dist = req.params.get("collision_distance", 10.0)
                vel = req.params.get("collision_velocity", 0.1)
                print(f"Collision Mode enabled: distance={dist}, velocity={vel}")
                atoms = methods.prepare_collision_structure(atoms, distance=dist, velocity=vel)
            
            log_queue = queue.Queue()

            def log_callback(line):
                log_queue.put(line)

            def run_md():
                try:
                    # Pass model_type
                    final_atoms, energies = methods.run_langevin_md(
                        atoms, steps=steps, temperature_K=temp, 
                        model_type=req.model_type, log_callback=log_callback
                    )
                    # Update current state with MD result
                    current_structure_state["atoms"] = final_atoms.copy()
                    
                    # Read trajectory
                    traj = read('md.traj', index=':')
                    out = io.StringIO()
                    write(out, traj, format='xyz')
                    
                    # Put final result in queue
                    log_queue.put({"type": "final", "xyz": out.getvalue(), "status": "MD complete", "energies": energies})
                except Exception as e:
                    log_queue.put({"type": "error", "message": str(e)})

            # Start MD in a thread
            thread = threading.Thread(target=run_md)
            thread.start()

            def event_generator():
                while True:
                    try:
                        item = log_queue.get(timeout=1.0)
                        if isinstance(item, str):
                            yield f"{json.dumps({'type': 'log', 'line': item})}\n"
                        elif isinstance(item, dict):
                            yield f"{json.dumps(item)}\n"
                            if item.get("type") in ["final", "error"]:
                                break
                    except queue.Empty:
                        if not thread.is_alive():
                            break
                        continue

            return StreamingResponse(event_generator(), media_type="application/x-ndjson")

        elif req.method == "GA_GlobalOpt":
            gens = req.params.get("generations", 10)
            pop_size = req.params.get("population_size", 20)
            
            log_queue = queue.Queue()

            def log_callback(line):
                log_queue.put(line)

            def run_ga():
                try:
                    # Pass model_type, generations and pop_size
                    final_atoms, energies, diversities = methods.run_global_optimization_ga(
                        atoms, generations=gens, pop_size=pop_size, 
                        model_type=req.model_type, log_callback=log_callback
                    )
                    # Update current state with MD result
                    current_structure_state["atoms"] = final_atoms.copy()
                    
                    # Read trajectory
                    traj = read('ga.traj', index=':')
                    out = io.StringIO()
                    write(out, traj, format='xyz')
                    
                    # Put final result in queue
                    log_queue.put({"type": "final", "xyz": out.getvalue(), "status": "GA complete", "energies": energies, "diversities": diversities})
                except Exception as e:
                    log_queue.put({"type": "error", "message": str(e)})

            # Start GA in a thread
            thread = threading.Thread(target=run_ga)
            thread.start()

            def event_generator():
                while True:
                    try:
                        item = log_queue.get(timeout=1.0)
                        if isinstance(item, str):
                            yield f"{json.dumps({'type': 'log', 'line': item})}\n"
                        elif isinstance(item, dict):
                            yield f"{json.dumps(item)}\n"
                            if item.get("type") in ["final", "error"]:
                                break
                    except queue.Empty:
                        if not thread.is_alive():
                            break
                        continue

            return StreamingResponse(event_generator(), media_type="application/x-ndjson")
        
        else:
            raise HTTPException(status_code=400, detail="Method not supported")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation error: {str(e)}")

def get_svg_thumbnail(atoms):
    """Generate a simple SVG thumbnail for the atoms object without external dependencies"""
    try:
        import numpy as np
        pos = atoms.positions
        symbols = atoms.get_chemical_symbols()
        if len(pos) == 0:
            return None
            
        # Standard projections: use XY 
        # Check if we have a cell for viewbox
        cell = atoms.cell.lengths()
        if all(cell > 0):
            width = float(cell[0])
            height = float(cell[1])
            x_min, y_min = 0.0, 0.0
        else:
            # Fallback to bounding box + padding
            x_min, x_max = float(pos[:, 0].min()), float(pos[:, 0].max())
            y_min, y_max = float(pos[:, 1].min()), float(pos[:, 1].max())
            width = x_max - x_min + 4.0
            height = y_max - y_min + 4.0
            x_min -= 2.0
            y_min -= 2.0

        # Simple color mapping
        colors = {
            'C': '#64748b', 'H': '#f8fafc', 'O': '#ef4444', 
            'N': '#3b82f6', 'S': '#fbbf24', 'Si': '#a855f7',
            'Na': '#10b981', 'Cl': '#84cc16'
        }
        
        svg = [f'<svg viewBox="{x_min} {y_min} {width} {height}" xmlns="http://www.w3.org/2000/svg" style="max-height: 100%; max-width: 100%;">']
        # Background (transparent)
        svg.append(f'<rect x="{x_min}" y="{y_min}" width="{width}" height="{height}" fill="transparent" />')
        
        # Sort indices by Z to get depth sorting
        indices = np.argsort(pos[:, 2])
        for i in indices:
            s = symbols[i]
            color = colors.get(s, '#94a3b8')
            svg.append(f'<circle cx="{pos[i,0]}" cy="{pos[i,1]}" r="0.9" fill="{color}" stroke="#0f172a" stroke-width="0.15" />')
        
        svg.append('</svg>')
        return "".join(svg)
    except Exception as e:
        print(f"Error in custom SVG generation: {e}")
        return None

@app.post("/db/save")
def save_to_db(req: SaveDbRequest):
    """Save the current structure to the database with energy calculation"""
    if current_structure_state["atoms"] is None:
        raise HTTPException(status_code=400, detail="No current structure to save")
    
    atoms = current_structure_state["atoms"].copy()
    
    # Formula (this should work fine)
    try:
        formula = atoms.get_chemical_formula()
    except Exception as e:
        print(f"Error calculating formula: {e}")
        formula = "Unknown"

    # Ensure atoms have a cell and PBC for FF and SVG
    if not atoms.cell or all(atoms.cell.lengths() == 0):
        atoms.center(vacuum=5.0)
        atoms.set_pbc(True)

    # Calculate energy
    energy = None
    try:
        print("Calculating energy for DB storage...")
        calc = None
        try:
            # Try 5M first as requested
            calc = methods.get_calculator("5M")
            atoms.calc = calc
            energy = float(atoms.get_potential_energy())
            print("Successfully used 5M model")
        except Exception as e5m:
            print(f"MatterSim 5M model failed or not found: {e5m}. Falling back to default.")
            # Fallback to default
            calc = methods.get_calculator("default")
            atoms.calc = calc
            energy = float(atoms.get_potential_energy())
            print("Successfully used default model")
    except Exception as e:
        print(f"Error calculating energy even with fallback: {e}")
        energy = None
    
    # Generate image thumbnail (prefer frontend capture, fallback to SVG)
    image_data = req.image
    if not image_data or len(image_data) < 200:
        if image_data:
            print(f"Received image data too small ({len(image_data)} chars), falling back to SVG")
        try:
            image_data = get_svg_thumbnail(atoms)
            if image_data:
                print(f"Generated SVG fallback thumbnail: {len(image_data)} chars")
        except Exception as e:
            print(f"Error generating SVG image: {e}")
            image_data = None
    else:
        print(f"Using captured PNG image from frontend: {len(image_data)} chars")
    
    out = io.StringIO()
    write(out, atoms, format='extxyz')
    xyz_data = out.getvalue()
    
    name = current_structure_state["name"] or "Unnamed Structure"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO saved_structures (name, timestamp, xyz_data, energy, formula, image) VALUES (?, ?, ?, ?, ?, ?)", 
                   (name, timestamp, xyz_data, energy, formula, image_data))
    conn.commit()
    conn.close()
    
    return {
        "status": "Structure saved to database" + (" (using fallback model)" if energy is not None and atoms.calc is not None and "5M" not in str(atoms.calc) else ""),
        "name": name, 
        "timestamp": timestamp, 
        "energy": energy, 
        "formula": formula
    }

@app.delete("/db/remove/{id}")
def remove_from_db(id: int):
    """Remove a structure from the database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM saved_structures WHERE id = ?", (id,))
    conn.commit()
    deleted = cursor.rowcount
    conn.close()
    
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Structure not found")
    
    return {"status": "Structure removed from database"}

@app.get("/db/list")
def list_db_structures(search: Optional[str] = None):
    """List structures in database with optional formula search and energy sorting"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    query = "SELECT id, name, timestamp, energy, formula, image FROM saved_structures"
    params = []
    
    if search:
        query += " WHERE formula LIKE ?"
        params.append(f"%{search}%")
    
    query += " ORDER BY energy ASC"
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    
    return [{
        "id": r[0], 
        "name": r[1], 
        "timestamp": r[2], 
        "energy": r[3], 
        "formula": r[4],
        "image": r[5]
    } for r in rows]

@app.get("/db/load/{id}")
def load_from_db(id: int):
    """Load a structure from the database by ID"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name, xyz_data FROM saved_structures WHERE id = ?", (id,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        raise HTTPException(status_code=404, detail="Structure not found in database")
    
    name, xyz_data = row
    
    # Read Extended XYZ back into atoms object
    atoms_io = io.StringIO(xyz_data)
    atoms = read(atoms_io, format='extxyz')
    
    # Update current state
    current_structure_state["name"] = f"DB:{name}"
    current_structure_state["atoms"] = atoms.copy()
    
    return {"xyz": xyz_data, "name": name}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
