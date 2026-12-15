from ase.build import molecule, graphene, graphene_nanoribbon, bulk
from ase import Atoms
from ase.build import bulk, stack
from ase.constraints import FixAtoms
from ase.data.pubchem import pubchem_atoms_search
import numpy as np

def apply_lattice_dims(atoms, lx=None, ly=None, lz=None):
    """Adjust lattice dimensions by applying calculated vacuum padding."""
    # Get current atomic span
    pos = atoms.positions
    if len(pos) == 0:
        return atoms
    
    # Calculate span for each axis
    for i, target in enumerate([lx, ly, lz]):
        if target is not None:
            span = np.max(pos[:, i]) - np.min(pos[:, i])
            # vacuum = (target - span) / 2
            vac = max(0.01, (target - span) / 2.0)
            atoms.center(vacuum=vac, axis=i)
    return atoms

def graphene_sheets(n_x=10, n_y=10, lx=None, ly=None, lz=None):
    atoms = graphene(formula='C2', a=2.46, vacuum=10.0)
    atoms = atoms * (n_x, n_y, 1)

    # Convert to Bilayer
    layer2 = atoms.copy()
    # Shift layer2 by 3.35/2 Angstroms in z
    layer2.positions[:, 2] += 3.35/2
    layer2.positions[:, 0] += 1.42
    #atoms.extend(layer2)
    
    #pos = np.random.uniform(0, 1.0, (1, 3))
    #pos[:, 2] = 5.0
    #pos[:, 0] += 8.0
    #pos[:, 1] += 8.0
    #atom1 = Atoms(f"C1", positions=pos)
    #atoms.extend(atom1)

    # Apply lattice dimensions
    apply_lattice_dims(atoms, lx, ly, lz)

    # Add velocities
    #velocities = np.zeros((len(atoms), 3))
    # First structure moves in +Z
    #velocities[:len(atoms)-1, 2] = 0
    # Second structure moves in -Z
    #velocities[len(atoms)-1:, 2] = 3.0
    
    #atoms.set_velocities(velocities)
 
        
    return atoms

def graphene_ribbons():
    atoms = graphene_nanoribbon(4, 4, type='armchair', saturated=False, vacuum=5.0)

    # Convert to Bilayer
    layer2 = atoms.copy()
    # Shift layer2 by 3.35/2 Angstroms in y (standard stacking for bilayer in Y)
    layer2.positions[:, 1] += 3.35/2
    layer2.positions[:, 0] += 1.42
    atoms.extend(layer2)
    # Center the atoms and set PBC (index 1 / Y as False)
    atoms.center(vacuum=5.0, axis=1) # Increase vacuum in non-periodic Y
    return atoms

def graphene_ribbons_dopped():
    atoms = graphene_nanoribbon(4, 4, type='armchair', saturated=False, vacuum=5.0)
    # Convert to Bilayer
    layer2 = atoms.copy()
    # Shift layer2 by 3.35/2 Angstroms in y (standard stacking for bilayer in Y)
    layer2.positions[:, 1] += 3.35
    layer2.positions[:, 0] += 1.42
    atoms.extend(layer2)
    # Intercalation: Add Na atoms between layers
    add_positions = []
    # Place 4 Na atoms along the ribbon length to act as anchors
    add_positions.append([atoms.positions[0, 0] + 0.71, atoms.positions[0, 1] + 3.35/2, atoms.positions[0, 2]])
    add_positions.append([atoms.positions[10, 0] + 0.71, atoms.positions[10, 1] + 3.35/2, atoms.positions[10, 2]])
    add_positions.append([atoms.positions[20, 0] + 0.71, atoms.positions[20, 1] + 3.35/2, atoms.positions[20, 2]])
    add_positions.append([atoms.positions[30, 0] + 0.71, atoms.positions[30, 1] + 3.35/2, atoms.positions[30, 2]])
    add_positions.append([atoms.positions[0, 0] + 0.71 - 3.35, atoms.positions[0, 1] + 3.35/2, atoms.positions[0, 2]])
    add_positions.append([atoms.positions[10, 0] + 0.71 - 3.35, atoms.positions[10, 1] + 3.35/2, atoms.positions[10, 2]])
    add_positions.append([atoms.positions[20, 0] + 0.71 - 3.35, atoms.positions[20, 1] + 3.35/2, atoms.positions[20, 2]])
    add_positions.append([atoms.positions[30, 0] + 0.71 - 3.35, atoms.positions[30, 1] + 3.35/2, atoms.positions[30, 2]])
    add_atoms = Atoms('Na8', positions=add_positions)
    atoms.extend(add_atoms)
    # Center the atoms and set PBC (index 1 / Y as False)
    atoms.center(vacuum=5.0, axis=1) # Increase vacuum in non-periodic Y
    return atoms

def C20_fullerene():
    coords = [
        [0.0000, 1.0000, 1.6180], [0.0000, -1.0000, 1.6180],
        [0.0000, 1.0000, -1.6180], [0.0000, -1.0000, -1.6180],
        [1.0000, 1.6180, 0.0000], [-1.0000, 1.6180, 0.0000],
        [1.0000, -1.6180, 0.0000], [-1.0000, -1.6180, 0.0000],
        [1.6180, 0.0000, 1.0000], [-1.6180, 0.0000, 1.0000],
        [1.6180, 0.0000, -1.0000], [-1.6180, 0.0000, -1.0000],
        [0.6180, 0.6180, 0.6180], [0.6180, 0.6180, -0.6180],
        [0.6180, -0.6180, 0.6180], [0.6180, -0.6180, -0.6180],
        [-0.6180, 0.6180, 0.6180], [-0.6180, 0.6180, -0.6180],
        [-0.6180, -0.6180, 0.6180], [-0.6180, -0.6180, -0.6180]
    ]
    coords = np.array(coords) * 0.7
    atoms = Atoms('C20', positions=coords)
    atoms.set_pbc(True)
    # Default vacuum
    atoms.center(vacuum=10.0)
    return atoms

def silicon_crystal(n_x=2, n_y=2, n_z=2, lx=None, ly=None, lz=None):
    """Diamond cubic silicon crystal with supercell dimensions."""
    # Diamond silicon lattice constant is approx 5.43 Angstroms
    atoms = bulk('Si', 'diamond', a=5.43)
    # Applied supercell dimensions
    atoms = atoms * (n_x, n_y, n_z)
    
    # Set PBC
    atoms.set_pbc(True)
    
    # Apply lattice dimensions
    apply_lattice_dims(atoms, lx+5, ly+5, lz+5)
    
    return atoms

def silicon_crystal_doped(n_x=5, n_y=5, n_z=3, lx=None, ly=None, lz=None):

    # 1. Create the Strained Silicon Nanosheet
    si_bulk = bulk('Si', 'diamond', a=5.43)
    nanosheet = si_bulk * (n_x, n_y, n_z)

    # Apply 1% tensile strain to X-axis
    cell = nanosheet.get_cell()
    cell[0, 0] *= 1.01 
    nanosheet.set_cell(cell, scale_atoms=True)

    # 2. Doping: Swap one Silicon for Boron
    nanosheet[len(nanosheet)//3].symbol = 'B'

    # 3. Create the Gate Layer (HfO2)
    hf_oxide = bulk('HfO2', 'fluorite', a=5.12)
    gate_layer = hf_oxide * (n_x, n_y, 1)

    # 4. Stack them (The Fix is here: maxstrain=None and fix=0)
    # fix=0 ensures the HfO2 conforms to the Silicon's lattice size
    full_structure = stack(nanosheet, gate_layer, axis=2, distance=2.1, 
                       maxstrain=None, fix=0)

    # 5. Set Boundary Conditions
    full_structure.set_pbc([True, True, False])
    full_structure.center(vacuum=10.0, axis=2)

    # 1. Find the absolute lowest Z-coordinate in the entire structure
    positions = full_structure.get_positions()
    min_x = np.min(positions[:, 0])

    bottom_indices = [i for i in range(len(nanosheet)) if i % 6 < 2]

    # 1. FIX THE SUBSTRATE
    # We freeze the bottom-most layer of Silicon so it stays a perfect crystal.
    # This prevents the whole sheet from curling up.
    constraint = FixAtoms(indices=bottom_indices)
    full_structure.set_constraint(constraint)

    print(f"Structure built successfully! Total atoms: {len(full_structure)}")

    atoms = full_structure

    # Add velocities
    #velocities = np.zeros((len(atoms), 3))
    # First structure moves in +Z
    #velocities[:9, 2] = 0.6
    # Second structure moves in -Z
    #velocities[9:, 2] = -0.6
    
    #atoms.set_velocities(velocities)

    #atoms.set_pbc(True)
    #atoms.center(vacuum=10.0)
    return atoms

def C20_fullerene_1():
    # 1. Setup Base Components
    si_unit = bulk('Si', 'diamond', a=5.43)
    sheet = si_unit * (4, 4, 2)

    hf_unit = bulk('HfO2', 'fluorite', a=5.12)
    gate_layer = hf_unit * (4, 4, 1)

    # 2. Build the Multi-Layer Stack
    # Layer 1: Bottom Silicon
    # Layer 2: Middle Silicon (The one we will dope)
    # Layer 3: Gate Dielectric (HfO2) on top of the middle sheet
    # Layer 4: Top Silicon
    mid_sheet_with_gate = stack(sheet, gate_layer, axis=2, distance=2.1, maxstrain=None, fix=0)
    stack_3layer = stack(sheet, mid_sheet_with_gate, axis=2, distance=8.0, maxstrain=None, fix=0)
    full_system = stack(stack_3layer, sheet, axis=2, distance=8.0, maxstrain=None, fix=0)

    # 3. Apply Global 1% Tensile Strain (X-axis)
    cell = full_system.get_cell()
    cell[0, 0] *= 1.01 
    full_system.set_cell(cell, scale_atoms=True)

    # 4. Doping the middle sheet
    # Finding the center of the middle Si layer (atoms index ~128-255)
    full_system[192].symbol = 'B'

    # 5. Fix the Foundation
    # We fix the bottom layer of the FIRST silicon sheet
    bottom_z = np.min(full_system.positions[:, 2])
    mask = full_system.positions[:, 2] < (bottom_z + 1.0)
    full_system.set_constraint(FixAtoms(mask=mask))

    # 6. Final Boundary Conditions
    full_system.set_pbc([True, True, False])
    full_system.center(vacuum=15.0, axis=2)

    print(f"Total atoms: {len(full_system)}")
    print(f"System Layers: Si (Bottom) -> [Si-B + HfO2] (Middle) -> Si (Top)")
    return full_system

def random_structure(n_atoms=20, atom_type='C', n_atoms2=0, atom_type2='H', box_size=4.0, planar=False):
    pos = np.random.uniform(0, box_size, (n_atoms, 3))
    if planar:
        pos[:, 2] = 5.0
    atoms = Atoms(f"{atom_type}{n_atoms}", positions=pos)
    
    if n_atoms2 > 0:
        pos2 = np.random.uniform(0, box_size, (n_atoms2, 3))
        if planar:
            pos2[:, 2] = 5.0
        atoms2 = Atoms(f"{atom_type2}{n_atoms2}", positions=pos2)
        atoms.extend(atoms2)
        
    # Set periodic boundary conditions and cell size to represent the box
    atoms.set_pbc(True)
    # Default vacuum
    atoms.center(vacuum=10.0)
    return atoms

STRUCTURES = {
    "Graphene Sheets": graphene_sheets,
    "Graphene Ribbons": graphene_ribbons,
    "Graphene Ribbons (Doped)": graphene_ribbons_dopped,
    "C20 Fullerene": C20_fullerene,
    "Silicon Crystal": silicon_crystal,
    "Silicon Crystal (Doped)": silicon_crystal_doped,
    "Random Structure": random_structure
}

def get_structure(name, **kwargs):
    if name in STRUCTURES:
        # Pass kwargs to functions that accept them
        if name == "Graphene Sheets":
            return STRUCTURES[name](**{k: v for k, v in kwargs.items() if k in ['n_x', 'n_y', 'lx', 'ly', 'lz']})
        elif name == "Silicon Crystal" or name == "Silicon Crystal (Doped)":
            return STRUCTURES[name](**{k: v for k, v in kwargs.items() if k in ['n_x', 'n_y', 'n_z', 'lx', 'ly', 'lz']})

        elif name == "Random Structure":
            # Filter kwargs for random structure
            rs_kwargs = {k: v for k, v in kwargs.items() if k in ['n_atoms', 'atom_type', 'n_atoms2', 'atom_type2', 'box_size', 'planar']}
            atoms = STRUCTURES[name](**rs_kwargs)
        else:
            atoms = STRUCTURES[name]()
        
        # Apply global lattice settings if provided in kwargs
        # EXCEPT for Silicon Crystal which we want to keep truly periodic
        if name != "Silicon Crystal":
            lx = kwargs.get('lx')
            ly = kwargs.get('ly')
            lz = kwargs.get('lz')
            apply_lattice_dims(atoms, lx, ly, lz)
        return atoms

    return None

def list_structures():
    return list(STRUCTURES.keys())
