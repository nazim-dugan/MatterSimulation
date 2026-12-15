from ase.optimize import BFGS
from ase.md.langevin import Langevin
from ase import units
from ase import Atoms
from mattersim.forcefield import MatterSimCalculator
from ase.calculators.calculator import Calculator, all_changes
from pyscf import gto, dft, grad
import os
import traceback
import numpy as np
from ase.io import Trajectory

def prepare_collision_structure(atoms, distance=10.0, velocity=0.1):
    """
    Duplicate the structure and set initial velocities towards each other.
    distance: initial distance between centers of mass along Z axis.
    velocity: initial speed of each structure (opposite directions).
    """
    # Ensure atoms has a cell and PBC for centering
    if not atoms.cell or all(atoms.cell.lengths() == 0):
        atoms.set_cell([20, 20, 20])
        atoms.set_pbc(True)
    
    # Center the first structure at (0, 0, -distance/2) relative to box center
    atoms.center()
    pos1 = atoms.positions.copy()
    pos1[:, 2] -= distance / 2.0
    
    # Create second structure at (0, 0, distance/2)
    atoms2 = atoms.copy()
    pos2 = atoms2.positions.copy()
    pos2[:, 2] += distance / 2.0
    
    # Combine
    combined = atoms.copy()
    combined.set_positions(pos1)
    combined.extend(atoms2)
    combined.positions[len(atoms):] = pos2
    
    # Set velocities
    # ase.Atoms.set_velocities expects (N, 3) array in units of Angstrom/fs * sqrt(amu/eV)? 
    # Actually ASE uses Angstrom/ASE_time_unit. 
    # But we can just use set_velocities with numpy array.
    velocities = np.zeros((len(combined), 3))
    # First structure moves in +Z
    velocities[:len(atoms), 2] = velocity
    # Second structure moves in -Z
    velocities[len(atoms):, 2] = -velocity
    
    combined.set_velocities(velocities)
    
    # Re-center the whole thing and expand box if needed
    combined.center(vacuum=max(5.0, distance))
    
    return combined

class PySCF_Calc(Calculator):
    implemented_properties = ['energy', 'forces']
    def __init__(self, xc='pbe', basis='sto-3g', **kwargs):
        Calculator.__init__(self, **kwargs)
        self.xc = xc
        self.basis = basis

    def calculate(self, atoms=None, properties=['energy'], system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)

        mol_str = [[atom.symbol, atom.position] for atom in atoms]

        # Use spin=0 for now, but UKS allows it to break symmetry
        mol = gto.M(atom=mol_str, basis=self.basis, spin=0, verbose=0)

        # FIX 1: Use Unrestricted Kohn-Sham (UKS)
        mf = dft.UKS(mol)
        #mf = dft.RKS(mol)
        mf.xc = self.xc

        # FIX 2: Increase Grid Quality (shaves off numerical noise)
        #mf.grids.level = 4

        mf = mf.density_fit()
        mf.kernel()

        self.results['energy'] = mf.e_tot * 27.211386

        # FIX 3: Use UKS Gradients
        g_obj = grad.UKS(mf)
        #g_obj = grad.RKS(mf)
        g = g_obj.kernel()

        self.results['forces'] = -g * 51.422067


def get_calculator(model_type="default"):
    if model_type == "5M":
        print("Using MatterSim 5M model")
        return MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth")
    elif model_type == "pyscf":
        print("Using PySCF model")
        return PySCF_Calc(xc='pbe', basis='6-31g*')
    else:
        print("Using MatterSim default model")
        return MatterSimCalculator()

def run_bfgs_optimization(atoms, fmax=0.5, trajectory='opt.traj', model_type="default", log_callback=None):
    """Run BFGS geometry optimization and return the optimized atoms and energy history."""
    try:
        # Ensure calculator is attached or update it if model changed
        atoms.calc = get_calculator(model_type)
        print(atoms.pbc)
        
        msg = f"Starting BFGS optimization with fmax={fmax}..."
        print(msg)
        if log_callback: log_callback(msg)
        
        initial_energy = atoms.get_potential_energy()
        msg = f"Initial Energy: {initial_energy:.4f} eV"
        print(msg)
        if log_callback: log_callback(msg)
        
        energies = []
        def log_energy(a=atoms):
            energies.append(float(a.get_potential_energy()))
            
        opt = BFGS(atoms, trajectory=trajectory, logfile=None)
        opt.attach(log_energy, interval=1)
        # Capture initial energy
        log_energy()
        
        opt.run(fmax=fmax, steps=1000)
        
        final_energy = atoms.get_potential_energy()
        msg = f"Final Energy: {final_energy:.4f} eV"
        print(msg)
        if log_callback: log_callback(msg)
        
        return atoms, energies
    except Exception as e:
        print(f"Error during BFGS optimization: {e}")
        traceback.print_exc()
        raise

def run_langevin_md(atoms, steps=1000, temperature_K=300, friction=0.01, timestep=1.0, trajectory='md.traj', logfile='md.log', model_type="default", log_callback=None):
    """Run Langevin molecular dynamics and return the final atoms and energy history."""
    try:
        # Ensure calculator is attached
        atoms.calc = get_calculator(model_type)
        
        print(f"Starting Langevin MD: {steps} steps at {temperature_K}K...")
        dyn = Langevin(
            atoms,
            timestep=timestep * units.fs,
            temperature_K=temperature_K,
            friction=friction,
            trajectory=trajectory,
            logfile=None  # Disable logfile to avoid file I/O issues
        )
        
        log_lines = []
        energies = []
        
        def collect_energy(a=atoms):
            energies.append(float(a.get_potential_energy()))

        def log_step(a=atoms):
            epot_total = a.get_potential_energy()
            epot = epot_total / len(a)
            ekin = a.get_kinetic_energy() / len(a)
            temp = a.get_temperature()
            line = (f"Step: {dyn.get_number_of_steps():3d} | "
                    f"EPot: {epot:.4f} eV/atom | EKin: {ekin:.4f} eV/atom | "
                    f"T: {temp:5.1f} K")
            print(line)
            if log_callback:
                log_callback(line)
            log_lines.append(line)

        # Capture initial energy
        collect_energy()
        log_step()
        
        # Energy collection at every step for the graph
        dyn.attach(collect_energy, interval=1)
        # Status logging only every 50 steps
        dyn.attach(log_step, interval=50)
        dyn.run(steps)
        print("MD simulation complete!")
        
        # Return the final atoms and energies
        return atoms, energies
    except Exception as e:
        print(f"Error during MD simulation: {e}")
        traceback.print_exc()
        raise


def get_relaxed_candidate(atoms, calc):
    atoms.calc = calc
    atoms.set_pbc(True)
    atoms.center(vacuum=10.0)
    # Fast relaxation for GA screening
    #opt = BFGS(atoms, maxstep=0.1, logfile=None)
    opt = BFGS(atoms, logfile=None)
    try:
        opt.run(fmax=0.5, steps=100)
        return atoms.get_potential_energy(), atoms
    except:
        return 9999, atoms

def crossover(parent1, parent2):
    """Cut-and-splice crossover."""
    n=len(parent1)
    child_pos = np.zeros((n, 3))
    # Cut along the Z-axis (simple and effective)
    n_half=int(n/2)
    child_pos[:n_half] = parent1.positions[:n_half]
    child_pos[n_half:] = parent2.positions[n_half:]
    child = parent1.copy()
    child.set_positions(child_pos)
    # Add a tiny jiggle to prevent exact overlaps at the seam
    child.positions += np.random.normal(0, 0.1, child.positions.shape)
    return child

def run_global_optimization_ga(atoms, generations=10, pop_size=20, pop_trajectory='ga.traj', model_type="default", log_callback=None):

    calc = get_calculator(model_type)

    # --- 1. Initialize Population (20 individuals) ---
    population = []
    msg = "Initializing population..."
    print(msg)
    if log_callback: log_callback(msg)

    energy, atoms = get_relaxed_candidate(atoms, calc)
    for i in range(5):
        population.append((energy, atoms.copy()))

    for _ in range(pop_size-5):
        pos = np.random.uniform(0, 5.0, (len(atoms), 3))
        newatoms=atoms.copy()
        newatoms.set_positions(pos)
        energy, atoms = get_relaxed_candidate(newatoms, calc)
        population.append((energy, atoms))


    msg = "Starting GA optimization..."
    print(msg)
    if log_callback: log_callback(msg)

    best_energies = []
    diversities = []
    history_traj = Trajectory(pop_trajectory, 'w')

    # --- 2. Evolution Loop ---
    for gen in range(generations):
        # Sort by energy (lowest first)
        population.sort(key=lambda x: x[0])
        best_e, best_atoms = population[0]
        history_traj.write(best_atoms)
        best_energies.append(float(best_e))
        
        # Calculate diversity (std dev of energies)
        current_energies = [e for e, a in population]
        diversities.append(float(np.std(current_energies)))

        msg = f"Gen {gen} | Best Energy: {best_e:.4f} eV | Diversity: {diversities[-1]:.4f}"
        print(msg)
        if log_callback: log_callback(msg)

        new_population = []
        new_population.append((best_e, population[0][1].copy()))
        for i in range(1, 5):
            population[i][1].positions += np.random.normal(0, 0.5, population[i][1].positions.shape)
            energy, relaxed_child = get_relaxed_candidate(population[i][1], calc)
            new_population.append((energy, relaxed_child)) # Elite survives

        pairs = [(-1, -1)]
        for i in range(pop_size-6):
            # Selection: Pick two random parents from the top elites
            select_range = min(10, len(population))

            (idx1, idx2) = (-1, -1)
            while (idx1, idx2) in pairs:
                idx1, idx2 = np.random.choice(select_range, 2, replace=False)
                if idx1 > idx2:
                    idx1, idx2 = idx2, idx1

            pairs.append((idx1, idx2))

            p1, p2 = population[idx1][1], population[idx2][1]

            # Crossover
            child = crossover(p1, p2)

            # Mutation: 30% chance to jiggle
            if np.random.rand() < 0.3:
                child.positions += np.random.normal(0, 0.5, child.positions.shape)

            energy, relaxed_child = get_relaxed_candidate(child, calc)
            new_population.append((energy, relaxed_child))

        population = new_population

    msg = "GA complete."
    print(msg)
    if log_callback: log_callback(msg)
    
    population.sort(key=lambda x: x[0])
    best_e, best_atoms = population[0]
    history_traj.write(best_atoms)
    
    msg = f"Final | Best Energy: {best_e:.4f} eV"
    print(msg)
    if log_callback: log_callback(msg)
    
    # Return best atoms, history of best energies, and diversities
    return best_atoms, best_energies, diversities
