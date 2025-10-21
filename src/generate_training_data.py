#!/usr/bin/env python3
"""
FAST Parallel Training Data Generation
Uses multiprocessing to leverage all CPU cores
Optimized for speed while maintaining quality
"""

import numpy as np
import pickle
from pathlib import Path
from multiprocessing import Pool, cpu_count
import time

# Import from YOUR existing file
from vic_hardconstraints import (
    VICConfig, VICSolver, LambOseenVortex, 
    Particles, TestCases
)

def generate_single_sample(args):
    """
    Generate one training sample (runs in parallel on separate core)
    
    Args:
        args: tuple of (sample_idx, n_timesteps, Gamma, r_core)
    
    Returns:
        tuple: (sample_idx, sample_data, r_core)
    """
    sample_idx, n_timesteps, Gamma, r_core = args
    
    # Create config (same as your validation)
    config = VICConfig(
        nx=64, ny=64,
        reynolds=100,
        dt=0.015,
        verbose=False  # Quiet mode for parallel processing
    )
    
    # Initialize solver
    solver = VICSolver(config)
    
    # Create particles (using YOUR TestCases class)
    particles = TestCases.single_vortex(config, Gamma=Gamma, r_core=r_core)
    
    # Create analytical reference
    analytical = LambOseenVortex(Gamma=Gamma, r_core_0=r_core, nu=config.nu)
    
    # Collect timesteps
    sample_data = {
        'omega_vic': [],
        'omega_analytical': [],
        'time': [],
        'params': {'Gamma': Gamma, 'r_core': r_core}
    }
    
    for step in range(n_timesteps):
        # Advance VIC simulation
        particles = solver.step(particles)
        
        # Get VIC vorticity (after P2M)
        omega_vic = solver.omega_grid.copy()
        
        # Get analytical solution at same time
        center_x = config.Lx / 2
        center_y = config.Ly / 2
        omega_analytical = analytical.vorticity_field(
            solver.x_grid, solver.y_grid, center_x, center_y, solver.time
        )
        
        sample_data['omega_vic'].append(omega_vic)
        sample_data['omega_analytical'].append(omega_analytical)
        sample_data['time'].append(solver.time)
    
    return sample_idx, sample_data, r_core

def generate_training_dataset_parallel(n_samples=30, n_timesteps=75, output_dir='training_data_v2'):
    """
    Generate training data using ALL CPU cores (parallel processing)
    
    Creates pairs of:
    - omega_vic: VIC solver output (has ~14% L2 error)
    - omega_analytical: Exact Lamb-Oseen solution
    - error: what FNO needs to learn
    
    Args:
        n_samples: Number of different vortex configurations
        n_timesteps: Number of timesteps per configuration
        output_dir: Output directory
    
    Returns:
        List of sample data
    """
    
    Path(output_dir).mkdir(exist_ok=True)
    
    # Determine number of cores
    n_cores = cpu_count()
    n_workers = min(n_cores, n_samples)  # Don't use more workers than samples
    
    print(f"\n{'='*70}")
    print(f"FAST PARALLEL TRAINING DATA GENERATION")
    print(f"{'='*70}")
    print(f"CPU cores available: {n_cores}")
    print(f"Parallel workers: {n_workers}")
    print(f"Samples: {n_samples} (different vortex configurations)")
    print(f"Timesteps per sample: {n_timesteps}")
    print(f"Total training pairs: {n_samples * n_timesteps}")
    print(f"Expected speedup: ~{n_workers}× faster than sequential")
    print(f"{'='*70}\n")
    
    # Prepare arguments for parallel processing
    Gamma = 2 * np.pi  # Standard circulation
    np.random.seed(42)  # For reproducibility
    args_list = []
    
    print("Preparing sample configurations...")
    for sample_idx in range(n_samples):
        r_core = np.random.uniform(0.4, 0.6)  # Vary core radius
        args_list.append((sample_idx, n_timesteps, Gamma, r_core))
    
    # Run in parallel
    start_time = time.time()
    all_data = [None] * n_samples
    
    print(f"\nGenerating {n_samples} samples using {n_workers} CPU cores...")
    print("Progress: [", end='', flush=True)
    
    completed_count = 0
    progress_step = max(1, n_samples // 20)  # Show 20 progress markers
    
    try:
        with Pool(processes=n_workers) as pool:
            # Use imap_unordered for better performance and progress tracking
            for result in pool.imap_unordered(generate_single_sample, args_list, chunksize=1):
                sample_idx, sample_data, r_core = result
                all_data[sample_idx] = sample_data
                
                completed_count += 1
                
                # Progress bar
                if completed_count % progress_step == 0 or completed_count == n_samples:
                    print("█", end='', flush=True)
    
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user!")
        print("Saving partial data...")
        # Remove None entries
        all_data = [x for x in all_data if x is not None]
        if len(all_data) == 0:
            print("No data to save. Exiting.")
            return None
    
    print(f"] Complete!\n")
    
    elapsed = time.time() - start_time
    
    print(f"{'='*70}")
    print(f"✓ Generation complete!")
    print(f"  Wall time: {elapsed/60:.1f} minutes ({elapsed:.1f} seconds)")
    print(f"  Average: {elapsed/len(all_data):.1f} seconds per sample")
    print(f"  Speedup: ~{n_workers:.0f}× faster than sequential")
    print(f"{'='*70}\n")
    
    # Save dataset
    output_file = Path(output_dir) / 'training_data.pkl'
    print(f"Saving dataset to {output_file}...")
    
    with open(output_file, 'wb') as f:
        pickle.dump(all_data, f)
    
    file_size_mb = output_file.stat().st_size / (1024 * 1024)
    
    print(f"\n{'='*70}")
    print(f"✓ DATASET SAVED: {output_file}")
    print(f"  Samples: {len(all_data)}")
    print(f"  Total pairs: {len(all_data) * n_timesteps}")
    print(f"  File size: {file_size_mb:.2f} MB")
    print(f"{'='*70}")
    
    # Compute statistics
    print(f"\nComputing baseline VIC error statistics...")
    all_errors = []
    
    for sample in all_data:
        for omega_vic, omega_analytical in zip(sample['omega_vic'], sample['omega_analytical']):
            error = np.linalg.norm(omega_vic - omega_analytical) / np.linalg.norm(omega_analytical)
            all_errors.append(error * 100)
    
    print(f"\n{'='*70}")
    print(f"BASELINE VIC ERROR (what FNO will learn to fix):")
    print(f"{'='*70}")
    print(f"  Mean L2 Error: {np.mean(all_errors):.2f}%")
    print(f"  Std L2 Error:  {np.std(all_errors):.2f}%")
    print(f"  Min Error:     {np.min(all_errors):.2f}%")
    print(f"  Max Error:     {np.max(all_errors):.2f}%")
    print(f"  Median Error:  {np.median(all_errors):.2f}%")
    
    # Check if we cover the target error range
    if np.max(all_errors) > 10.0:
        print(f"\n✓ Good coverage: Errors up to {np.max(all_errors):.1f}% (target is ~14%)")
    else:
        print(f"\n⚠ Warning: Max error only {np.max(all_errors):.1f}%")
        print(f"  Consider increasing n_timesteps to cover larger errors")
    
    print(f"{'='*70}\n")
    
    return all_data

if __name__ == "__main__":
    print("\n" + "="*70)
    print("OPTIMIZED PARALLEL TRAINING DATA GENERATION")
    print("="*70)
    print("This will use ALL your CPU cores for maximum speed!")
    print("\nOptimized settings:")
    print("  • Samples: 30 (balanced)")
    print("  • Timesteps: 75 (covers up to t=1.125s)")
    print("  • Total pairs: 2,250 (good for training)")
    print("  • Expected time: 5-10 minutes on 8-core CPU")
    print("="*70 + "\n")
    
    data = generate_training_dataset_parallel(
        n_samples=30,      # Reduced from 50 for speed
        n_timesteps=75,    # Covers t=1.125s (was 100 for t=1.5s)
        output_dir='training_data_v2'
    )
    
    if data is not None:
        print("\n" + "="*70)
        print("✓ TRAINING DATA GENERATION COMPLETE!")
        print("="*70)
        print("\nNext steps:")
        print("  1. Check that training_data_v2/training_data.pkl exists")
        print("  2. Run: python train_fno.py")
        print("  3. Wait for training (~30-60 minutes)")
        print("  4. Run: python vic_fno_hybrid_v2.py")
        print("="*70 + "\n")
