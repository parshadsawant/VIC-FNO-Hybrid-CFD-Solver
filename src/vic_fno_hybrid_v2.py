#!/usr/bin/env python3
"""
VIC + FNO HYBRID SOLVER
Integrates trained FNO with VIC solver to reduce L2 error

This combines:
- Your validated VIC solver (vic_hardconstraints.py)
- Trained FNO model (checkpoints/fno_best.pth)
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import torch
import os

# CORRECTED: Import from your VIC solver file
from vic_hardconstraints import (
    VICConfig, VICSolver, TestCases, LambOseenVortex,
    Particles, FastInterpolation, PoissonSolver, HardConstraintEnforcer
)

# Import FNO model
from fno_model import load_fno_model

class VICSolverWithFNO(VICSolver):
    """
    VIC solver enhanced with FNO error correction
    
    Pipeline:
    1. P2M: Particles → Grid (standard VIC)
    2. FNO: Correct interpolation errors
    3. Hard Constraints: Enforce physics (still perfect!)
    4. Continue with corrected vorticity field
    """
    
    def __init__(self, config, fno_model_path='checkpoints/fno_best.pth', use_fno=True):
        super().__init__(config)
        
        self.use_fno = use_fno
        
        if self.use_fno:
            # Check if model file exists
            if not os.path.exists(fno_model_path):
                print(f"⚠ WARNING: FNO model not found at {fno_model_path}")
                print(f"  Falling back to VIC-only mode")
                self.use_fno = False
                self.fno_model = None
            else:
                # Load trained FNO
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.fno_model = load_fno_model(fno_model_path, device=self.device)
                print(f"✓ FNO model loaded from {fno_model_path}")
                print(f"  Device: {self.device}")
        else:
            self.fno_model = None
            print("ℹ Running in VIC-only mode (baseline)")
        
        # Track FNO corrections
        self.fno_correction_magnitude = []
    
    def step(self, particles, dt=None):
        """VIC timestep with optional FNO correction"""
        if dt is None:
            dt = self.config.dt

        # === STEP 1: Standard VIC P2M ===
        self.omega_grid = FastInterpolation.particles_to_grid_fast(particles, self.config)
        
        # === STEP 2: FNO CORRECTION (NEW!) ===
        if self.use_fno and self.fno_model is not None:
            omega_before = self.omega_grid.copy()
            self.omega_grid = self.apply_fno_correction(self.omega_grid)
            
            # Track correction magnitude
            correction = np.linalg.norm(self.omega_grid - omega_before)
            self.fno_correction_magnitude.append(correction)
        
        # === STEP 3: Poisson Solve (unchanged) ===
        self.psi = self.poisson.solve(self.omega_grid)
        self.u_grid, self.v_grid = self.poisson.compute_velocity(self.psi)

        # === STEP 4: Hard Constraints (still perfect!) ===
        constraint_start = time.time()
        particles, self.omega_grid, self.u_grid, self.v_grid = \
            self.constraints.enforce_all(particles, self.omega_grid, self.u_grid, self.v_grid)
        constraint_time = time.time() - constraint_start

        # === STEP 5: M2P (unchanged) ===
        velocities = FastInterpolation.grid_to_particles_fast(
            self.u_grid, self.v_grid, particles, self.config
        )

        # === STEP 6: Advect Particles (unchanged) ===
        particles_new = particles.copy()
        particles_new.pos = particles.pos + velocities * dt
        particles_new.pos[:, 0] = particles_new.pos[:, 0] % self.config.Lx
        particles_new.pos[:, 1] = particles_new.pos[:, 1] % self.config.Ly
        particles_new.velocity = velocities

        # === STEP 7: Viscous Diffusion (unchanged) ===
        omega_hat = np.fft.fft2(self.omega_grid)
        diffusion = np.exp(-self.config.nu * self.poisson.k_squared * dt)
        self.omega_grid = np.fft.ifft2(omega_hat * diffusion).real

        self.time += dt
        self.iteration += 1

        if self.iteration % self.config.diagnostic_interval == 0:
            self.record_diagnostics(particles_new, constraint_time)

        return particles_new
    
    def apply_fno_correction(self, omega_grid):
        """
        Apply FNO correction to vorticity field
        
        FNO predicts the error: Δω = ω_analytical - ω_VIC
        Corrected field: ω_corrected = ω_VIC + Δω
        """
        # Convert numpy → PyTorch
        omega_tensor = torch.tensor(omega_grid, dtype=torch.float32)
        omega_tensor = omega_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        omega_tensor = omega_tensor.to(self.device)
        
        # FNO inference
        with torch.no_grad():
            delta_omega = self.fno_model(omega_tensor)
        
        # Apply correction
        omega_corrected = omega_tensor + delta_omega
        
        # Convert PyTorch → numpy
        omega_corrected = omega_corrected.squeeze().cpu().numpy()
        
        return omega_corrected

def run_comparison():
    """
    Compare VIC baseline vs VIC+FNO hybrid
    Shows side-by-side results
    """
    
    print("="*70)
    print("VIC + FNO HYBRID - COMPARISON TEST")
    print("="*70)
    
    # Configuration (same as your validation)
    config = VICConfig(
        nx=64, ny=64,
        reynolds=100,
        dt=0.015,
        verbose=False  # Quiet mode for cleaner output
    )
    
    # Test parameters
    Gamma = 2*np.pi
    r_core = 0.5
    
    print("\n" + "="*70)
    print("INITIALIZING SOLVERS")
    print("="*70)
    
    # Initialize both solvers
    print("\n1. VIC Baseline (no FNO)...")
    solver_vic = VICSolver(config)
    
    print("\n2. VIC + FNO Hybrid...")
    solver_fno = VICSolverWithFNO(config, 
                               fno_model_path='checkpoints_v2/fno_best.pth',  # V2!
                               use_fno=True)
    # Create identical initial conditions
    print("\n3. Creating initial conditions...")
    particles_vic = TestCases.single_vortex(config, Gamma=Gamma, r_core=r_core)
    particles_fno = TestCases.single_vortex(config, Gamma=Gamma, r_core=r_core)
    
    # Analytical reference
    analytical = LambOseenVortex(Gamma=Gamma, r_core_0=r_core, nu=config.nu)
    
    print("\n" + "="*70)
    print("RUNNING COMPARISON (100 timesteps)")
    print("="*70)
    
    n_steps = 100
    results = {
        'time': [],
        'l2_vic': [],
        'l2_fno': [],
        'peak_vic': [],
        'peak_fno': [],
        'improvement': []
    }
    
    start_time = time.time()
    
    for step in range(n_steps):
        # Advance both solvers
        particles_vic = solver_vic.step(particles_vic)
        particles_fno = solver_fno.step(particles_fno)
        
        # Validate every 10 steps
        if step % 10 == 0 and step > 0:
            # Compute errors
            l2_vic, peak_vic, _ = solver_vic.validate_against_analytical(analytical)
            l2_fno, peak_fno, _ = solver_fno.validate_against_analytical(analytical)
            
            improvement = (l2_vic - l2_fno) * 100  # Absolute improvement in %
            
            results['time'].append(solver_vic.time)
            results['l2_vic'].append(l2_vic * 100)
            results['l2_fno'].append(l2_fno * 100)
            results['peak_vic'].append(peak_vic * 100)
            results['peak_fno'].append(peak_fno * 100)
            results['improvement'].append(improvement)
            
            # Print progress
            print(f"t={solver_vic.time:.3f}: "
                  f"VIC={l2_vic*100:5.2f}%, "
                  f"FNO={l2_fno*100:5.2f}%, "
                  f"Δ={improvement:+5.2f}%")
    
    elapsed = time.time() - start_time
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"Simulation time: {elapsed:.1f} seconds\n")
    
    print(f"VIC BASELINE:")
    print(f"  Final L2 error:   {results['l2_vic'][-1]:6.2f}%")
    print(f"  Final peak error: {results['peak_vic'][-1]:6.2f}%")
    
    print(f"\nVIC + FNO HYBRID:")
    print(f"  Final L2 error:   {results['l2_fno'][-1]:6.2f}%")
    print(f"  Final peak error: {results['peak_fno'][-1]:6.2f}%")
    
    print(f"\nIMPROVEMENT:")
    improvement_abs = results['l2_vic'][-1] - results['l2_fno'][-1]
    improvement_rel = (improvement_abs / results['l2_vic'][-1]) * 100
    print(f"  L2 error reduced:     {improvement_abs:+.2f}% (absolute)")
    print(f"  Relative improvement: {improvement_rel:+.1f}%")
    
    if results['l2_fno'][-1] < 5.0:
        print(f"\n✓✓✓ SUCCESS: L2 error < 5% target achieved!")
    elif improvement_abs > 0:
        print(f"\n✓ IMPROVEMENT: FNO reduced error, but target not met")
    else:
        print(f"\n⚠ WARNING: FNO did not improve results")
    
    print("="*70)
    
    # Generate comparison plots
    plot_comparison(results, solver_vic, solver_fno, analytical)
    
    return results

def plot_comparison(results, solver_vic, solver_fno, analytical):
    """Generate comparison plots"""
    
    print("\nGenerating comparison plots...")
    
    fig = plt.figure(figsize=(16, 10))
    
    # Get final fields for visualization
    xc, yc = solver_vic.config.Lx/2, solver_vic.config.Ly/2
    omega_exact = analytical.vorticity_field(
        solver_vic.x_grid, solver_vic.y_grid, xc, yc, solver_vic.time
    )
    
    # Determine common color scale
    vmax = max(np.max(np.abs(omega_exact)), 
               np.max(np.abs(solver_vic.omega_grid)),
               np.max(np.abs(solver_fno.omega_grid)))
    
    # Row 1: Vorticity fields
    ax1 = plt.subplot(2, 4, 1)
    ax1.contourf(solver_vic.x_grid, solver_vic.y_grid, solver_vic.omega_grid,
                 levels=30, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax1.set_title(f'VIC Baseline\n(t={solver_vic.time:.2f})')
    ax1.set_aspect('equal')
    
    ax2 = plt.subplot(2, 4, 2)
    ax2.contourf(solver_fno.x_grid, solver_fno.y_grid, solver_fno.omega_grid,
                 levels=30, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax2.set_title(f'VIC + FNO\n(t={solver_fno.time:.2f})')
    ax2.set_aspect('equal')
    
    ax3 = plt.subplot(2, 4, 3)
    ax3.contourf(solver_vic.x_grid, solver_vic.y_grid, omega_exact,
                 levels=30, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax3.set_title('Analytical\n(Lamb-Oseen)')
    ax3.set_aspect('equal')
    
    ax4 = plt.subplot(2, 4, 4)
    error_vic = solver_vic.omega_grid - omega_exact
    error_fno = solver_fno.omega_grid - omega_exact
    error_max = max(np.max(np.abs(error_vic)), np.max(np.abs(error_fno)))
    ax4.contourf(solver_vic.x_grid, solver_vic.y_grid, error_fno - error_vic,
                 levels=20, cmap='RdBu_r', vmin=-error_max, vmax=error_max)
    ax4.set_title('FNO Correction Effect\n(negative = improvement)')
    ax4.set_aspect('equal')
    
    # Row 2: Metrics
    ax5 = plt.subplot(2, 4, 5)
    ax5.plot(results['time'], results['l2_vic'], 'b-', linewidth=2, label='VIC Baseline')
    ax5.plot(results['time'], results['l2_fno'], 'r-', linewidth=2, label='VIC + FNO')
    ax5.axhline(5.0, color='k', linestyle='--', alpha=0.5, label='5% Target')
    ax5.set_xlabel('Time')
    ax5.set_ylabel('L2 Error (%)')
    ax5.set_title('L2 Error Comparison')
    ax5.legend(loc='best')
    ax5.grid(True, alpha=0.3)
    
    ax6 = plt.subplot(2, 4, 6)
    ax6.plot(results['time'], results['peak_vic'], 'b-', linewidth=2, label='VIC Baseline')
    ax6.plot(results['time'], results['peak_fno'], 'r-', linewidth=2, label='VIC + FNO')
    ax6.axhline(10.0, color='k', linestyle='--', alpha=0.5, label='10% Target')
    ax6.set_xlabel('Time')
    ax6.set_ylabel('Peak Error (%)')
    ax6.set_title('Peak Vorticity Error')
    ax6.legend(loc='best')
    ax6.grid(True, alpha=0.3)
    
    ax7 = plt.subplot(2, 4, 7)
    ax7.plot(results['time'], results['improvement'], 'g-', linewidth=2)
    ax7.axhline(0, color='k', linestyle='-', alpha=0.3)
    ax7.fill_between(results['time'], 0, results['improvement'], 
                     where=np.array(results['improvement'])>0, 
                     color='green', alpha=0.3, label='Improvement')
    ax7.fill_between(results['time'], 0, results['improvement'], 
                     where=np.array(results['improvement'])<0, 
                     color='red', alpha=0.3, label='Degradation')
    ax7.set_xlabel('Time')
    ax7.set_ylabel('L2 Error Reduction (%)')
    ax7.set_title('FNO Improvement Over Time')
    ax7.legend(loc='best')
    ax7.grid(True, alpha=0.3)
    
    ax8 = plt.subplot(2, 4, 8)
    if len(solver_fno.fno_correction_magnitude) > 0:
        correction_times = np.linspace(0, solver_fno.time, len(solver_fno.fno_correction_magnitude))
        ax8.plot(correction_times, solver_fno.fno_correction_magnitude, 'purple', linewidth=2)
        ax8.set_xlabel('Time')
        ax8.set_ylabel('||FNO Correction||')
        ax8.set_title('FNO Correction Magnitude')
        ax8.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('vic_fno_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: vic_fno_comparison.png")
    plt.close()

if __name__ == "__main__":
    print("\n" + "="*70)
    print("VIC + FNO HYBRID SOLVER")
    print("Integrating trained FNO with VIC baseline")
    print("="*70)
    
    # Check prerequisites
    import os
    if not os.path.exists('checkpoints_v2/fno_best.pth'):  # CORRECTED!
         print("\n⚠ ERROR: Trained FNO V2 model not found!")
         print("  Expected: checkpoints_v2/fno_best.pth")
         print("  Please complete overnight training first")
         exit(1)

    
    # Run comparison
    results = run_comparison()
    
    print("\n✓ Comparison complete!")
    print("\nGenerated files:")
    print("  - vic_fno_comparison.png (8-panel comparison plot)")
    print("\nNext steps:")
    print("  1. Review vic_fno_comparison.png")
    print("  2. Check if L2 error improved")
    print("  3. If needed, re-train FNO with longer timeseries")
