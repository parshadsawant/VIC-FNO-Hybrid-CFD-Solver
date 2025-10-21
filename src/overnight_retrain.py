#!/usr/bin/env python3
"""
Overnight Re-training Script (Windows Compatible)
Runs data generation + training automatically
"""

import subprocess
import time
import os
import sys
from datetime import datetime

def run_command(cmd, description):
    """Run command and track time"""
    print("\n" + "="*70)
    print(f"{description}")
    print("="*70)
    start = time.time()
    
    # Use sys.executable to get current Python path
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    # Print output
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    
    elapsed = time.time() - start
    print(f"\n✓ {description} complete! ({elapsed/60:.1f} minutes)")
    
    if result.returncode != 0:
        print(f"⚠ ERROR: {description} failed!")
        return False
    return True

def main():
    start_time = datetime.now()
    print("="*70)
    print(f"OVERNIGHT RETRAINING STARTED: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Get Python executable path
    python_exe = sys.executable
    print(f"\nUsing Python: {python_exe}")
    
    # Step 1: Generate improved training data
    success = run_command(
        f'"{python_exe}" generate_training_data.py',  # Use quotes for Windows paths with spaces
        "Step 1/2: Generating training data (50 samples × 100 timesteps)"
    )
    
    if not success:
        print("\n⚠ Data generation failed. Check errors above.")
        return
    
    # Check if data was generated
    if not os.path.exists('training_data_v2/training_data.pkl'):
        print("\n⚠ ERROR: training_data_v2/training_data.pkl not found!")
        print("Check generate_training_data.py output above.")
        return
    
    # Step 2: Train FNO
    success = run_command(
        f'"{python_exe}" train_fno.py',
        "Step 2/2: Training FNO model (200 epochs)"
    )
    
    if not success:
        print("\n⚠ Training failed. Check errors above.")
        return
    
    # Summary
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds() / 60
    
    print("\n" + "="*70)
    print("🎉 OVERNIGHT RETRAINING COMPLETE!")
    print("="*70)
    print(f"Started:  {start_time.strftime('%H:%M:%S')}")
    print(f"Finished: {end_time.strftime('%H:%M:%S')}")
    print(f"Duration: {total_time:.1f} minutes")
    print("\nGenerated files:")
    
    # Check files
    if os.path.exists('training_data_v2/training_data.pkl'):
        size_mb = os.path.getsize('training_data_v2/training_data.pkl') / (1024*1024)
        print(f"  ✓ training_data_v2/training_data.pkl ({size_mb:.1f} MB)")
    
    if os.path.exists('checkpoints_v2/fno_best.pth'):
        size_kb = os.path.getsize('checkpoints_v2/fno_best.pth') / 1024
        print(f"  ✓ checkpoints_v2/fno_best.pth ({size_kb:.1f} KB)")
    
    if os.path.exists('checkpoints_v2/training_history.png'):
        print(f"  ✓ checkpoints_v2/training_history.png")
    
    print("\nNext step:")
    print(f"  Run: {python_exe} vic_fno_hybrid_v2.py")
    print("="*70)

if __name__ == "__main__":
    main()
