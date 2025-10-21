#!/usr/bin/env python3
"""
FAST FNO Training with Multi-Threading and Early Stopping
Optimized for speed using all CPU cores and PyTorch optimizations
Automatically stops when convergence is reached
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import torch.nn.functional as F
import time
from datetime import datetime

from fno_model import VIC_FNO

class VICDataset(Dataset):
    """Fast dataset for VIC training pairs with caching"""
    
    def __init__(self, data_file='training_data_v2/training_data.pkl'):
        print(f"Loading dataset from {data_file}...")
        start = time.time()
        
        with open(data_file, 'rb') as f:
            self.data = pickle.load(f)
        
        # Pre-compute all pairs and convert to tensors for speed
        print("Pre-processing training pairs...")
        self.pairs = []
        
        for sample_idx, sample in enumerate(self.data):
            for omega_vic, omega_analytical in zip(sample['omega_vic'], sample['omega_analytical']):
                # FNO learns to predict the error
                error = omega_analytical - omega_vic
                
                # Convert to tensors immediately (faster than doing it in __getitem__)
                x = torch.tensor(omega_vic, dtype=torch.float32).unsqueeze(0)
                y = torch.tensor(error, dtype=torch.float32).unsqueeze(0)
                
                self.pairs.append((x, y))
            
            if (sample_idx + 1) % 10 == 0:
                print(f"  Processed {sample_idx + 1}/{len(self.data)} samples...")
        
        elapsed = time.time() - start
        print(f"✓ Loaded {len(self.pairs)} training pairs in {elapsed:.1f} seconds")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        return self.pairs[idx]

def train_fno(epochs=200, batch_size=32, lr=1e-3, save_dir='checkpoints_v2', 
              num_workers=4, patience_early_stop=30):
    """
    Train FNO model with multi-threading, optimizations, and early stopping
    
    Args:
        epochs: Maximum number of training epochs
        batch_size: Batch size (increased from 16 to 32 for speed)
        lr: Learning rate
        save_dir: Directory to save checkpoints
        num_workers: Number of CPU workers for data loading
        patience_early_stop: Stop if no improvement for this many epochs
    """
    
    Path(save_dir).mkdir(exist_ok=True)
    
    print("\n" + "="*70)
    print("FAST FNO TRAINING - OPTIMIZED VERSION WITH EARLY STOPPING")
    print("="*70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if device.type == 'cpu':
        print(f"CPU cores available: {torch.get_num_threads()}")
        print(f"Using {num_workers} data loader workers")
        torch.set_num_threads(torch.get_num_threads())
    
    # Load data
    print("\n" + "="*70)
    dataset = VICDataset('training_data_v2/training_data.pkl')
    print("="*70)
    
    # Split train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"\nDataset split:")
    print(f"  Training samples:   {train_size}")
    print(f"  Validation samples: {val_size}")
    print(f"  Batch size:         {batch_size}")
    print(f"  Batches per epoch:  {len(train_dataset) // batch_size}")
    print(f"  Early stopping:     {patience_early_stop} epochs patience")
    
    # DataLoaders with multi-threading
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=max(1, num_workers // 2),
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if num_workers > 0 else False
    )
    
    # Model
    print("\n" + "="*70)
    print("Initializing FNO model...")
    model = VIC_FNO().to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  Total parameters:     {n_params:,}")
    print(f"  Trainable parameters: {n_trainable:,}")
    print("="*70)
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # FIXED: Removed verbose parameter for compatibility
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )
    
    # Mixed precision training for speed (if on GPU)
    use_amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    if use_amp:
        print("✓ Using automatic mixed precision (AMP) for faster training")
    
    # Early stopping variables
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    history = {'train_loss': [], 'val_loss': [], 'epoch_time': [], 'lr': []}
    
    start_time = datetime.now()
    
    print(f"\nStarting training for up to {epochs} epochs...")
    print("="*70)
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Time':>8} {'LR':>10} {'Status':>15}")
    print("-"*70)
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # === TRAINING ===
        model.train()
        train_loss = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            if use_amp:
                with torch.cuda.amp.autocast():
                    pred = model(x)
                    loss = F.mse_loss(pred, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(x)
                loss = F.mse_loss(pred, y)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # === VALIDATION ===
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                
                if use_amp:
                    with torch.cuda.amp.autocast():
                        pred = model(x)
                        loss = F.mse_loss(pred, y)
                else:
                    pred = model(x)
                    loss = F.mse_loss(pred, y)
                
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Update learning rate and track changes
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        epoch_time = time.time() - epoch_start
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['epoch_time'].append(epoch_time)
        history['lr'].append(current_lr)
        
        # Check for improvement
        status = ""
        if val_loss < best_val_loss:
            improvement = best_val_loss - val_loss
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), f'{save_dir}/fno_best.pth')
            status = f"✓ Best! (↓{improvement:.6f})"
        else:
            epochs_without_improvement += 1
            status = f"No improv ({epochs_without_improvement}/{patience_early_stop})"
        
        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0 or epochs_without_improvement == 1:
            lr_str = f"{current_lr:.2e}"
            print(f"{epoch+1:6d} {train_loss:12.6f} {val_loss:12.6f} {epoch_time:7.1f}s {lr_str:>10} {status:>15}")
            
            # Print LR change notification
            if old_lr != current_lr:
                print(f"       → Learning rate reduced: {old_lr:.2e} → {current_lr:.2e}")
        
        # EARLY STOPPING CHECK
        if epochs_without_improvement >= patience_early_stop:
            print("\n" + "="*70)
            print(f"EARLY STOPPING: No improvement for {patience_early_stop} epochs")
            print(f"Best validation loss: {best_val_loss:.6f}")
            print("="*70)
            break
    
    # Training summary
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    actual_epochs = len(history['train_loss'])
    
    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE!")
    print("="*70)
    print(f"Started:  {start_time.strftime('%H:%M:%S')}")
    print(f"Finished: {end_time.strftime('%H:%M:%S')}")
    print(f"Duration: {total_time/60:.1f} minutes ({total_time:.1f} seconds)")
    print(f"Epochs completed: {actual_epochs} / {epochs}")
    print(f"Average epoch time: {np.mean(history['epoch_time']):.1f} seconds")
    print(f"\nBest validation loss: {best_val_loss:.6f}")
    print(f"Final train loss:     {history['train_loss'][-1]:.6f}")
    print(f"Final val loss:       {history['val_loss'][-1]:.6f}")
    print(f"\nModel saved to: {save_dir}/fno_best.pth")
    
    # Check convergence quality
    if actual_epochs < epochs:
        print(f"\n✓ Early stopping activated - Model converged!")
    else:
        print(f"\n⚠ Reached maximum epochs - Consider increasing patience or epochs")
    
    # Plot training history
    print("\nGenerating training plots...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss plot
    ax1 = axes[0, 0]
    ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
    ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
    ax1.axvline(x=actual_epochs - epochs_without_improvement, 
                color='red', linestyle='--', alpha=0.5, label='Best Model')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('FNO Training History (V2)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Epoch time plot
    ax2 = axes[0, 1]
    ax2.plot(history['epoch_time'], color='green', linewidth=2)
    ax2.axhline(np.mean(history['epoch_time']), color='red', 
                linestyle='--', label=f'Mean: {np.mean(history["epoch_time"]):.1f}s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Training Speed')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Learning rate plot
    ax3 = axes[1, 0]
    ax3.plot(history['lr'], color='purple', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Learning Rate')
    ax3.set_title('Learning Rate Schedule')
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # Loss improvement plot
    ax4 = axes[1, 1]
    val_loss_array = np.array(history['val_loss'])
    best_so_far = np.minimum.accumulate(val_loss_array)
    improvement = (best_so_far[0] - best_so_far) / best_so_far[0] * 100
    ax4.plot(improvement, color='orange', linewidth=2)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Improvement (%)')
    ax4.set_title('Cumulative Improvement from Initial Loss')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/training_history.png', dpi=150)
    print(f"✓ Training plots saved to: {save_dir}/training_history.png")
    
    plt.close()
    
    return model, history

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FNO TRAINING - OPTIMIZED WITH EARLY STOPPING")
    print("="*70)
    
    # Auto-detect optimal settings
    num_workers = min(4, torch.get_num_threads())  # Use up to 4 cores
    
    model, history = train_fno(
        epochs=200,
        batch_size=32,
        lr=1e-3,
        save_dir='checkpoints_v2',
        num_workers=num_workers,
        patience_early_stop=30  # Stop if no improvement for 30 epochs
    )
    
    print("\n" + "="*70)
    print("✓ FNO TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Check checkpoints_v2/training_history.png")
    print("  2. Run: python vic_fno_hybrid_v2.py")
    print("  3. Expect L2 error < 5% (vs baseline 14%)")
    print("="*70 + "\n")
