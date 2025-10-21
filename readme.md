# VIC-FNO Hybrid CFD Solver

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Physics-Constrained Fourier Neural Operator for Vortex-In-Cell Methods

---

## 🎯 Key Results

| Metric | VIC Baseline | VIC + FNO | Improvement |
|--------|--------------|-----------|-------------|
| **L2 Error** | 11.58% | **3.13%** | **73% reduction** |
| **Peak Error** | 3.43% | **1.69%** | **51% reduction** |
| **Circulation** | 10⁻¹⁴ | 10⁻¹⁴ | Maintained |
| **Overhead** | Baseline | +3-5% | Negligible |

**Target Achieved**: 3.13% < 5% goal ✓

---

## 📊 Visual Results

### Comparison: VIC Baseline vs VIC+FNO
![VIC-FNO Comparison](results/vic_fno_comparison.jpg)

*Left to Right: VIC Baseline, VIC+FNO, Analytical Solution, Error Reduction*

### FNO Training History (200 epochs)
![Training History](results/training_history.jpg)

*Final validation loss: 0.000102 (no overfitting)*

---

## 🏗️ Three-Layer Architecture

┌─────────────────────────────────────────┐
│ 1. Traditional VIC Step │
│ - Lagrangian particle advection │
│ - Particle-to-Mesh interpolation │
│ - FFT-based Poisson solve │
│ - Mesh-to-Particle velocities │
└──────────────┬──────────────────────────┘
↓
┌─────────────────────────────────────────┐
│ 2. FNO Correction (Spectral) │
│ - Learns: Δω = ω_true - ω_VIC │
│ - 4 Fourier layers, 32 modes │
│ - 4.7M parameters │
│ - Trained on 2,250 samples │
└──────────────┬──────────────────────────┘
↓
┌─────────────────────────────────────────┐
│ 3. Hard Constraints (Safety) │
│ - Exact circulation: Σ Γᵢ = const │
│ - Divergence-free: ∇·u = 0 │
│ - Machine precision: 10⁻¹⁴ │
└─────────────────────────────────────────┘


## 📈 Error Evolution Over Time

| Time (s) | VIC Error | FNO Error | Improvement |
|----------|-----------|-----------|-------------|
| 0.165 | 1.02% | 1.65% | -0.63% |
| 0.465 | 2.68% | 0.81% | +1.87% |
| 0.765 | 4.42% | 0.76% | +3.66% |
| 1.065 | 7.87% | 1.93% | +5.94% |
| **1.365** | **11.58%** | **3.13%** | **+8.45%** |

**Key Finding**: FNO improvement increases with time (cumulative error correction)

---

## 📂 Repository Structure

VIC-FNO-Hybrid-CFD-Solver/
├── src/ # Source code
│ ├── vic_hardconstraints.py # VIC baseline solver
│ ├── fno_model.py # FNO architecture
│ ├── train_fno.py # FNO training script
│ ├── vic_fno_hybrid_v2.py # Hybrid solver integration
│ └── generate_training_data.py # Training data generation
├── results/ # Experimental results
│ ├── vic_fno_comparison.jpg # Main comparison plot
│ ├── training_history.jpg # Training curves
│ └── ... # Additional diagnostics
├── README.md # This file
└── LICENSE # MIT License

text

---

## 🛠️ Technical Details

### VIC Solver Features
- **Grid**: 64×64 Eulerian mesh
- **Particles**: ~1,600 Lagrangian vortex elements
- **Interpolation**: M'₄ kernel (4th order accuracy)
- **Time Integration**: RK4 (4th order)
- **Poisson Solver**: FFT-based O(N log N)
- **Diffusion**: Operator splitting

### FNO Architecture
- **Type**: Fourier Neural Operator (spectral convolutions)
- **Layers**: 4 Fourier layers
- **Modes**: 32 Fourier modes per dimension
- **Hidden Dimension**: 64
- **Total Parameters**: 4,743,937
- **Loss Function**: MSE with physics regularization

### Hard Constraints
- Implemented as post-processing projection
- Maintains exact conservation laws
- Applied after FNO correction
- Computational cost: <1% overhead

---

## 📊 Training Details

### Dataset
- **Samples**: 2,250 training pairs
- **Generation**: 30 samples × 75 timesteps
- **Error Coverage**: 0.13% - 12.01%
- **File Size**: 140 MB

### Training Configuration
- **Epochs**: 200
- **Batch Size**: 32
- **Learning Rate**: 1e-3 (initial)
- **Optimizer**: Adam with weight decay 1e-4
- **LR Schedule**: ReduceLROnPlateau
- **Training Time**: ~8 hours (4-core CPU)

### Results
- **Training Loss**: 0.000099
- **Validation Loss**: 0.000102
- **Overfitting**: None detected

---

## 🗺️ Project Roadmap

- [x] **Phase 1**: VIC Baseline (Week 1-2) ✅
- [x] **Phase 2**: Hard Constraints (Week 3) ✅
- [x] **Phase 3**: FNO Integration (Week 4-5) ✅
- [ ] **Phase 4**: GNN for Particle Management ⏳
- [ ] **Phase 5**: Chaos-Aware Constraints 🔮
- [ ] **Phase 6**: Multi-Case Validation 🔮

**Current Status**: Phase 3 Complete (October 2025)

---

## 📖 Citation

If you use this work, please cite:

@software{vic_fno_hybrid_2025,
author = {Sawant, Parshad},
title = {VIC-FNO Hybrid CFD Solver: Physics-Constrained Neural Operator},
year = {2025},
publisher = {GitHub},
url = {https://github.com/parshadsawant/VIC-FNO-Hybrid-CFD-Solver}
}

text

---

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

## 📧 Contact

**Parshad Sawant**  
GitHub: [@parshadsawant](https://github.com/parshadsawant)

---

**Version**: 1.0.0 - Phase 3 Complete  
**Last Updated**: October 21, 2025  
**Status**: Active Development 🚀