# VIC-FNO Hybrid Solver: Physics-Constrained Neural Operator for Vortex Methods

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

A hybrid computational framework combining Vortex-In-Cell (VIC) methods with Fourier Neural Operators (FNO) while maintaining machine-precision conservation of physical constraints.

## 🎯 Key Results

- **73% Error Reduction**: From 11.58% (baseline VIC) to 3.13% (VIC+FNO)
- **Physics Preserved**: Circulation conservation to 10⁻¹⁴ precision
- **Target Exceeded**: Achieved <5% error target (actual: 3.13%)
- **Computational Overhead**: <5% additional cost

![Results Comparison](results/vic_fno_comparison.jpg)

## 🚀 Quick Start

### Installation

