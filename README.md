# DNN-D-Full-Body

Official source code for the paper: 
**"Noise-Resilient Kinematic-to-Physics Control via Delta Dynamics and Physics-Residual Adaptive Impedance"**

## Overview
This repository contains the core source code for the proposed hierarchical framework:
1. **Delta Dynamics Network (DNN-D)**: Transformer Encoder-Decoder for autoregressive kinematic increment prediction.
2. **Physics-Residual Engine**: Neural inertial residual coupled with analytical gravity compensation.
3. **KKT Numerical Engine**: Pure Numpy rigid-body dynamics with joint limits and ground non-penetration constraints.
4. **Adaptive Impedance Control**: Region-specific, error-driven PD gain adaptation.

## File Structure
*   `train_full_pipeline.py`: Training script for the DNN-D network.
*   `train_residual.py`: Training script for the Physics-Residual network.
*   `run_full_body.py`: Closed-loop 45-DOF full-body simulation and diagnostic plotting.
*   `run_ablation.py`: Script to reproduce the comprehensive ablation study (Tables II & III).
*   `run_noise_and_baseline.py`: Script to reproduce the noise robustness test and SG-PD baseline comparison (Table I).
*   `requirements.txt`: Python dependencies.

## Requirements & Setup
Ensure you have Python 3.9+ installed. Install the required dependencies via:
```bash
pip install -r requirements.txt
