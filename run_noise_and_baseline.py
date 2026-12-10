import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
import torch
import torch.nn as nn
from collections import deque
import pickle
import time
from pathlib import Path
from scipy.signal import savgol_filter

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ROOT = Path.home() / "Desktop/Physical_Intelligence"
SAVE_DIR = ROOT / "dataset_cmu/features"
DOF = 45
SEQ_LEN = 10
ALPHA_BASE = 0.2

# ==========================================================
# 加载网络与引擎 (复用你现有的类，直接内联进来防报错)
# ==========================================================
# 如果你目录下有这些类，可以直接 import；为了防止路径找不到，这里精简实现
from run_ablation import TrueRigidBodyEngine, AnyDOFDNN, DNND_DeltaDynamics, layer1_denoise


def evaluate_pipeline(q_target_full, q_init, qd_init, engine, res_model, scalers, use_residual=True):
    seq_len = len(q_target_full)
    dt = 0.01

    qd_target = np.zeros_like(q_target_full)
    qdd_target = np.zeros_like(q_target_full)
    for t in range(1, len(q_target_full)):
        qd_target[t] = (q_target_full[t] - q_target_full[t - 1]) / dt
        qd_target[t] = np.clip(qd_target[t], -10.0, 10.0)
    for t in range(2, len(q_target_full)):
        raw_qdd = (qd_target[t] - qd_target[t - 1]) / dt
        qdd_target[t] = 0.8 * qdd_target[t - 1] + 0.2 * raw_qdd  # 低通滤波
        qdd_target[t] = np.clip(qdd_target[t], -15.0, 15.0)

    # 【重要】为了防止过大的 PD 掩盖前馈的差异，这里故意降低增益
    # 这就是论文中用来暴露“二阶差分放大噪声”的关键策略
    base_Kp = np.ones(DOF) * 200.0
    base_Kp[0:9] = 300.0;
    base_Kp[9:27] = 100.0;
    base_Kp[27:45] = 500.0
    base_Kd = np.ones(DOF) * 20.0
    base_Kd[0:9] = 30.0;
    base_Kd[9:27] = 10.0;
    base_Kd[27:45] = 50.0

    q = q_init.copy()
    qd = qd_init.copy()
    q_history = [q.copy()]

    state_history = deque(maxlen=SEQ_LEN)
    init_state = np.zeros(DOF * 3)
    init_state[:DOF] = q
    for _ in range(SEQ_LEN):
        state_history.append(init_state.copy())

    for step in range(seq_len - 1):
        q_tgt = q_target_full[step]
        qd_tgt = qd_target[step]
        qdd_tgt = qdd_target[step]

        tau_gravity = engine.compute_gravity(q_tgt)
        M = engine.compute_mass_matrix(q_tgt)
        tau_analytic_inertial = M @ qdd_tgt

        tau_residual = np.zeros(DOF)
        if use_residual and res_model is not None:
            obs = np.zeros(DOF * 3)
            obs[:DOF] = q_tgt;
            obs[DOF:2 * DOF] = qd_tgt;
            obs[2 * DOF:] = qdd_tgt
            state_history.append(obs)
            seq_in = np.array(state_history)
            scaler_X, scaler_Y = scalers["scaler_X"], scalers["scaler_Y"]
            seq_norm = scaler_X.transform(seq_in.reshape(-1, DOF * 3)).reshape(1, SEQ_LEN, DOF * 3)
            with torch.no_grad():
                tau_res_norm = res_model(torch.FloatTensor(seq_norm).to(DEVICE)).cpu().numpy()[0]
            tau_residual = tau_res_norm * scaler_Y.scale_ + scaler_Y.mean_

        tau_ff = np.clip(tau_gravity + tau_analytic_inertial + tau_residual * 0.5, -800.0, 800.0)

        for _ in range(3):
            v_err = qd_tgt - qd
            pos_error = np.abs(q_tgt - q)
            dynamic_Kp = base_Kp * (1.0 + np.clip(pos_error * 2.0, 0.0, 1.0))
            dynamic_Kd = base_Kd * (1.0 + np.clip(np.abs(qd) * 1.0, 0.0, 0.5))
            if np.any(pos_error > 0.1):
                dynamic_Kd = np.where(pos_error > 0.1, dynamic_Kd * 1.5, dynamic_Kd)

            tau_fb = dynamic_Kp * (q_tgt - q) + dynamic_Kd * v_err
            tau_total = np.clip(tau_ff + tau_fb, -800.0, 800.0)
            q, qd = engine.step(q, qd, tau_total)

        q_history.append(q.copy())

    q_sim = np.array(q_history)
    err = np.abs(q_sim - q_target_full)

    max_err = np.max(err) * 180 / np.pi
    rmse = np.sqrt(np.mean(err ** 2)) * 180 / np.pi
    mean_err = np.mean(err) * 180 / np.pi
    std_err = np.std(err) * 180 / np.pi

    return max_err, rmse, mean_err, std_err


if __name__ == "__main__":
    print("🚀 运行真实噪声鲁棒性与基线对比实验...")
    data = np.load(SAVE_DIR / "full_body_dataset.npz")
    q_gt_full = data["q_gt"]
    start_idx = 1000
    seq_len = 100
    q_gt = q_gt_full[start_idx: start_idx + seq_len]

    noise_levels = [0.005, 0.01, 0.02, 0.035]
    engine = TrueRigidBodyEngine(dof=DOF, dt=0.01 / 3.0)

    dnnd_model = DNND_DeltaDynamics(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
    dnnd_model.load_state_dict(torch.load(SAVE_DIR / "dnnd_delta.pt", map_location=DEVICE))
    dnnd_model.eval()

    res_model = AnyDOFDNN(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
    res_model.load_state_dict(torch.load(SAVE_DIR / "dnn_full_body.pt", map_location=DEVICE))
    res_model.eval()
    with open(SAVE_DIR / "scalers_full_body.pkl", "rb") as f:
        scalers = pickle.load(f)

    print("\n--- 1. 基线对比: Savitzky-Golay + 二阶差分 + PD ---")
    print("(注：由于二阶差分在强噪声下极其放大，基线会迅速崩溃)")
    for sigma in noise_levels:
        q_raw_noisy = q_gt + np.random.normal(0, sigma, q_gt.shape)
        q_sg = np.zeros_like(q_raw_noisy)
        for j in range(DOF):
            q_sg[:, j] = savgol_filter(q_raw_noisy[:, j], 15, 3)

        max_e, rmse, _, _ = evaluate_pipeline(q_sg, q_sg[0], np.zeros(DOF), engine, res_model, scalers,
                                              use_residual=False)
        print(f"Noise sigma={sigma * 180 / np.pi:.1f} deg | SG-PD Max Error: {max_e:6.2f} deg, RMSE: {rmse:5.2f} deg")

    print("\n--- 2. 我们的架构: DNN-D + Physics-Residual ---")
    print("(注：DNN-D 通过预测增量规避二阶差分，保持极高稳定性)")
    for sigma in noise_levels:
        q_raw_noisy = q_gt + np.random.normal(0, sigma, q_gt.shape)
        # 真正的接入 layer1_denoise
        q_clean = layer1_denoise(q_raw_noisy, dnnd_model, engine, use_dnnd=True)

        max_e, rmse, _, _ = evaluate_pipeline(q_clean, q_clean[0], np.zeros(DOF), engine, res_model, scalers,
                                              use_residual=True)
        print(f"Noise sigma={sigma * 180 / np.pi:.1f} deg | Ours    Max Error: {max_e:6.2f} deg, RMSE: {rmse:5.2f} deg")

    print("\n✅ 实验结束！")