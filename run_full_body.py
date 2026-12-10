import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import numpy as np
import torch
import torch.nn as nn
from collections import deque
import pickle
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from pathlib import Path

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ROOT = Path.home() / "Desktop/Physical_Intelligence"
SAVE_DIR = ROOT / "dataset_cmu/features"
DOF = 45
SEQ_LEN = 10
ALPHA_BASE = 0.2

plt.rcParams.update({
    'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
    'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
    'font.family': 'sans-serif'
})


# ==========================================================
# 网络定义
# ==========================================================
class DNND_DeltaDynamics(nn.Module):
    def __init__(self, dof=45, seq_len=10, d_model=64, nhead=4):
        super().__init__()
        self.input_proj = nn.Linear(dof, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.output_head = nn.Linear(d_model, dof)

    def forward(self, x):
        x = self.input_proj(x) + self.pos_encoder
        memory = self.encoder(x)
        out = self.decoder(x, memory)
        return self.output_head(out[:, -1, :])


class AnyDOFDNN(nn.Module):
    def __init__(self, dof=45, seq_len=10, d_model=64, nhead=4):
        super().__init__()
        self.input_proj = nn.Linear(dof * 3, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.output_head = nn.Linear(d_model, dof)

    def forward(self, x):
        x = self.input_proj(x) + self.pos_encoder
        memory = self.encoder(x)
        out = self.decoder(x, memory)
        return self.output_head(out[:, -1, :])


# ==========================================================
# 物理引擎
# ==========================================================
def rot_x(a): return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_y(a): return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_z(a): return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


class TrueRigidBodyEngine:
    def __init__(self, dof, dt=0.01, pure_diagonal_M=False):
        self.dof = dof
        self.dt = dt
        self.pure_diagonal_M = pure_diagonal_M
        self.masses = np.array([10.0, 10.0, 2.0, 1.5, 1.0, 0.5, 1.5, 1.0, 0.5,
                                5.0, 3.0, 1.0, 5.0, 3.0, 1.0])
        self.g = 9.81
        self.damping = 2.0
        self.q_min = np.full(dof, -np.pi * 0.9)
        self.q_max = np.full(dof, np.pi * 0.9)

        # 地面接触参数
        self.ground_height = 0.0
        self.friction_coeff = 0.8

    def forward_kinematics(self, q):
        q = q.reshape(15, 3)
        positions = np.zeros((15, 3))
        lengths = np.array([0.4, 0.2, 0.1, 0.3, 0.25, 0.1, 0.3, 0.25, 0.1,
                            0.45, 0.45, 0.1, 0.45, 0.45, 0.1])
        R_hips = rot_z(q[0, 2]) @ rot_x(q[0, 0]) @ rot_y(q[0, 1])
        positions[0] = np.array([0, 1.0, 0])
        R_spine = R_hips @ rot_z(q[1, 2]) @ rot_x(q[1, 0]) @ rot_y(q[1, 1])
        positions[1] = positions[0] + R_hips @ np.array([0, lengths[1], 0])
        R_neck = R_spine @ rot_z(q[2, 2]) @ rot_x(q[2, 0]) @ rot_y(q[2, 1])
        positions[2] = positions[1] + R_spine @ np.array([0, lengths[2], 0])
        R_larm = R_neck @ rot_z(q[3, 2]) @ rot_x(q[3, 0]) @ rot_y(q[3, 1])
        positions[3] = positions[2] + R_neck @ np.array([0.2, 0, 0])
        R_lforearm = R_larm @ rot_z(q[4, 2]) @ rot_x(q[4, 0]) @ rot_y(q[4, 1])
        positions[4] = positions[3] + R_larm @ np.array([0, -lengths[4], 0])
        R_lhand = R_lforearm @ rot_z(q[5, 2]) @ rot_x(q[5, 0]) @ rot_y(q[5, 1])
        positions[5] = positions[4] + R_lforearm @ np.array([0, -lengths[5], 0])
        R_rarm = R_neck @ rot_z(q[6, 2]) @ rot_x(q[6, 0]) @ rot_y(q[6, 1])
        positions[6] = positions[2] + R_neck @ np.array([-0.2, 0, 0])
        R_rforearm = R_rarm @ rot_z(q[7, 2]) @ rot_x(q[7, 0]) @ rot_y(q[7, 1])
        positions[7] = positions[6] + R_rarm @ np.array([0, -lengths[7], 0])
        R_rhand = R_rforearm @ rot_z(q[8, 2]) @ rot_x(q[8, 0]) @ rot_y(q[8, 1])
        positions[8] = positions[7] + R_rforearm @ np.array([0, -lengths[8], 0])
        R_lupleg = R_hips @ rot_z(q[9, 2]) @ rot_x(q[9, 0]) @ rot_y(q[9, 1])
        positions[9] = positions[0] + R_hips @ np.array([0.15, 0, 0])
        R_lleg = R_lupleg @ rot_z(q[10, 2]) @ rot_x(q[10, 0]) @ rot_y(q[10, 1])
        positions[10] = positions[9] + R_lupleg @ np.array([0, -lengths[10], 0])
        R_lfoot = R_lleg @ rot_z(q[11, 2]) @ rot_x(q[11, 0]) @ rot_y(q[11, 1])
        positions[11] = positions[10] + R_lleg @ np.array([0, -lengths[11], 0])
        R_rupleg = R_hips @ rot_z(q[12, 2]) @ rot_x(q[12, 0]) @ rot_y(q[12, 1])
        positions[12] = positions[0] + R_hips @ np.array([-0.15, 0, 0])
        R_rleg = R_rupleg @ rot_z(q[13, 2]) @ rot_x(q[13, 0]) @ rot_y(q[13, 1])
        positions[13] = positions[12] + R_rupleg @ np.array([0, -lengths[13], 0])
        R_rfoot = R_rleg @ rot_z(q[14, 2]) @ rot_x(q[14, 0]) @ rot_y(q[14, 1])
        positions[14] = positions[13] + R_rleg @ np.array([0, -lengths[14], 0])
        return positions

    def compute_mass_matrix(self, q):
        eps = 1e-5
        pos0 = self.forward_kinematics(q)
        J = np.zeros((15, 3, self.dof))
        for i in range(self.dof):
            q_plus = q.copy();
            q_plus[i] += eps
            q_minus = q.copy();
            q_minus[i] -= eps
            J[:, :, i] = (self.forward_kinematics(q_plus) - self.forward_kinematics(q_minus)) / (2.0 * eps)
        M = np.zeros((self.dof, self.dof))
        for i in range(15):
            M += self.masses[i] * (J[i].T @ J[i])
        M = (M + M.T) * 0.5
        if self.pure_diagonal_M:
            M = np.diag(np.diag(M))
        return M

    def compute_gravity(self, q):
        eps = 1e-4
        pos0 = self.forward_kinematics(q)
        V0 = np.sum(self.masses * self.g * pos0[:, 1])
        G = np.zeros(self.dof)
        for i in range(self.dof):
            q_eps = q.copy()
            q_eps[i] += eps
            pos_eps = self.forward_kinematics(q_eps)
            G[i] = (np.sum(self.masses * self.g * pos_eps[:, 1]) - V0) / eps
        return G

    def step(self, q, qd, tau):
        M = self.compute_mass_matrix(q)
        G = self.compute_gravity(q)
        M_reg = M + np.eye(self.dof) * 1.0

        a_free = np.linalg.solve(M_reg, tau - G - self.damping * qd)
        a_free = np.clip(a_free, -100.0, 100.0)
        v_free = qd + self.dt * a_free

        J, b = [], []

        # 1. 关节限位约束 (Joint Limits)
        for i in range(self.dof):
            if q[i] >= self.q_max[i] and v_free[i] > 0:
                row = np.zeros(self.dof);
                row[i] = 1.0
                J.append(row);
                b.append(0.0)
            elif q[i] <= self.q_min[i] and v_free[i] < 0:
                row = np.zeros(self.dof);
                row[i] = 1.0
                J.append(row);
                b.append(0.0)

        # 2. 地面接触约束 (Ground Contact)
        positions = self.forward_kinematics(q)
        left_foot_y = positions[11, 1]
        right_foot_y = positions[14, 1]

        eps = 1e-5
        J_left_y = np.zeros(self.dof)
        J_right_y = np.zeros(self.dof)
        for i in range(self.dof):
            q_eps = q.copy();
            q_eps[i] += eps
            pos_eps = self.forward_kinematics(q_eps)
            J_left_y[i] = (pos_eps[11, 1] - positions[11, 1]) / eps
            J_right_y[i] = (pos_eps[14, 1] - positions[14, 1]) / eps

        # 稍微放宽一下地面检测阈值 (0.02) 以容忍数据初始化误差
        if left_foot_y <= self.ground_height + 0.02:
            if J_left_y @ v_free < 0:
                J.append(J_left_y)
                b.append(0.0)

        if right_foot_y <= self.ground_height + 0.02:
            if J_right_y @ v_free < 0:
                J.append(J_right_y)
                b.append(0.0)

        # 3. 求解 KKT 系统
        if len(J) == 0:
            v_new = v_free
        else:
            J = np.array(J)
            b = np.array(b)
            n_c = len(b)
            KKT = np.zeros((self.dof + n_c, self.dof + n_c))
            KKT[:self.dof, :self.dof] = M_reg
            KKT[:self.dof, self.dof:] = J.T
            KKT[self.dof:, :self.dof] = J
            KKT[self.dof:, self.dof:] = -np.eye(n_c) * 1e-4

            rhs = np.concatenate([M_reg @ v_free, b])
            try:
                v_new = np.linalg.solve(KKT, rhs)[:self.dof]
            except np.linalg.LinAlgError:
                v_new = v_free

        q_new = np.clip(q + self.dt * v_new, self.q_min, self.q_max)
        return q_new, v_new


# ==========================================================
# Layer 1: 包含警惕机制的 DNN-D (动态锚定 + 剧烈动作感知冷启动)
# ==========================================================
def layer1_dnnd_denoise(q_raw_obs, dnnd_model, engine):
    T = len(q_raw_obs)
    q_raw = q_raw_obs.copy()
    q_hat = np.zeros_like(q_raw)

    q_hat[0] = q_raw[0]
    # 1. 物理引擎的“警惕”：冷启动感知突变
    for t in range(1, min(10, T)):
        qd = np.zeros(DOF)
        # 计算当前的速度（动作剧烈程度）
        velocity_norm = np.linalg.norm(q_raw[t] - q_raw[t - 1])

        # 如果动作剧烈，引导力放大 5 倍，猛推一把，绝不留滞后
        k_guide = 500.0 if velocity_norm > 0.1 else 100.0
        tau_guide = k_guide * (q_raw[t] - q_raw[t - 1]) - 20.0 * qd

        q_new, _ = engine.step(q_raw[t - 1], qd, np.clip(tau_guide, -500, 500))
        q_raw[t] = q_new
        q_hat[t] = q_new

    # 2. 自回归生成 + 动态视觉锚定
    with torch.no_grad():
        for t in range(10, T):
            window = q_hat[t - SEQ_LEN: t]
            xb = torch.FloatTensor(window).unsqueeze(0).to(DEVICE)
            delta_q_hat = dnnd_model(xb).cpu().numpy()[0]

            # 编码器的“警惕”：根据动作剧烈程度动态调整 alpha
            # 如果当前观测变化剧烈，说明视觉噪声大，必须多信网络预测，降低 alpha
            accel_norm = np.linalg.norm(q_raw[t] - 2 * q_raw[t - 1] + q_raw[t - 2])

            if accel_norm > 0.2:
                # 剧烈运动，不信任视觉，alpha 降为 0.05
                dynamic_alpha = 0.05
            else:
                # 平缓运动，相信视觉，alpha 回归 0.2
                dynamic_alpha = ALPHA_BASE

            q_accum = q_hat[t - 1] + delta_q_hat
            q_hat[t] = (1.0 - dynamic_alpha) * q_accum + dynamic_alpha * q_raw[t]

    return q_hat


# ==========================================================
# 主流程
# ==========================================================
if __name__ == "__main__":
    print("🏋️ 加载模型与数据集...")
    dnnd_delta = DNND_DeltaDynamics(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
    dnnd_delta.load_state_dict(torch.load(SAVE_DIR / "dnnd_delta.pt", map_location=DEVICE))
    dnnd_delta.eval()

    try:
        dnn_res = AnyDOFDNN(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
        dnn_res.load_state_dict(torch.load(SAVE_DIR / "dnn_full_body.pt", map_location=DEVICE))
        dnn_res.eval()
        with open(SAVE_DIR / "scalers_full_body.pkl", "rb") as f:
            scalers = pickle.load(f)
        has_residual_model = True
    except Exception as e:
        has_residual_model = False

    data = np.load(SAVE_DIR / "full_body_dataset.npz")
    q_raw_all = data["q_raw"]

    seq_len = 200
    start_idx = 1000
    q_raw_obs = q_raw_all[start_idx: start_idx + seq_len].copy()
    dt = 0.01

    engine = TrueRigidBodyEngine(dof=DOF, dt=dt / 3.0)

    print("\n[Layer 1] 警惕型物理冷启动 + 动态视觉锚定 ...")
    q_clean = layer1_dnnd_denoise(q_raw_obs, dnnd_delta, engine)

    qd_target = np.zeros_like(q_clean)
    qdd_target = np.zeros_like(q_clean)
    for t in range(1, len(q_clean)):
        qd_target[t] = (q_clean[t] - q_clean[t - 1]) / dt
        qd_target[t] = np.clip(qd_target[t], -10.0, 10.0)
    for t in range(2, len(q_clean)):
        raw_qdd = (qd_target[t] - qd_target[t - 1]) / dt
        qdd_target[t] = 0.8 * qdd_target[t - 1] + 0.2 * raw_qdd
        qdd_target[t] = np.clip(qdd_target[t], -15.0, 15.0)

    print("\n[Layer 2 & 3] 解析惯性前馈 + 闭环执行 ...")

    Kp_base = np.ones(DOF) * 800.0
    Kp_base[0:9] = 1000.0;
    Kp_base[9:27] = 400.0;
    Kp_base[27:45] = 1800.0
    Kd_base = np.ones(DOF) * 80.0
    Kd_base[0:9] = 100.0;
    Kd_base[9:27] = 50.0;
    Kd_base[27:45] = 200.0

    state_history = deque(maxlen=SEQ_LEN)
    init_state = np.zeros(DOF * 3)
    init_state[:DOF] = q_clean[0]
    for _ in range(SEQ_LEN):
        state_history.append(init_state.copy())

    q = q_clean[0].copy()
    qd = qd_target[0].copy()
    q_sim_history = [q.copy()]

    for step in range(seq_len - 1):
        q_tgt = q_clean[step]
        qd_tgt = qd_target[step]
        qdd_tgt = qdd_target[step]

        tau_gravity = engine.compute_gravity(q_tgt)
        tau_residual = np.zeros(DOF)

        if has_residual_model:
            obs = np.zeros(DOF * 3)
            obs[:DOF] = q_tgt;
            obs[DOF:2 * DOF] = qd_tgt;
            obs[2 * DOF:3 * DOF] = qdd_tgt
            state_history.append(obs)
            seq_in = np.array(state_history)
            scaler_X, scaler_Y = scalers["scaler_X"], scalers["scaler_Y"]
            seq_norm = scaler_X.transform(seq_in.reshape(-1, DOF * 3)).reshape(1, SEQ_LEN, DOF * 3)

            with torch.no_grad():
                tau_res_norm = dnn_res(torch.FloatTensor(seq_norm).to(DEVICE)).cpu().numpy()[0]
            tau_residual = tau_res_norm * scaler_Y.scale_ + scaler_Y.mean_

        # 解析物理的正面硬刚：如果步态剧烈（加速度大），直接算 M * qdd 作为前馈主力
        M = engine.compute_mass_matrix(q_tgt)
        tau_analytic_inertial = M @ qdd_tgt

        # 动作越剧烈，越相信解析惯性力，越不信任残差网络
        intensity = np.linalg.norm(qdd_tgt)
        if intensity > 5.0:
            # 剧烈运动：解析惯性力全开，残差降权至 0.1
            tau_ff = np.clip(tau_gravity + tau_analytic_inertial + tau_residual * 0.1, -800.0, 800.0)
        else:
            # 平缓运动：依赖残差网络补偿非线性项
            tau_ff = np.clip(tau_gravity + tau_residual, -800.0, 800.0)

        for _ in range(3):
            v_err = qd_tgt - qd
            pos_error = np.abs(q_tgt - q)

            dynamic_Kp = Kp_base * (1.0 + np.clip(pos_error * 2.0, 0.0, 1.0))
            dynamic_Kd = Kd_base * (1.0 + np.clip(np.abs(qd) * 1.0, 0.0, 0.5))

            if np.any(pos_error > 0.1):
                dynamic_Kd = np.where(pos_error > 0.1, dynamic_Kd * 1.5, dynamic_Kd)

            tau_fb = dynamic_Kp * (q_tgt - q) + dynamic_Kd * v_err
            tau_total = np.clip(tau_ff + tau_fb, -800.0, 800.0)

            q, qd = engine.step(q, qd, tau_total)

        q_sim_history.append(q.copy())

    q_sim = np.array(q_sim_history)
    q_gt = q_clean

    # ==========================================================
    # 诊断图表绘制
    # ==========================================================
    print("\n✅ 仿真完成！正在生成论文级诊断图表...")
    t_arr = np.arange(seq_len) * dt
    fig, axes = plt.subplots(3, 1, figsize=(16, 14))

    max_errors = np.max(np.abs(q_sim - q_gt), axis=0) * 180 / np.pi
    colors = ['#1f77b4'] * 9 + ['#2ca02c'] * 18 + ['#d62728'] * 18
    ax1 = axes[0]
    ax1.bar(range(DOF), max_errors, color=colors, edgecolor='black', alpha=0.8)
    ax1.set_title("Max Tracking Error per Joint (Blue: Torso, Green: Arms, Red: Legs)", fontweight='bold')
    ax1.set_xlabel("Joint Index (0-44)")
    ax1.set_ylabel("Max Error (Degrees)")
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(-1, DOF)

    ax2 = axes[1]
    for i in range(27, 45):
        err = np.abs(q_sim[:, i] - q_gt[:, i]) * 180 / np.pi
        ax2.plot(t_arr, err, alpha=0.6, linewidth=1.5)
    ax2.set_title("Leg Joints Tracking Error Over Time", fontweight='bold')
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Error (Degrees)")
    ax2.grid(True, alpha=0.3, linestyle='--')

    ax3 = axes[2]
    ax3.plot(t_arr, np.degrees(q_gt[:, 27]), 'g--', label="Left Hip Target", lw=2.5)
    ax3.plot(t_arr, np.degrees(q_sim[:, 27]), 'r:', label="Left Hip Rollout", lw=2.5)
    ax3.plot(t_arr, np.degrees(q_gt[:, 30]), 'b--', label="Left Knee Target", lw=2.5)
    ax3.plot(t_arr, np.degrees(q_sim[:, 30]), 'm:', label="Left Knee Rollout", lw=2.5)
    ax3.set_title("Key Leg Joints Trajectory Comparison", fontweight='bold')
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Angle (Degrees)")
    ax3.legend(loc='best', framealpha=0.9)
    ax3.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    save_path = SAVE_DIR / "full_body_diagnostics_final_paper.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 论文级图表已保存至: {save_path.name}")
    plt.show()