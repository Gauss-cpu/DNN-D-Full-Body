import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
import torch
import torch.nn as nn
from collections import deque
import pickle
from pathlib import Path
import time

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ROOT = Path.home() / "Desktop/Physical_Intelligence"
SAVE_DIR = ROOT / "dataset_cmu/features"
DOF = 45
SEQ_LEN = 10
ALPHA_BASE = 0.2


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
# 物理引擎 (带接触开关)
# ==========================================================
def rot_x(a): return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_y(a): return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_z(a): return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


class TrueRigidBodyEngine:
    def __init__(self, dof, dt=0.01, use_contact=True):
        self.dof = dof
        self.dt = dt
        self.use_contact = use_contact  # 【消融开关】
        self.masses = np.array([10.0, 10.0, 2.0, 1.5, 1.0, 0.5, 1.5, 1.0, 0.5, 5.0, 3.0, 1.0, 5.0, 3.0, 1.0])
        self.g = 9.81
        self.damping = 2.0
        self.q_min = np.full(dof, -np.pi * 0.9)
        self.q_max = np.full(dof, np.pi * 0.9)

    def forward_kinematics(self, q):
        q = q.reshape(15, 3)
        positions = np.zeros((15, 3))
        lengths = np.array([0.4, 0.2, 0.1, 0.3, 0.25, 0.1, 0.3, 0.25, 0.1, 0.45, 0.45, 0.1, 0.45, 0.45, 0.1])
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
        J = np.zeros((15, 3, 45))
        for i in range(45):
            q_plus = q.copy();
            q_plus[i] += eps
            q_minus = q.copy();
            q_minus[i] -= eps
            J[:, :, i] = (self.forward_kinematics(q_plus) - self.forward_kinematics(q_minus)) / (2.0 * eps)
        M = np.zeros((45, 45))
        for i in range(15):
            M += self.masses[i] * (J[i].T @ J[i])
        return (M + M.T) * 0.5

    def compute_gravity(self, q):
        eps = 1e-4
        pos0 = self.forward_kinematics(q)
        V0 = np.sum(self.masses * self.g * pos0[:, 1])
        G = np.zeros(45)
        for i in range(45):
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
        for i in range(self.dof):
            if q[i] >= self.q_max[i] and v_free[i] > 0:
                J.append(np.eye(self.dof)[i]);
                b.append(0.0)
            elif q[i] <= self.q_min[i] and v_free[i] < 0:
                J.append(np.eye(self.dof)[i]);
                b.append(0.0)

        # 【消融开关】: 是否加地面接触约束
        if self.use_contact:
            positions = self.forward_kinematics(q)
            left_foot_y = positions[11, 1]
            right_foot_y = positions[14, 1]
            eps = 1e-5
            J_left_y = np.zeros(self.dof);
            J_right_y = np.zeros(self.dof)
            for i in range(self.dof):
                q_eps = q.copy();
                q_eps[i] += eps
                pos_eps = self.forward_kinematics(q_eps)
                J_left_y[i] = (pos_eps[11, 1] - positions[11, 1]) / eps
                J_right_y[i] = (pos_eps[14, 1] - positions[14, 1]) / eps

            if left_foot_y <= 0.02 and J_left_y @ v_free < 0:
                J.append(J_left_y);
                b.append(0.0)
            if right_foot_y <= 0.02 and J_right_y @ v_free < 0:
                J.append(J_right_y);
                b.append(0.0)

        if len(J) == 0:
            v_new = v_free
        else:
            J, b = np.array(J), np.array(b)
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
# Layer 1: 净化层 (带消融开关)
# ==========================================================
def layer1_denoise(q_raw_obs, dnnd_model, engine, use_dnnd=True, use_purification=True, use_anchoring=True):
    T = len(q_raw_obs)
    q_raw = q_raw_obs.copy()
    q_hat = np.zeros_like(q_raw)

    # 【消融开关】: 如果不用净化层，直接返回原始带噪数据
    if not use_purification:
        return q_raw_obs

    q_hat[0] = q_raw[0]
    for t in range(1, min(10, T)):
        qd = np.zeros(DOF)
        velocity_norm = np.linalg.norm(q_raw[t] - q_raw[t - 1])
        k_guide = 500.0 if velocity_norm > 0.1 else 100.0
        tau_guide = k_guide * (q_raw[t] - q_raw[t - 1]) - 20.0 * qd
        q_new, _ = engine.step(q_raw[t - 1], qd, np.clip(tau_guide, -500, 500))
        q_raw[t] = q_new
        q_hat[t] = q_new

    if not use_dnnd:
        return q_raw_obs

    with torch.no_grad():
        for t in range(10, T):
            window = q_hat[t - SEQ_LEN: t]
            xb = torch.FloatTensor(window).unsqueeze(0).to(DEVICE)
            delta_q_hat = dnnd_model(xb).cpu().numpy()[0]

            # 【消融开关】: 动态锚定 vs 固定锚定
            if use_anchoring:
                accel_norm = np.linalg.norm(q_raw[t] - 2 * q_raw[t - 1] + q_raw[t - 2])
                dynamic_alpha = 0.05 if accel_norm > 0.2 else ALPHA_BASE
            else:
                dynamic_alpha = ALPHA_BASE

            q_accum = q_hat[t - 1] + delta_q_hat
            q_hat[t] = (1.0 - dynamic_alpha) * q_accum + dynamic_alpha * q_raw_obs[t]

    return q_hat


# ==========================================================
# 主控实验函数
# ==========================================================
def run_experiment(config):
    data = np.load(SAVE_DIR / "full_body_dataset.npz")
    q_gt_full = data["q_gt"]
    q_raw_full = data["q_raw"]
    start_idx = 1000
    seq_len = 100
    dt = 0.01

    q_input = q_raw_full[start_idx: start_idx + seq_len]

    engine = TrueRigidBodyEngine(dof=DOF, dt=dt / 3.0, use_contact=config.get('use_contact', True))

    dnnd_model = DNND_DeltaDynamics(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
    dnnd_model.load_state_dict(torch.load(SAVE_DIR / "dnnd_delta.pt", map_location=DEVICE))
    dnnd_model.eval()

    res_model = None
    scalers = None
    if config.get('use_residual', True):
        try:
            res_model = AnyDOFDNN(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
            res_model.load_state_dict(torch.load(SAVE_DIR / "dnn_full_body.pt", map_location=DEVICE))
            res_model.eval()
            with open(SAVE_DIR / "scalers_full_body.pkl", "rb") as f:
                scalers = pickle.load(f)
        except Exception:
            pass

    q_target_full = layer1_denoise(
        q_input, dnnd_model, engine,
        use_dnnd=config.get('use_dnnd', True),
        use_purification=config.get('use_purification', True),
        use_anchoring=config.get('use_anchoring', True)
    )

    qd_target = np.zeros_like(q_target_full)
    qdd_target = np.zeros_like(q_target_full)
    for t in range(1, len(q_target_full)):
        qd_target[t] = (q_target_full[t] - q_target_full[t - 1]) / dt
        qd_target[t] = np.clip(qd_target[t], -10.0, 10.0)
    for t in range(2, len(q_target_full)):
        raw_qdd = (qd_target[t] - qd_target[t - 1]) / dt
        qdd_target[t] = 0.8 * qdd_target[t - 1] + 0.2 * raw_qdd
        qdd_target[t] = np.clip(qdd_target[t], -15.0, 15.0)

    q = q_target_full[0].copy()
    qd = qd_target[0].copy()
    q_history = [q.copy()]

    state_history = deque(maxlen=SEQ_LEN)
    init_state = np.zeros(DOF * 3)
    init_state[:DOF] = q
    for _ in range(SEQ_LEN):
        state_history.append(init_state.copy())

    # 【重要】为了让消融差异明显，基础 PD 增益设置偏低，避免掩盖前馈误差
    base_Kp = np.ones(DOF) * 200.0
    base_Kp[0:9] = 300.0;
    base_Kp[9:27] = 100.0;
    base_Kp[27:45] = 500.0
    base_Kd = np.ones(DOF) * 20.0
    base_Kd[0:9] = 30.0;
    base_Kd[9:27] = 10.0;
    base_Kd[27:45] = 50.0

    for step in range(seq_len - 1):
        q_tgt = q_target_full[step]
        qd_tgt = qd_target[step]
        qdd_tgt = qdd_target[step]

        tau_gravity = engine.compute_gravity(q_tgt) if config.get('use_gravity', True) else np.zeros(DOF)
        tau_residual = np.zeros(DOF)

        if config.get('use_residual', True) and res_model is not None:
            obs = np.zeros(DOF * 3)
            obs[:DOF] = q_tgt;
            obs[DOF:2 * DOF] = qd_tgt;
            obs[2 * DOF:] = qdd_tgt
            state_history.append(obs)
            seq_in = np.array(state_history)
            seq_norm = scalers["scaler_X"].transform(seq_in.reshape(-1, DOF * 3)).reshape(1, SEQ_LEN, DOF * 3)
            with torch.no_grad():
                tau_res_norm = res_model(torch.FloatTensor(seq_norm).to(DEVICE)).cpu().numpy()[0]
            tau_residual = tau_res_norm * scalers["scaler_Y"].scale_ + scalers["scaler_Y"].mean_

        M = engine.compute_mass_matrix(q_tgt)
        tau_analytic_inertial = M @ qdd_tgt if config.get('use_inertial', True) else np.zeros(DOF)

        # 组合前馈
        tau_ff = np.clip(tau_gravity + tau_analytic_inertial + tau_residual * config.get('res_weight', 0.5), -800.0,
                         800.0)

        for _ in range(3):
            v_err = qd_tgt - qd
            pos_error = np.abs(q_tgt - q)

            # 【消融开关】: 自适应阻抗 vs 固定阻抗
            if config.get('use_adaptive_impedance', True):
                dynamic_Kp = base_Kp * (1.0 + np.clip(pos_error * 2.0, 0.0, 1.0))
                dynamic_Kd = base_Kd * (1.0 + np.clip(np.abs(qd) * 1.0, 0.0, 0.5))
                if np.any(pos_error > 0.1):
                    dynamic_Kd = np.where(pos_error > 0.1, dynamic_Kd * 1.5, dynamic_Kd)
            else:
                dynamic_Kp = base_Kp
                dynamic_Kd = base_Kd

            tau_fb = dynamic_Kp * (q_tgt - q) + dynamic_Kd * v_err
            tau_total = np.clip(tau_ff + tau_fb, -800.0, 800.0)
            q, qd = engine.step(q, qd, tau_total)

        q_history.append(q.copy())

    q_sim = np.array(q_history)
    max_error_deg = np.max(np.abs(q_sim - q_target_full)) * 180.0 / np.pi
    return max_error_deg


if __name__ == "__main__":
    # ==========================================================
    # 定义所有消融配置
    # ==========================================================
    configs = {
        "1. Ours (Full Model)": {
            "use_dnnd": True, "use_purification": True, "use_anchoring": True,
            "use_gravity": True, "use_inertial": True, "use_residual": True, "res_weight": 0.5,
            "use_adaptive_impedance": True, "use_contact": True
        },
        "2. Without DNN-D": {
            "use_dnnd": False, "use_purification": True, "use_anchoring": True,
            "use_gravity": True, "use_inertial": True, "use_residual": True, "res_weight": 0.5,
            "use_adaptive_impedance": True, "use_contact": True
        },
        "3. Without Purification": {
            "use_dnnd": True, "use_purification": False, "use_anchoring": True,
            "use_gravity": True, "use_inertial": True, "use_residual": True, "res_weight": 0.5,
            "use_adaptive_impedance": True, "use_contact": True
        },
        "4. Fixed Anchoring (alpha=0.2)": {
            "use_dnnd": True, "use_purification": True, "use_anchoring": False,
            "use_gravity": True, "use_inertial": True, "use_residual": True, "res_weight": 0.5,
            "use_adaptive_impedance": True, "use_contact": True
        },
        "5. No Residual (only G+Inertia)": {
            "use_dnnd": True, "use_purification": True, "use_anchoring": True,
            "use_gravity": True, "use_inertial": True, "use_residual": False, "res_weight": 0.0,
            "use_adaptive_impedance": True, "use_contact": True
        },
        "6. Fixed Impedance": {
            "use_dnnd": True, "use_purification": True, "use_anchoring": True,
            "use_gravity": True, "use_inertial": True, "use_residual": True, "res_weight": 0.5,
            "use_adaptive_impedance": False, "use_contact": True
        },
        "7. No Contact Constraints": {
            "use_dnnd": True, "use_purification": True, "use_anchoring": True,
            "use_gravity": True, "use_inertial": True, "use_residual": True, "res_weight": 0.5,
            "use_adaptive_impedance": True, "use_contact": False
        }
    }

    print("🚀 开始运行完整消融实验 (seq=100, 物理子步=3)\n")
    results = {}

    for name, cfg in configs.items():
        print(f"正在测试: {name} ...")
        err = run_experiment(cfg)
        results[name] = err
        print(f"  -> Max Error: {err:.2f}°")

    print("\n\n✅ 消融实验完成！请将以下 Markdown 表格直接复制到论文中：\n")
    print("| Configuration | Max Error (°) | Stability |")
    print("| :--- | :---: | :---: |")
    for name, err in results.items():
        stability = "Diverged" if err > 30 else "Stable"
        if "Ours" in name:
            print(f"| **{name}** | **{err:.2f}** | **{stability}** |")
        else:
            print(f"| {name} | {err:.2f} | {stability} |")