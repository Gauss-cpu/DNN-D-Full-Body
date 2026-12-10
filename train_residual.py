import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ROOT = Path.home() / "Desktop/Physical_Intelligence"
SAVE_DIR = ROOT / "dataset_cmu/features"
DOF = 45
SEQ_LEN = 10
BATCH_SIZE = 128
EPOCHS = 100

# ==========================================================
# 导入你原本的物理引擎（只为了计算完美标签）
# ==========================================================
import sys
sys.path.append(str(ROOT / "full_body"))
try:
    from run_ablation import TrueRigidBodyEngine
except ImportError:
    print("❌ 请确保 run_ablation.py 在同一目录下或正确配置了路径。")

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
        # 初始化为极小输出，保证刚开始训练时对物理引擎没有副作用
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(self, x):
        x = self.input_proj(x) + self.pos_encoder
        memory = self.encoder(x)
        out = self.decoder(x, memory)
        return self.output_head(out[:, -1, :])


if __name__ == "__main__":
    print("📦 加载数据并提取纯净物理标签...")
    data = np.load(SAVE_DIR / "full_body_dataset.npz")
    q_gt = data["q_gt"]
    dt = 0.01
    engine = TrueRigidBodyEngine(dof=DOF, dt=dt)

    # 【核心修复 1】：神经网络不需要几万帧数据，截取前 2000 帧即可，速度极快！
    MAX_FRAMES = 2000
    q_gt = q_gt[:MAX_FRAMES]
    print(f"✅ 截取前 {MAX_FRAMES} 帧用于训练（足以覆盖各种运动状态）")

    # 用差分提取真实的速度和加速度 (使用二阶中心差分)
    qd_gt = np.zeros_like(q_gt)
    qd_gt[1:-1] = (q_gt[2:] - q_gt[:-2]) / (2 * dt)
    qdd_gt = np.zeros_like(q_gt)
    qdd_gt[1:-1] = (q_gt[2:] - 2 * q_gt[1:-1] + q_gt[:-2]) / (dt ** 2)

    qd_gt = np.clip(qd_gt, -10.0, 10.0)
    qdd_gt = np.clip(qdd_gt, -30.0, 30.0)

    print("⚙️ 计算完美前馈力矩（惯性力 M(q)*qdd）...")
    tau_ideal = []
    # 加上进度提示
    for i in range(len(q_gt)):
        if i % 500 == 0:
            print(f"   处理进度: {i} / {MAX_FRAMES}")
        M = engine.compute_mass_matrix(q_gt[i])
        tau_inertial = M @ qdd_gt[i]
        tau_ideal.append(tau_inertial)

    tau_ideal = np.array(tau_ideal, dtype=np.float32)
    print("   ✅ 物理标签计算完毕！")

    print("🚀 构建数据集...")
    X_seq, Y_seq = [], []
    for i in range(len(q_gt) - SEQ_LEN):
        obs = np.concatenate([q_gt[i:i + SEQ_LEN], qd_gt[i:i + SEQ_LEN], qdd_gt[i:i + SEQ_LEN]], axis=1)
        X_seq.append(obs)
        Y_seq.append(tau_ideal[i + SEQ_LEN - 1])

    X_np = np.array(X_seq, dtype=np.float32)
    Y_np = np.array(Y_seq, dtype=np.float32)

    X_train, X_val, Y_train, Y_val = train_test_split(X_np, Y_np, test_size=0.1, random_state=42)

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_train_2d = X_train.reshape(-1, DOF * 3)
    scaler_X.fit(X_train_2d)
    scaler_Y.fit(Y_train)

    X_train = scaler_X.transform(X_train_2d).reshape(-1, SEQ_LEN, DOF * 3)
    X_val = scaler_X.transform(X_val.reshape(-1, DOF * 3)).reshape(-1, SEQ_LEN, DOF * 3)
    Y_train = scaler_Y.transform(Y_train)
    Y_val = scaler_Y.transform(Y_val)

    with open(SAVE_DIR / "scalers_full_body.pkl", "wb") as f:
        pickle.dump({"scaler_X": scaler_X, "scaler_Y": scaler_Y}, f)

    train_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(Y_train)
    ), batch_size=BATCH_SIZE, shuffle=True)

    model = AnyDOFDNN(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    print("🔥 开始训练 Residual Net...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * xb.shape[0]

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Train Loss: {total_loss / len(train_loader.dataset):.6f}")

    torch.save(model.state_dict(), SAVE_DIR / "dnn_full_body.pt")
    print(f"✅ 真正负责物理前馈的 Residual Net 已保存！")