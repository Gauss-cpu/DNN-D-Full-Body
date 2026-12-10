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
BATCH_SIZE = 256
EPOCHS = 120
LAMBDA_RECON = 1.0
ALPHA_ANCHOR = 0.2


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


if __name__ == "__main__":
    print("📦 加载数据...")
    data = np.load(SAVE_DIR / "full_body_dataset.npz")
    q_raw_all = data["q_raw"]
    q_gt_all = data["q_gt"]

    print("🚀 构建纯干净历史的 DNN-D 训练集...")
    X_seq, Y_delta_seq = [], []

    # 【核心修复】：输入 X 必须是 100% 干净的历史数据，这样网络才能学会从干净状态推理
    for i in range(len(q_gt_all) - SEQ_LEN):
        t = i + SEQ_LEN - 1

        # 1. 输入：完美干净的历史窗口
        X_seq.append(q_gt_all[i:i + SEQ_LEN, :])

        # 2. 目标：通过视觉锚定公式反推的理想增量
        q_raw_t = q_raw_all[t]
        q_gt_t = q_gt_all[t]
        q_gt_prev = q_gt_all[t - 1]

        ideal_delta = (q_gt_t - ALPHA_ANCHOR * q_raw_t - (1.0 - ALPHA_ANCHOR) * q_gt_prev) / (1.0 - ALPHA_ANCHOR)
        Y_delta_seq.append(ideal_delta)

    X_np = np.array(X_seq, dtype=np.float32)
    Y_np = np.array(Y_delta_seq, dtype=np.float32)

    X_train, X_val, Y_train, Y_val = train_test_split(X_np, Y_np, test_size=0.1, random_state=42)

    train_loader = DataLoader(TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(Y_train)
    ), batch_size=BATCH_SIZE, shuffle=True)

    model = DNND_DeltaDynamics(dof=DOF, seq_len=SEQ_LEN).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    print("🔥 开始重训 DNN-D (纯干净历史输入)...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, dq_gt_b in train_loader:
            xb, dq_gt_b = xb.to(DEVICE), dq_gt_b.to(DEVICE)
            delta_q_hat = model(xb)

            loss = torch.mean(torch.sum((dq_gt_b - delta_q_hat) ** 2, dim=-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * xb.shape[0]

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Train Loss: {total_loss / len(train_loader.dataset):.6f}")

    torch.save(model.state_dict(), SAVE_DIR / "dnnd_delta.pt")
    print(f"✅ DNN-D 重训完成 → dnnd_delta.pt")