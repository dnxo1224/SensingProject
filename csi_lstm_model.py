"""
CSI Activity Recognition using LSTM
입력: (batch, 52, 3) - 52 subcarriers × 3 consecutive packets
"""

import os
import re
import numpy as np
import pickle
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

DATA_DIR = Path("data")

# ============================================================
# 데이터 로드 및 전처리
# ============================================================

def load_csi_file(filepath):
    """CSI 파일 로드"""
    encodings = ['utf-16', 'utf-16-le', 'utf-8', 'latin-1']
    content = None

    for enc in encodings:
        try:
            with open(filepath, 'r', encoding=enc) as f:
                content = f.read()
            break
        except:
            continue

    if content is None:
        with open(filepath, 'rb') as f:
            raw = f.read()
        content = raw.replace(b'\x00', b'').decode('utf-8', errors='ignore')

    rows = []
    for line in content.strip().split('\n'):
        line = line.strip()
        if not line or not line.startswith('CSI_DATA'):
            continue

        match = re.search(r'\[([\d\s\-]+)\]', line)
        if match:
            csi_str = match.group(1)
            csi_values = [int(x) for x in csi_str.split() if x.lstrip('-').isdigit()]
            rows.append(csi_values)

    return rows


def extract_amplitude_clean(csi_raw):
    """
    전처리된 52개 서브캐리어 amplitude 추출
    """
    if len(csi_raw) < 128:
        return None

    amplitudes = []
    for i in range(0, min(128, len(csi_raw)), 2):
        I = csi_raw[i]
        Q = csi_raw[i + 1]
        amp = np.sqrt(I**2 + Q**2)
        amplitudes.append(amp)

    amplitudes = np.array(amplitudes)

    # 유효한 52개 서브캐리어
    lower = amplitudes[6:32]   # 26개
    upper = amplitudes[33:59]  # 26개

    return np.concatenate([lower, upper])


def create_sliding_window_samples(data_by_file, window_size=3):
    """
    슬라이딩 윈도우로 시계열 샘플 생성

    각 파일에서 연속된 window_size개의 패킷을 묶어 하나의 샘플로 만듦
    출력 형태: (num_samples, 52, window_size)
    """
    label_map = {'walk': 0, 'lie': 1, 'sit': 2}

    samples = []
    labels = []

    for action, files in data_by_file.items():
        for file_data in files:
            amp_matrix = file_data['data']  # (num_packets, 52)
            num_packets = amp_matrix.shape[0]

            # 슬라이딩 윈도우
            for i in range(num_packets - window_size + 1):
                window = amp_matrix[i:i + window_size, :]  # (window_size, 52)
                # Transpose to (52, window_size)
                window = window.T
                samples.append(window)
                labels.append(label_map[action])

    return np.array(samples), np.array(labels)


def load_all_data():
    """모든 데이터 로드"""
    files_by_action = {'walk': [], 'lie': [], 'sit': []}

    for csv_file in sorted(DATA_DIR.glob("*.csv")):
        filename = csv_file.stem
        parts = filename.split('_')
        action = parts[0]
        person = parts[1]

        if action in files_by_action:
            csi_data = load_csi_file(csv_file)

            # amplitude 추출
            amplitudes = []
            for packet in csi_data:
                amp = extract_amplitude_clean(packet)
                if amp is not None and len(amp) == 52:
                    amplitudes.append(amp)

            if amplitudes:
                amp_matrix = np.array(amplitudes)
                files_by_action[action].append({
                    'person': person,
                    'filename': filename,
                    'data': amp_matrix
                })
                print(f"Loaded {filename}: {amp_matrix.shape}")

    return files_by_action


# ============================================================
# LSTM 모델 정의
# ============================================================

class CSI_LSTM(nn.Module):
    """
    LSTM 기반 CSI 동작 분류 모델
    Input: (batch, 52, 3) - 52 subcarriers as sequence, 3 time steps as features
    """
    def __init__(self, input_size=3, hidden_size=64, num_layers=2, num_classes=3, dropout=0.3):
        super(CSI_LSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM: input (batch, seq_len=52, input_size=3)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: (batch, 52, 3)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out: (batch, 52, hidden_size*2)

        # 마지막 시점의 출력 사용
        out = lstm_out[:, -1, :]  # (batch, hidden_size*2)

        # FC layers
        out = self.fc(out)

        return out


# ============================================================
# 학습 및 평가
# ============================================================

def main():
    print("=" * 60)
    print("CSI Activity Recognition using LSTM")
    print("Input shape: (batch, 52 subcarriers, 3 time steps)")
    print("=" * 60)

    # 1. 데이터 로드
    print("\n[1] Loading data...")
    files_by_action = load_all_data()

    # 2. 슬라이딩 윈도우 샘플 생성
    print("\n[2] Creating sliding window samples (window=3)...")
    X, y = create_sliding_window_samples(files_by_action, window_size=3)
    print(f"Sample shape: {X.shape}")  # (num_samples, 52, 3)
    print(f"Labels shape: {y.shape}")

    # 클래스 분포
    class_counts = Counter(y)
    print(f"Class distribution: walk={class_counts[0]}, lie={class_counts[1]}, sit={class_counts[2]}")

    # 3. 데이터 분할
    print("\n[3] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # 4. 정규화 (서브캐리어별)
    print("\n[4] Normalizing data...")
    # Reshape for scaling: (samples, 52, 3) -> (samples*3, 52)
    X_train_flat = X_train.transpose(0, 2, 1).reshape(-1, 52)
    X_test_flat = X_test.transpose(0, 2, 1).reshape(-1, 52)

    scaler = StandardScaler()
    X_train_flat = scaler.fit_transform(X_train_flat)
    X_test_flat = scaler.transform(X_test_flat)

    # Reshape back: (samples*3, 52) -> (samples, 52, 3)
    X_train_scaled = X_train_flat.reshape(X_train.shape[0], 3, 52).transpose(0, 2, 1)
    X_test_scaled = X_test_flat.reshape(X_test.shape[0], 3, 52).transpose(0, 2, 1)

    # 5. PyTorch 텐서 변환
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
    y_test_tensor = torch.LongTensor(y_test).to(device)

    # DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

    # Validation split
    val_size = int(0.2 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

    # 6. 모델 생성
    print("\n[5] Building LSTM model...")
    model = CSI_LSTM(
        input_size=3,      # 3 consecutive packets
        hidden_size=64,
        num_layers=2,
        num_classes=3,
        dropout=0.3
    ).to(device)

    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)

    # 7. 학습
    print("\n[6] Training LSTM model...")
    num_epochs = 100
    patience = 20
    patience_counter = 0
    best_val_loss = float('inf')

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(num_epochs):
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1:3d}/{num_epochs}] "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'csi_lstm_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # 최고 모델 로드
    model.load_state_dict(torch.load('csi_lstm_model.pt'))

    # 8. 테스트 평가
    print("\n[7] Evaluating on test set...")
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_tensor)
        _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.cpu().numpy()

    test_acc = accuracy_score(y_test, y_pred)
    print(f"\nLSTM Test Accuracy: {test_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['walk', 'lie', 'sit']))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"           walk  lie  sit")
    print(f"walk       {cm[0][0]:4d} {cm[0][1]:4d} {cm[0][2]:4d}")
    print(f"lie        {cm[1][0]:4d} {cm[1][1]:4d} {cm[1][2]:4d}")
    print(f"sit        {cm[2][0]:4d} {cm[2][1]:4d} {cm[2][2]:4d}")

    # 9. 학습 곡선 저장
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_title('LSTM Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(train_accs, label='Train Acc')
    ax2.plot(val_accs, label='Val Acc')
    ax2.set_title('LSTM Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lstm_training_history.png', dpi=150)
    print("\nTraining history saved to 'lstm_training_history.png'")

    # 10. 스케일러 저장
    with open('lstm_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print("\n" + "=" * 60)
    print("LSTM Training Complete!")
    print(f"Model saved to 'csi_lstm_model.pt'")
    print(f"Scaler saved to 'lstm_scaler.pkl'")
    print("=" * 60)


if __name__ == "__main__":
    main()
