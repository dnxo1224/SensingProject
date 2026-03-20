"""
CSI Activity Recognition using LSTM
- Leave-One-Person-Out (LOPO) 방식: 3명 train, 1명 test
- 윈도우 사이즈: 10 packets
- 입력: (batch, 52, 10)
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

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

DATA_DIR = Path("data")
WINDOW_SIZE = 10
PERSONS = ['jhj', 'kjh', 'kmh', 'swt']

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
    """전처리된 52개 서브캐리어 amplitude 추출"""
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


def load_all_data_by_person():
    """사람별로 데이터 로드"""
    data_by_person = {person: {'walk': None, 'lie': None, 'sit': None} for person in PERSONS}
    label_map = {'walk': 0, 'lie': 1, 'sit': 2}

    for csv_file in sorted(DATA_DIR.glob("*.csv")):
        filename = csv_file.stem
        parts = filename.split('_')
        action = parts[0]
        person = parts[1]

        if person not in PERSONS or action not in label_map:
            continue

        csi_data = load_csi_file(csv_file)

        # amplitude 추출
        amplitudes = []
        for packet in csi_data:
            amp = extract_amplitude_clean(packet)
            if amp is not None and len(amp) == 52:
                amplitudes.append(amp)

        if amplitudes:
            amp_matrix = np.array(amplitudes)
            data_by_person[person][action] = amp_matrix
            print(f"Loaded {filename}: {amp_matrix.shape}")

    return data_by_person


def create_samples_for_person(data_by_person, person, window_size=10):
    """특정 사람의 데이터에서 슬라이딩 윈도우 샘플 생성"""
    label_map = {'walk': 0, 'lie': 1, 'sit': 2}
    samples = []
    labels = []

    for action in ['walk', 'lie', 'sit']:
        amp_matrix = data_by_person[person][action]
        if amp_matrix is None:
            continue

        num_packets = amp_matrix.shape[0]

        # 슬라이딩 윈도우
        for i in range(num_packets - window_size + 1):
            window = amp_matrix[i:i + window_size, :]  # (window_size, 52)
            window = window.T  # (52, window_size)
            samples.append(window)
            labels.append(label_map[action])

    return np.array(samples), np.array(labels)


def create_train_test_split(data_by_person, test_person, window_size=10):
    """LOPO 방식으로 train/test 분리"""
    train_persons = [p for p in PERSONS if p != test_person]

    # Train data
    X_train_list, y_train_list = [], []
    for person in train_persons:
        X, y = create_samples_for_person(data_by_person, person, window_size)
        X_train_list.append(X)
        y_train_list.append(y)

    X_train = np.concatenate(X_train_list)
    y_train = np.concatenate(y_train_list)

    # Test data
    X_test, y_test = create_samples_for_person(data_by_person, test_person, window_size)

    return X_train, X_test, y_train, y_test


# ============================================================
# LSTM 모델
# ============================================================

class CSI_LSTM(nn.Module):
    """LSTM 기반 CSI 동작 분류 모델"""
    def __init__(self, input_size=10, hidden_size=64, num_layers=2, num_classes=3, dropout=0.3):
        super(CSI_LSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]
        out = self.fc(out)
        return out


def train_model(model, train_loader, val_loader, device, num_epochs=100, patience=20):
    """모델 학습"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(num_epochs):
        # Training
        model.train()
        total_loss, correct, total = 0, 0, 0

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

        # Validation
        model.eval()
        val_loss, correct, total = 0, 0, 0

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

        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch+1:3d}/{num_epochs}] "
                  f"Train: {train_loss:.4f}/{train_acc:.4f}, "
                  f"Val: {val_loss:.4f}/{val_acc:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Load best model
    if best_state:
        model.load_state_dict(best_state)

    return model


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("CSI LSTM - Leave-One-Person-Out (LOPO)")
    print(f"Window size: {WINDOW_SIZE} packets")
    print(f"Input shape: (batch, 52, {WINDOW_SIZE})")
    print("=" * 60)

    # 1. 데이터 로드
    print("\n[1] Loading data by person...")
    data_by_person = load_all_data_by_person()

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # 2. LOPO Cross-Validation
    print("\n[2] Leave-One-Person-Out Cross-Validation")
    print("=" * 60)

    all_results = []

    for test_person in PERSONS:
        print(f"\n{'='*60}")
        print(f"Test Person: {test_person}")
        print(f"Train Persons: {[p for p in PERSONS if p != test_person]}")
        print("=" * 60)

        # Train/Test 분리
        X_train, X_test, y_train, y_test = create_train_test_split(
            data_by_person, test_person, window_size=WINDOW_SIZE
        )
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")

        # 정규화
        X_train_flat = X_train.transpose(0, 2, 1).reshape(-1, 52)
        X_test_flat = X_test.transpose(0, 2, 1).reshape(-1, 52)

        scaler = StandardScaler()
        X_train_flat = scaler.fit_transform(X_train_flat)
        X_test_flat = scaler.transform(X_test_flat)

        X_train_scaled = X_train_flat.reshape(X_train.shape[0], WINDOW_SIZE, 52).transpose(0, 2, 1)
        X_test_scaled = X_test_flat.reshape(X_test.shape[0], WINDOW_SIZE, 52).transpose(0, 2, 1)

        # Tensor 변환
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
        y_train_tensor = torch.LongTensor(y_train).to(device)
        X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)

        # DataLoader
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_size = int(0.15 * len(train_dataset))
        train_size = len(train_dataset) - val_size
        train_subset, val_subset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )

        train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

        # 모델 생성 및 학습
        model = CSI_LSTM(
            input_size=WINDOW_SIZE,
            hidden_size=64,
            num_layers=2,
            num_classes=3,
            dropout=0.3
        ).to(device)

        print(f"\nTraining...")
        model = train_model(model, train_loader, val_loader, device,
                           num_epochs=100, patience=20)

        # 평가
        model.eval()
        with torch.no_grad():
            outputs = model(X_test_tensor)
            _, y_pred = torch.max(outputs, 1)
            y_pred = y_pred.cpu().numpy()

        acc = accuracy_score(y_test, y_pred)
        print(f"\nTest Accuracy for {test_person}: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=['walk', 'lie', 'sit']))

        cm = confusion_matrix(y_test, y_pred)
        print(f"Confusion Matrix:")
        print(f"           walk  lie  sit")
        print(f"walk       {cm[0][0]:4d} {cm[0][1]:4d} {cm[0][2]:4d}")
        print(f"lie        {cm[1][0]:4d} {cm[1][1]:4d} {cm[1][2]:4d}")
        print(f"sit        {cm[2][0]:4d} {cm[2][1]:4d} {cm[2][2]:4d}")

        all_results.append({
            'test_person': test_person,
            'accuracy': acc,
            'y_test': y_test,
            'y_pred': y_pred
        })

        # 모델 저장
        torch.save(model.state_dict(), f'csi_lstm_lopo_{test_person}.pt')

    # 3. 전체 결과 요약
    print("\n" + "=" * 60)
    print("LOPO Cross-Validation Summary")
    print("=" * 60)

    for r in all_results:
        print(f"  {r['test_person']}: {r['accuracy']:.4f}")

    avg_acc = np.mean([r['accuracy'] for r in all_results])
    std_acc = np.std([r['accuracy'] for r in all_results])
    print(f"\n  Average Accuracy: {avg_acc:.4f} (+/- {std_acc:.4f})")

    # 전체 confusion matrix
    y_test_all = np.concatenate([r['y_test'] for r in all_results])
    y_pred_all = np.concatenate([r['y_pred'] for r in all_results])

    print(f"\nOverall Classification Report:")
    print(classification_report(y_test_all, y_pred_all, target_names=['walk', 'lie', 'sit']))

    print("\nOverall Confusion Matrix:")
    cm_all = confusion_matrix(y_test_all, y_pred_all)
    print(f"           walk  lie  sit")
    print(f"walk       {cm_all[0][0]:4d} {cm_all[0][1]:4d} {cm_all[0][2]:4d}")
    print(f"lie        {cm_all[1][0]:4d} {cm_all[1][1]:4d} {cm_all[1][2]:4d}")
    print(f"sit        {cm_all[2][0]:4d} {cm_all[2][1]:4d} {cm_all[2][2]:4d}")

    print("\n" + "=" * 60)
    print("Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
