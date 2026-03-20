"""
CSI Data Analysis and DNN Classification
ESP32 CSI 데이터를 사용하여 walk, lie, sit 동작을 분류하는 DNN 모델
"""

import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

# 데이터 경로
DATA_DIR = Path("data")


def load_csi_file(filepath):
    """CSI 파일을 로드하고 파싱합니다."""

    # 인코딩 시도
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
        # 바이트로 읽고 공백 문자 제거 시도
        with open(filepath, 'rb') as f:
            raw = f.read()
        # UTF-16 null bytes 제거
        content = raw.replace(b'\x00', b'').decode('utf-8', errors='ignore')

    # 각 행 파싱
    rows = []
    for line in content.strip().split('\n'):
        line = line.strip()
        if not line or not line.startswith('CSI_DATA'):
            continue

        # CSI 배열 추출 [...]
        match = re.search(r'\[([\d\s\-]+)\]', line)
        if match:
            csi_str = match.group(1)
            # 공백으로 분리하고 숫자만 추출
            csi_values = [int(x) for x in csi_str.split() if x.lstrip('-').isdigit()]

            # RSSI 추출 (보통 4번째 필드)
            parts = line.split(',')
            rssi = None
            for p in parts[3:6]:
                p = p.strip()
                if p.lstrip('-').isdigit() and -100 < int(p) < 0:
                    rssi = int(p)
                    break

            rows.append({
                'rssi': rssi,
                'csi_raw': csi_values
            })

    return rows


def extract_amplitude_phase(csi_raw):
    """
    CSI raw 데이터에서 amplitude와 phase를 추출합니다.
    CSI 데이터는 [I1, Q1, I2, Q2, ...] 형태로 저장됨
    """
    if len(csi_raw) < 2:
        return None, None

    # I, Q 쌍으로 분리
    amplitudes = []
    phases = []

    for i in range(0, len(csi_raw) - 1, 2):
        I = csi_raw[i]
        Q = csi_raw[i + 1]

        # Amplitude = sqrt(I^2 + Q^2)
        amp = np.sqrt(I**2 + Q**2)
        # Phase = arctan2(Q, I)
        phase = np.arctan2(Q, I)

        amplitudes.append(amp)
        phases.append(phase)

    return np.array(amplitudes), np.array(phases)


def load_all_data():
    """모든 CSI 데이터를 로드합니다."""

    data = []
    labels = []
    label_map = {'walk': 0, 'lie': 1, 'sit': 2}

    for csv_file in DATA_DIR.glob("*.csv"):
        filename = csv_file.stem
        # 동작과 사람 추출
        parts = filename.split('_')
        action = parts[0]
        person = parts[1]

        if action not in label_map:
            continue

        rows = load_csi_file(csv_file)
        print(f"Loaded {csv_file.name}: {len(rows)} packets")

        for row in rows:
            if row['csi_raw'] and len(row['csi_raw']) >= 64:
                amp, phase = extract_amplitude_phase(row['csi_raw'])
                if amp is not None and len(amp) > 0:
                    data.append({
                        'amplitude': amp,
                        'phase': phase,
                        'rssi': row['rssi'],
                        'action': action,
                        'person': person,
                        'label': label_map[action]
                    })

    return data


def prepare_features(data, use_amplitude=True, use_phase=True, use_rssi=True):
    """
    특성 벡터를 준비합니다.
    """
    features = []
    labels = []

    # 모든 데이터의 amplitude 길이 확인
    amp_lengths = [len(d['amplitude']) for d in data]
    common_length = min(amp_lengths)
    print(f"Common amplitude length: {common_length}")

    for d in data:
        feature_vec = []

        if use_amplitude:
            amp = d['amplitude'][:common_length]
            feature_vec.extend(amp)

        if use_phase:
            phase = d['phase'][:common_length]
            feature_vec.extend(phase)

        if use_rssi and d['rssi'] is not None:
            feature_vec.append(d['rssi'])
        elif use_rssi:
            feature_vec.append(-50)  # default value

        features.append(feature_vec)
        labels.append(d['label'])

    return np.array(features), np.array(labels)


def main():
    print("=" * 60)
    print("CSI Data Analysis for Activity Recognition")
    print("=" * 60)

    # 1. 데이터 로드
    print("\n[1] Loading CSI data...")
    data = load_all_data()
    print(f"Total samples loaded: {len(data)}")

    # 클래스별 분포 확인
    action_counts = Counter([d['action'] for d in data])
    print(f"Class distribution: {dict(action_counts)}")

    # 2. 특성 추출
    print("\n[2] Extracting features...")
    X, y = prepare_features(data, use_amplitude=True, use_phase=True, use_rssi=True)
    print(f"Feature shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    # 3. 데이터 분할
    print("\n[3] Splitting data...")
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # 정규화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. 기본 분류기로 분류 가능성 확인
    print("\n[4] Testing classification feasibility with basic classifiers...")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }

    for name, clf in classifiers.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{name} Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=['walk', 'lie', 'sit']))

    # 5. PyTorch DNN 모델 구축
    print("\n[5] Building DNN model with PyTorch...")

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    # Device 설정
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 데이터를 Tensor로 변환
    X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
    y_test_tensor = torch.LongTensor(y_test).to(device)

    # Dataset 및 DataLoader 생성
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # DNN 모델 정의
    class CSIClassifier(nn.Module):
        def __init__(self, input_size, num_classes=3):
            super(CSIClassifier, self).__init__()
            self.network = nn.Sequential(
                nn.Linear(input_size, 256),
                nn.ReLU(),
                nn.BatchNorm1d(256),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.BatchNorm1d(64),
                nn.Dropout(0.2),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, num_classes)
            )

        def forward(self, x):
            return self.network(x)

    input_size = X_train_scaled.shape[1]
    model = CSIClassifier(input_size, num_classes=3).to(device)

    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

    # Loss 및 Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)

    # 훈련
    print("\n[6] Training DNN model...")
    num_epochs = 100
    best_acc = 0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []

    # Validation split
    val_size = int(0.2 * len(X_train_tensor))
    train_size = len(X_train_tensor) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=16, shuffle=False)

    patience = 20
    patience_counter = 0
    best_val_loss = float('inf')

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
            _, predicted = torch.max(outputs.data, 1)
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
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_acc = val_acc
            patience_counter = 0
            # 최고 모델 저장
            torch.save(model.state_dict(), 'csi_dnn_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # 최고 모델 로드
    model.load_state_dict(torch.load('csi_dnn_model.pt'))

    # 7. 테스트 평가
    print("\n[7] Evaluating DNN model on test set...")
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_tensor)
        _, y_pred_dnn = torch.max(outputs, 1)
        y_pred_dnn = y_pred_dnn.cpu().numpy()

    test_acc = accuracy_score(y_test, y_pred_dnn)
    print(f"\nDNN Test Accuracy: {test_acc:.4f}")
    print("\nDNN Classification Report:")
    print(classification_report(y_test, y_pred_dnn, target_names=['walk', 'lie', 'sit']))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_dnn)
    print(f"           walk  lie  sit")
    print(f"walk       {cm[0][0]:4d} {cm[0][1]:4d} {cm[0][2]:4d}")
    print(f"lie        {cm[1][0]:4d} {cm[1][1]:4d} {cm[1][2]:4d}")
    print(f"sit        {cm[2][0]:4d} {cm[2][1]:4d} {cm[2][2]:4d}")

    print(f"\nModel saved to 'csi_dnn_model.pt'")

    # 8. 학습 곡선 저장
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(train_losses, label='Train Loss')
        ax1.plot(val_losses, label='Val Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()

        ax2.plot(train_accs, label='Train Acc')
        ax2.plot(val_accs, label='Val Acc')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        print("Training history saved to 'training_history.png'")
    except ImportError as e:
        print(f"Could not save plot: {e}")

    # 9. 스케일러 저장
    import pickle
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Scaler saved to 'scaler.pkl'")

    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
