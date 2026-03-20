"""
CSI 데이터 시각화 - 전처리 적용 버전
- Zero padding 제거
- 중간 null subcarrier 제거
- 유효한 52개 서브캐리어만 사용
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("data")


def load_csi_file(filepath):
    """CSI 파일을 로드하고 파싱합니다."""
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
    CSI raw 데이터에서 amplitude를 추출하고 전처리합니다.

    ESP32 CSI 구조 (64 subcarriers = 128 I/Q values):
    - Index 0-5: Lower guard band (zero padding) -> 제거
    - Index 6-31: Lower subcarriers (-26 ~ -1) -> 유지 (26개)
    - Index 32: DC subcarrier (null, 중간 0) -> 제거
    - Index 33-58: Upper subcarriers (+1 ~ +26) -> 유지 (26개)
    - Index 59-63: Upper guard band (zero padding) -> 제거

    결과: 52개의 유효 서브캐리어
    """
    if len(csi_raw) < 128:
        return None

    amplitudes = []

    # I/Q 쌍으로 amplitude 계산 (64개)
    for i in range(0, min(128, len(csi_raw)), 2):
        I = csi_raw[i]
        Q = csi_raw[i + 1]
        amp = np.sqrt(I**2 + Q**2)
        amplitudes.append(amp)

    amplitudes = np.array(amplitudes)

    # 전처리: 유효한 52개 서브캐리어만 추출
    # Lower subcarriers: index 6-31 (26개)
    # Upper subcarriers: index 33-58 (26개)
    lower = amplitudes[6:32]   # 26개
    upper = amplitudes[33:59]  # 26개

    clean_amplitudes = np.concatenate([lower, upper])  # 52개

    return clean_amplitudes


def extract_amplitude_matrix_clean(csi_data):
    """CSI 데이터에서 전처리된 amplitude 행렬을 추출합니다."""
    amplitudes = []

    for packet in csi_data:
        amp = extract_amplitude_clean(packet)
        if amp is not None and len(amp) == 52:
            amplitudes.append(amp)

    return np.array(amplitudes)  # shape: (num_packets, 52)


def main():
    print("=" * 60)
    print("CSI Visualization with Preprocessing")
    print("- Removing zero padding (guard bands)")
    print("- Removing DC null subcarrier")
    print("- Using 52 valid subcarriers")
    print("=" * 60)

    # 모든 파일 로드
    files_by_action = {'walk': [], 'lie': [], 'sit': []}

    for csv_file in sorted(DATA_DIR.glob("*.csv")):
        filename = csv_file.stem
        parts = filename.split('_')
        action = parts[0]
        person = parts[1]

        if action in files_by_action:
            csi_data = load_csi_file(csv_file)
            amp_matrix = extract_amplitude_matrix_clean(csi_data)
            files_by_action[action].append({
                'person': person,
                'filename': filename,
                'data': amp_matrix
            })
            print(f"Loaded {filename}: {amp_matrix.shape}")

    # 1. 개별 파일별 히트맵 (4x3 그리드)
    print("\n[1] Creating individual heatmaps (cleaned)...")

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    actions = ['walk', 'lie', 'sit']
    persons = ['jhj', 'kjh', 'kmh', 'swt']

    # 전체 데이터의 min/max 찾기
    all_data = []
    for action in actions:
        for item in files_by_action[action]:
            all_data.append(item['data'])
    vmin = min(d.min() for d in all_data)
    vmax = max(d.max() for d in all_data)

    for row, action in enumerate(actions):
        for col, person in enumerate(persons):
            ax = axes[row, col]

            data = None
            for item in files_by_action[action]:
                if item['person'] == person:
                    data = item['data']
                    break

            if data is not None:
                im = ax.imshow(data.T, aspect='auto', cmap='jet',
                              vmin=vmin, vmax=vmax, origin='lower')
                ax.set_title(f'{action}_{person}', fontsize=10)

                if col == 0:
                    ax.set_ylabel('Subcarrier Index (0-51)')
                if row == 2:
                    ax.set_xlabel('Packet Index')
            else:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center')

    plt.suptitle('CSI Amplitude Heatmap - Cleaned (52 Subcarriers)', fontsize=14)
    cbar = fig.colorbar(im, ax=axes, orientation='vertical', fraction=0.02, pad=0.04)
    cbar.set_label('Amplitude')
    plt.tight_layout(rect=[0, 0, 0.95, 0.96])
    plt.savefig('csi_heatmap_individual_clean.png', dpi=150)
    print("Saved: csi_heatmap_individual_clean.png")
    plt.close()

    # 2. 동작별 히트맵
    print("\n[2] Creating action-averaged heatmaps (cleaned)...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, action in enumerate(actions):
        all_packets = []
        for item in files_by_action[action]:
            all_packets.append(item['data'])
        combined = np.vstack(all_packets)

        ax = axes[idx]
        im = ax.imshow(combined.T, aspect='auto', cmap='jet', origin='lower')
        ax.set_title(f'{action.upper()} (all persons, {combined.shape[0]} packets)', fontsize=12)
        ax.set_xlabel('Packet Index')
        ax.set_ylabel('Subcarrier Index (0-51)')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle('CSI Amplitude by Action - Cleaned (52 Subcarriers)', fontsize=14)
    plt.tight_layout()
    plt.savefig('csi_heatmap_by_action_clean.png', dpi=150)
    print("Saved: csi_heatmap_by_action_clean.png")
    plt.close()

    # 3. 서브캐리어별 분산 (동작 구분력)
    print("\n[3] Creating subcarrier variance analysis (cleaned)...")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # 3-1. 동작별 평균 프로파일
    ax1 = axes[0]
    colors = {'walk': 'red', 'lie': 'blue', 'sit': 'green'}
    action_means = {}

    for action in actions:
        all_packets = []
        for item in files_by_action[action]:
            all_packets.append(item['data'])
        combined = np.vstack(all_packets)
        action_means[action] = combined.mean(axis=0)
        std = combined.std(axis=0)

        subcarriers = np.arange(52)
        ax1.plot(subcarriers, action_means[action], label=action,
                color=colors[action], linewidth=2)
        ax1.fill_between(subcarriers,
                        action_means[action] - std,
                        action_means[action] + std,
                        color=colors[action], alpha=0.15)

    ax1.set_xlabel('Subcarrier Index (0-51)')
    ax1.set_ylabel('Mean Amplitude')
    ax1.set_title('Average Amplitude per Subcarrier by Action (with std)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=26, color='gray', linestyle='--', alpha=0.5, label='Lower/Upper boundary')

    # 3-2. 서브캐리어 구분력
    ax2 = axes[1]
    means_matrix = np.array([action_means[a] for a in actions])
    between_action_var = means_matrix.var(axis=0)

    subcarriers = np.arange(52)
    bars = ax2.bar(subcarriers, between_action_var, color='steelblue', alpha=0.7)
    ax2.set_xlabel('Subcarrier Index (0-51)')
    ax2.set_ylabel('Between-Action Variance')
    ax2.set_title('Subcarrier Discriminative Power (Higher = Better for Classification)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axvline(x=26, color='gray', linestyle='--', alpha=0.5)

    # 상위 10개 서브캐리어 강조
    top_indices = np.argsort(between_action_var)[-10:]
    for i in top_indices:
        bars[i].set_color('coral')
        ax2.annotate(f'{i}', (i, between_action_var[i]), ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('csi_subcarrier_variance_clean.png', dpi=150)
    print("Saved: csi_subcarrier_variance_clean.png")
    plt.close()

    # 통계 출력
    print("\n" + "=" * 60)
    print("Statistics:")
    print(f"  Total subcarriers: 52 (after removing padding & null)")
    print(f"  Top 10 discriminative subcarriers: {sorted(top_indices)}")
    print(f"  Max variance: {between_action_var.max():.4f} at index {between_action_var.argmax()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
