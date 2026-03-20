"""
CSI 데이터 시각화 - Subcarrier vs Packet Heatmap
각 동작(walk, lie, sit)별로 CSI amplitude 패턴을 시각화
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


def extract_amplitude_matrix(csi_data):
    """CSI 데이터에서 amplitude 행렬을 추출합니다."""
    amplitudes = []

    for packet in csi_data:
        packet_amp = []
        for i in range(0, len(packet) - 1, 2):
            I = packet[i]
            Q = packet[i + 1]
            amp = np.sqrt(I**2 + Q**2)
            packet_amp.append(amp)
        amplitudes.append(packet_amp)

    # 모든 패킷의 길이를 맞춤
    min_len = min(len(p) for p in amplitudes)
    amplitudes = [p[:min_len] for p in amplitudes]

    return np.array(amplitudes)  # shape: (num_packets, num_subcarriers)


def main():
    # 모든 파일 로드
    files_by_action = {'walk': [], 'lie': [], 'sit': []}

    for csv_file in sorted(DATA_DIR.glob("*.csv")):
        filename = csv_file.stem
        parts = filename.split('_')
        action = parts[0]
        person = parts[1]

        if action in files_by_action:
            csi_data = load_csi_file(csv_file)
            amp_matrix = extract_amplitude_matrix(csi_data)
            files_by_action[action].append({
                'person': person,
                'filename': filename,
                'data': amp_matrix
            })
            print(f"Loaded {filename}: {amp_matrix.shape}")

    # 1. 개별 파일별 히트맵 (4x3 그리드 - 4명 x 3동작)
    print("\n[1] Creating individual heatmaps...")

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    actions = ['walk', 'lie', 'sit']
    persons = ['jhj', 'kjh', 'kmh', 'swt']

    # 전체 데이터의 min/max 찾기 (일관된 색상 스케일)
    all_data = []
    for action in actions:
        for item in files_by_action[action]:
            all_data.append(item['data'])
    vmin = min(d.min() for d in all_data)
    vmax = max(d.max() for d in all_data)

    for row, action in enumerate(actions):
        for col, person in enumerate(persons):
            ax = axes[row, col]

            # 해당 action, person의 데이터 찾기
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
                    ax.set_ylabel('Subcarrier Index')
                if row == 2:
                    ax.set_xlabel('Packet Index')
            else:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center')

    plt.suptitle('CSI Amplitude Heatmap (Subcarrier vs Packet)', fontsize=14)
    fig.colorbar(im, ax=axes, orientation='vertical', fraction=0.02, pad=0.04, label='Amplitude')
    plt.tight_layout()
    plt.savefig('csi_heatmap_individual.png', dpi=150)
    print("Saved: csi_heatmap_individual.png")
    plt.close()

    # 2. 동작별 평균 히트맵
    print("\n[2] Creating action-averaged heatmaps...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, action in enumerate(actions):
        # 해당 동작의 모든 데이터를 연결
        all_packets = []
        for item in files_by_action[action]:
            all_packets.append(item['data'])

        # 평균 계산 (패킷별 평균이 아닌 전체 연결)
        combined = np.vstack(all_packets)

        ax = axes[idx]
        im = ax.imshow(combined.T, aspect='auto', cmap='jet', origin='lower')
        ax.set_title(f'{action.upper()} (all persons, {combined.shape[0]} packets)', fontsize=12)
        ax.set_xlabel('Packet Index')
        ax.set_ylabel('Subcarrier Index')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle('CSI Amplitude by Action (All Persons Combined)', fontsize=14)
    plt.tight_layout()
    plt.savefig('csi_heatmap_by_action.png', dpi=150)
    print("Saved: csi_heatmap_by_action.png")
    plt.close()

    # 3. 동작별 평균 서브캐리어 프로파일
    print("\n[3] Creating average subcarrier profiles...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 3-1. 동작별 평균 amplitude profile (시간 평균)
    ax1 = axes[0]
    colors = {'walk': 'red', 'lie': 'blue', 'sit': 'green'}

    for action in actions:
        all_packets = []
        for item in files_by_action[action]:
            all_packets.append(item['data'])
        combined = np.vstack(all_packets)

        # 시간 축으로 평균 (각 서브캐리어의 평균)
        mean_profile = combined.mean(axis=0)
        std_profile = combined.std(axis=0)

        subcarriers = np.arange(len(mean_profile))
        ax1.plot(subcarriers, mean_profile, label=action, color=colors[action], linewidth=2)
        ax1.fill_between(subcarriers, mean_profile - std_profile, mean_profile + std_profile,
                        color=colors[action], alpha=0.2)

    ax1.set_xlabel('Subcarrier Index')
    ax1.set_ylabel('Mean Amplitude')
    ax1.set_title('Average Amplitude per Subcarrier (with std)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 3-2. 동작별 시간에 따른 amplitude 변화 (서브캐리어 평균)
    ax2 = axes[1]

    for action in actions:
        all_packets = []
        for item in files_by_action[action]:
            all_packets.append(item['data'])
        combined = np.vstack(all_packets)

        # 서브캐리어 축으로 평균 (각 패킷의 평균)
        mean_over_time = combined.mean(axis=1)

        # 처음 90개 패킷만 (비교를 위해)
        packets = np.arange(min(90, len(mean_over_time)))
        ax2.plot(packets, mean_over_time[:90], label=action, color=colors[action], linewidth=1.5, alpha=0.8)

    ax2.set_xlabel('Packet Index')
    ax2.set_ylabel('Mean Amplitude (averaged over subcarriers)')
    ax2.set_title('Amplitude over Time (first 90 packets per person)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('csi_amplitude_profiles.png', dpi=150)
    print("Saved: csi_amplitude_profiles.png")
    plt.close()

    # 4. 사람별 동작 비교
    print("\n[4] Creating per-person comparison...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, person in enumerate(persons):
        ax = axes[idx]

        for action in actions:
            for item in files_by_action[action]:
                if item['person'] == person:
                    data = item['data']
                    # 서브캐리어 평균
                    mean_over_time = data.mean(axis=1)
                    packets = np.arange(len(mean_over_time))
                    ax.plot(packets, mean_over_time, label=action, color=colors[action], linewidth=1.5)
                    break

        ax.set_xlabel('Packet Index')
        ax.set_ylabel('Mean Amplitude')
        ax.set_title(f'Person: {person}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle('Amplitude over Time by Person', fontsize=14)
    plt.tight_layout()
    plt.savefig('csi_per_person.png', dpi=150)
    print("Saved: csi_per_person.png")
    plt.close()

    # 5. 서브캐리어별 분산 (동작 구분력 지표)
    print("\n[5] Creating subcarrier variance analysis...")

    fig, ax = plt.subplots(figsize=(12, 5))

    # 각 서브캐리어에서 동작별 평균의 분산 계산
    action_means = {}
    for action in actions:
        all_packets = []
        for item in files_by_action[action]:
            all_packets.append(item['data'])
        combined = np.vstack(all_packets)
        action_means[action] = combined.mean(axis=0)

    # 동작 간 분산 (클수록 구분력이 좋음)
    means_matrix = np.array([action_means[a] for a in actions])
    between_action_var = means_matrix.var(axis=0)

    subcarriers = np.arange(len(between_action_var))
    ax.bar(subcarriers, between_action_var, color='steelblue', alpha=0.7)
    ax.set_xlabel('Subcarrier Index')
    ax.set_ylabel('Between-Action Variance')
    ax.set_title('Subcarrier Discriminative Power (Higher = Better for Classification)')
    ax.grid(True, alpha=0.3, axis='y')

    # 상위 10개 서브캐리어 표시
    top_indices = np.argsort(between_action_var)[-10:]
    for i in top_indices:
        ax.annotate(f'{i}', (i, between_action_var[i]), ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('csi_subcarrier_variance.png', dpi=150)
    print("Saved: csi_subcarrier_variance.png")
    plt.close()

    print("\n" + "=" * 60)
    print("Visualization Complete!")
    print("Generated files:")
    print("  - csi_heatmap_individual.png : 개별 파일 히트맵 (4명 x 3동작)")
    print("  - csi_heatmap_by_action.png  : 동작별 히트맵")
    print("  - csi_amplitude_profiles.png : 서브캐리어/시간 프로파일")
    print("  - csi_per_person.png         : 사람별 비교")
    print("  - csi_subcarrier_variance.png: 서브캐리어 구분력")
    print("=" * 60)


if __name__ == "__main__":
    main()
