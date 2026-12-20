import os
import sys
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values.astype(np.float32)  # (33,3)
        if pts.shape == (33, 3):
            pts_seq.append(pts)

    return np.array(pts_seq, dtype=np.float32)  # (T,33,3)


def apply_median_filter(seq, window_size=5):
    """계획서 1단계: 5프레임 중간값 필터로 관절 떨림(jitter) 제거"""
    pad = window_size // 2
    padded = np.pad(seq, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    filtered = np.median([padded[i:i + len(seq)] for i in range(window_size)], axis=0)
    return filtered.astype(np.float32)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """
    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """
    T, n_landmarks, _ = motion.shape
    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):
            x, y, z = motion[t, landmark]
            rows.append([t, landmark, float(x), float(y), float(z), 1.0])

    df = pd.DataFrame(
        rows,
        columns=["frame", "landmark", "x", "y", "z", "visibility"],
    )

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Unity CSV saved: {output_path} (Frames: {T})")


def main():
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "**", "*.npz"), recursive=True))
    print(f"Found {len(paths)} raw keypoint files")

    if not paths:
        raise FileNotFoundError(f"No .npz files found in {RAW_KEYPOINTS_DIR}")

    last_target_path = None
    for path in paths:
        cls_name = os.path.basename(os.path.dirname(path))
        stem = os.path.basename(path).replace(".npz", "")
        base = f"{cls_name}_{stem}"

        # 1) Load raw BlazePose sequence
        raw_seq = load_raw_keypoints(path)  # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)

        # 2) 5프레임 중간값 필터 + ground=0 높이 보정
        filtered_seq = apply_median_filter(raw_seq, window_size=5)
        target_seq = create_height_corrected_target(filtered_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)

        output_csv = os.path.join(OUT_DIR, f"{base}_target.csv")
        export_unity_csv(target_seq, output_csv)
        last_target_path = target_out_path

    print("\nDone processing all keypoint files.")

    if last_target_path:
        vis = PoseViser(fps=30)
        target = np.load(last_target_path)
        print("Visualizing:", last_target_path, target.shape)
        vis.play_sequence(target)


if __name__ == "__main__":
    main()
