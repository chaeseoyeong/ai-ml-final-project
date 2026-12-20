from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
TEST_DIR = ROOT / "data" / "test_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# MediaPipe BlazePose 33 관절 인덱스
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_FOOT, R_FOOT = 31, 32


def load_raw_keypoints(path):
    if path.suffix == ".npy":
        motion = np.load(path)
        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion.astype(np.float32)
        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)["data"]
        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"],
        )
        pts_seq = []
        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values.astype(np.float32)
            if pts.shape == (33, 3):
                pts_seq.append(pts)
        return np.array(pts_seq, dtype=np.float32)


def preprocess_motion(raw_motion, window_size=5):
    """계획서 전처리: 5프레임 중간값 필터 + 낮은 발 y=0 지면 정렬 + 골반 기준 x,z 중앙 정렬"""
    pad = window_size // 2
    padded = np.pad(raw_motion, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    seq = np.median([padded[i:i + len(raw_motion)] for i in range(window_size)], axis=0).astype(np.float32)

    foot_y = np.minimum(seq[:, L_FOOT, 1], seq[:, R_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0.0)

    hip_center = 0.5 * (seq[:, L_HIP, :] + seq[:, R_HIP, :])
    seq[:, :, 0] -= hip_center[:, 0:1]
    seq[:, :, 2] -= hip_center[:, 2:3]
    return seq


def calc_joint_angle(a, b, c):
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-8
    cos_t = np.sum(ba * bc, axis=-1) / denom
    return np.arccos(np.clip(cos_t, -1.0, 1.0))


def extract_domain_features(proc_motion):
    """계획서 특징: 좌/우 무릎 굽힘 각도(rad) + 상체 길이 대비 손목 높이 -> (T, 4)"""
    l_knee = calc_joint_angle(proc_motion[:, L_HIP], proc_motion[:, L_KNEE], proc_motion[:, L_ANKLE])
    r_knee = calc_joint_angle(proc_motion[:, R_HIP], proc_motion[:, R_KNEE], proc_motion[:, R_ANKLE])

    torso = np.linalg.norm(proc_motion[:, L_SHOULDER] - proc_motion[:, L_HIP], axis=-1) + 1e-8
    l_wrist_h = (proc_motion[:, L_WRIST, 1] - proc_motion[:, L_SHOULDER, 1]) / torso
    r_wrist_h = (proc_motion[:, R_WRIST, 1] - proc_motion[:, R_SHOULDER, 1]) / torso

    return np.stack([l_knee, r_knee, l_wrist_h, r_wrist_h], axis=-1).astype(np.float32)


def create_sequences(feat_array):
    """(T, F) -> (N, SEQ_LENGTH, F)"""
    if not np.isfinite(feat_array).all():
        raise ValueError("Motion contains NaN or Inf")
    sequences = []
    for start in range(0, len(feat_array) - SEQ_LENGTH + 1, STRIDE):
        sequences.append(feat_array[start:start + SEQ_LENGTH])
    return sequences


def split_video_paths(paths, rng):
    """영상 단위 분할 (프레임 단위 데이터 누수 방지)"""
    paths = list(paths)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos for train/validation splitting.")
    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def extract_three_views(motion):
    """하나의 영상에서 (1)원본(99), (2)전처리(99), (3)전처리+각도/손목높이(103) 시퀀스 동시 생성"""
    T = len(motion)
    raw_flat = motion.reshape(T, 99)

    proc = preprocess_motion(motion, window_size=5)
    proc_flat = proc.reshape(T, 99)

    dom = extract_domain_features(proc)  # (T, 4)
    feat_flat = np.concatenate([proc_flat, dom], axis=-1)  # (T, 103)

    return create_sequences(raw_flat), create_sequences(proc_flat), create_sequences(feat_flat)


def build_dataset():
    rng = np.random.default_rng(SEED)
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {class_dir.name: i for i, class_dir in enumerate(class_dirs)}

    buckets = {
        "tr_raw": [], "tr_proc": [], "tr_feat": [], "y_tr": [],
        "va_raw": [], "va_proc": [], "va_feat": [], "y_va": [],
        "te_raw": [], "te_proc": [], "te_feat": [], "y_te": [],
    }
    test_clip_sources = []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = sorted(list(class_dir.glob("*.npz")) + list(class_dir.glob("*.npy")))
        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name} (Train videos: {len(train_paths)}, Val videos: {len(val_paths)})")

        for split, selected_paths in [("tr", train_paths), ("va", val_paths)]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                s_raw, s_proc, s_feat = extract_three_views(motion)
                if not s_raw:
                    print(f"  Skipped (too short): {path.name}")
                    continue
                buckets[f"{split}_raw"].extend(s_raw)
                buckets[f"{split}_proc"].extend(s_proc)
                buckets[f"{split}_feat"].extend(s_feat)
                buckets[f"y_{split}"].extend([label] * len(s_raw))

        # 독립 테스트셋 처리
        test_cls_dir = TEST_DIR / class_dir.name
        if test_cls_dir.is_dir():
            for path in sorted(list(test_cls_dir.glob("*.npz")) + list(test_cls_dir.glob("*.npy"))):
                motion = load_raw_keypoints(path)
                s_raw, s_proc, s_feat = extract_three_views(motion)
                if not s_raw:
                    continue
                buckets["te_raw"].extend(s_raw)
                buckets["te_proc"].extend(s_proc)
                buckets["te_feat"].extend(s_feat)
                buckets["y_te"].extend([label] * len(s_raw))
                test_clip_sources.extend([f"{class_dir.name}/{path.name}"] * len(s_raw))

    if not buckets["tr_raw"] or not buckets["va_raw"]:
        raise RuntimeError("No valid training or validation sequences were created.")

    # 기존 베이스라인 호환 파일 + 실험 비교용 파일 저장
    save_map = {
        "X_train.npy": (buckets["tr_raw"], np.float32),
        "y_train.npy": (buckets["y_tr"], np.int64),
        "X_val.npy": (buckets["va_raw"], np.float32),
        "y_val.npy": (buckets["y_va"], np.int64),
        "X_test.npy": (buckets["te_raw"], np.float32),
        "y_test.npy": (buckets["y_te"], np.int64),
        "X_train_proc.npy": (buckets["tr_proc"], np.float32),
        "X_val_proc.npy": (buckets["va_proc"], np.float32),
        "X_test_proc.npy": (buckets["te_proc"], np.float32),
        "X_train_feat.npy": (buckets["tr_feat"], np.float32),
        "X_val_feat.npy": (buckets["va_feat"], np.float32),
        "X_test_feat.npy": (buckets["te_feat"], np.float32),
    }
    for fname, (arr, dtype) in save_map.items():
        np.save(OUTPUT_DIR / fname, np.asarray(arr, dtype=dtype))

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "test_clip_sources.json", "w", encoding="utf-8") as f:
        json.dump(test_clip_sources, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", np.asarray(buckets["tr_raw"]).shape, "| X_val:", np.asarray(buckets["va_raw"]).shape, "| X_test:", np.asarray(buckets["te_raw"]).shape)
    print("Labels :", labels)


if __name__ == "__main__":
    build_dataset()
