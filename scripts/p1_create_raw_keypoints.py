import os
import re
import glob
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

CLASSES = ["squat", "lunge", "jumping_jack"]

# 클래스당 학습/검증용 유튜브 5개 (테스트는 직접 촬영한 로컬 영상 사용)
YOUTUBE_DATASET = {
    "train_val": {
        "squat": [
            "https://www.youtube.com/watch?v=-5LhNSMBrEs",
            "https://www.youtube.com/watch?v=l83R5PblSMA",
            "https://www.youtube.com/watch?v=dVjfUlXK93k",
            "https://www.youtube.com/watch?v=zhGVm7IBPuY",
            "https://www.youtube.com/watch?v=ckvHymGK3s0",
        ],
        "lunge": [
            "https://www.youtube.com/watch?v=FdkewwNR0cM",
            "https://www.youtube.com/watch?v=znEIXTGPCV0",
            "https://www.youtube.com/watch?v=mJilHWIBWO8",
            "https://www.youtube.com/watch?v=MxfTNXSFiYI",
            "https://www.youtube.com/watch?v=3TM-vVWuLYE",
        ],
        "jumping_jack": [
            "https://www.youtube.com/watch?v=bT2iY8IjEU0",
            "https://www.youtube.com/watch?v=yg3KQQn3QWg",
            "https://www.youtube.com/watch?v=7Pxr4xOrhNk",
            "https://www.youtube.com/watch?v=EWAZlmjGlU8",
            "https://www.youtube.com/watch?v=iSSAk4XCsRA",
        ],
    },
    "test": {
        "squat": [],
        "lunge": [],
        "jumping_jack": [],
    },
}

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


def download_youtube(url, save_dir, prefix):
    os.makedirs(save_dir, exist_ok=True)
    yt = YouTube(url)
    safe_title = re.sub(r"[^\w\-_]", "_", yt.title)[:40]
    name = f"{prefix}_{safe_title}"
    filepath = os.path.join(save_dir, f"{name}.mp4")

    if os.path.exists(filepath):
        return filepath, name

    stream = (
        yt.streams.filter(progressive=True, file_extension="mp4")
        .order_by("resolution")
        .desc()
        .first()
    )
    if stream is None:
        stream = yt.streams.filter(file_extension="mp4").first()
    stream.download(output_path=save_dir, filename=f"{name}.mp4")
    print(f"Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data", max_seconds=45):
    os.makedirs(dir_path, exist_ok=True)
    out_path = os.path.join(dir_path, f"{name}.npz")
    if os.path.exists(out_path):
        print(f"Already exists → {out_path}")
        return

    cap = cv2.VideoCapture(video_path)
    # 아이폰 세로 .mov 회전 메타데이터 보정 (이중 회전 방지)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    meta_val = cap.get(cv2.CAP_PROP_ORIENTATION_META)
    orientation = int(round(meta_val)) % 360 if np.isfinite(meta_val) else 0
    print(f"Extracting {name} (orientation={orientation} deg)...")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    max_frames = int(fps * max_seconds)
    total_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames)
    pose_rows = []

    pbar = tqdm(
        total=total_frames,
        desc=f"Extracting {name}",
        ascii=True,
        dynamic_ncols=False,
        disable=True,
    )
    frame_idx = 0

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # 메타데이터 각도만큼 프레임 회전
        if orientation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif orientation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif orientation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,  # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    if not pose_rows:
        print(f"No pose detected → {video_path}")
        return

    df = pd.DataFrame(pose_rows)
    np.savez(out_path, data=df.to_numpy())
    print(f"Saved 3D keypoints → {out_path}")


def main():
    # 1. 유튜브 영상 다운로드 (train_val)
    for split, cls_dict in YOUTUBE_DATASET.items():
        v_base = RAW_VIDEO_DIR if split == "train_val" else TEST_VIDEO_DIR
        for cls_name, urls in cls_dict.items():
            for idx, url in enumerate(urls, start=1):
                try:
                    download_youtube(url, os.path.join(v_base, cls_name), f"yt_{idx:02d}")
                except Exception as e:
                    print(f"Download failed ({url}): {e}")

    # 2. 다운로드된 영상 + 직접 촬영한 로컬 영상 전체 키포인트 추출
    pairs = [
        (RAW_VIDEO_DIR, RAW_KEYPOINT_DIR),
        (TEST_VIDEO_DIR, RAW_TEST_DIR),
    ]
    for v_root, k_root in pairs:
        for cls_name in CLASSES:
            v_dir = os.path.join(v_root, cls_name)
            if not os.path.isdir(v_dir):
                continue
            videos = sorted(
                glob.glob(os.path.join(v_dir, "*.mp4"))
                + glob.glob(os.path.join(v_dir, "*.mov"))
                + glob.glob(os.path.join(v_dir, "*.MOV"))
            )
            for vp in videos:
                stem = os.path.splitext(os.path.basename(vp))[0]
                extract_3d_keypoints(vp, os.path.join(k_root, cls_name), stem)


if __name__ == "__main__":
    main()
