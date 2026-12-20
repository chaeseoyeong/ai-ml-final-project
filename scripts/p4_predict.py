from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser
from importlib import import_module

p2_mod = import_module("p2_create_dataset")
Action1DCNN = import_module("p3_train_mlp").Action1DCNN

MODEL_PATH = ROOT / "checkpoints" / "best_final_model.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_ROOT = ROOT / "data" / "test_keypoints"


def evaluate_target_posture(proc_motion, predicted_label):
    """계획서 02항목: 무릎 굽힘 각도와 손목 높이로 목표 자세 도달 여부 판별"""
    dom = p2_mod.extract_domain_features(proc_motion)  # (T, 4): l_knee, r_knee, l_wrist_h, r_wrist_h
    min_knee_deg = float(np.degrees(np.minimum(dom[:, 0], dom[:, 1]).min()))
    max_wrist_h = float(np.maximum(dom[:, 2], dom[:, 3]).max())

    if predicted_label == "squat":
        reached = min_knee_deg <= 115.0
        return f"{'Target Reached' if reached else 'Shallow Squat'} (Min Knee: {min_knee_deg:.1f} deg)"
    elif predicted_label == "lunge":
        reached = min_knee_deg <= 115.0
        return f"{'Target Reached' if reached else 'Shallow Lunge'} (Min Knee: {min_knee_deg:.1f} deg)"
    elif predicted_label == "jumping_jack":
        reached = max_wrist_h >= 0.35
        return f"{'Hands Raised High' if reached else 'Low Arm Raise'} (Max Wrist Rel-H: {max_wrist_h:.2f})"
    return f"Knee: {min_knee_deg:.1f} deg | WristH: {max_wrist_h:.2f}"


def export_unity_csv(motion, output_path):
    rows = []
    T, n_bones, _ = motion.shape
    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, float(x), float(y), float(z), 1.0])

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Unity CSV saved: {output_path}")


def run_inference_on_file(npz_path, model, id_to_label):
    raw_motion = p2_mod.load_raw_keypoints(npz_path)
    proc_motion = p2_mod.preprocess_motion(raw_motion, window_size=5)
    _, _, feat_sequences = p2_mod.extract_three_views(raw_motion)

    if not feat_sequences:
        raise ValueError(f"Video is shorter than 30 detected frames: {npz_path}")

    X = torch.from_numpy(np.asarray(feat_sequences, dtype=np.float32))
    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    avg_probabilities = probabilities.mean(dim=0)
    predicted_id = avg_probabilities.argmax().item()
    predicted_label = id_to_label[predicted_id]
    confidence = float(avg_probabilities[predicted_id].item())
    posture_msg = evaluate_target_posture(proc_motion, predicted_label)
    return proc_motion, feat_sequences, avg_probabilities, predicted_id, predicted_label, confidence, posture_msg


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    model = Action1DCNN(feat_dim=103, num_classes=len(labels))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    # 전체 테스트셋 요약 출력 (각 클래스 및 실패 구간 확인용)
    all_test_files = sorted(TEST_ROOT.rglob("*.npz"))
    if not all_test_files:
        raise FileNotFoundError(f"No test .npz files found in {TEST_ROOT}")

    print("\n=== 테스트셋 전체 예측 요약 ===")
    for tp in all_test_files:
        gt_name = tp.parent.name
        _, _, _, _, pred_lbl, conf, pos_msg = run_inference_on_file(tp, model, id_to_label)
        mark = "O" if gt_name == pred_lbl else "X (오분류)"
        print(f"[{mark}] GT: {gt_name:<12} | Pred: {pred_lbl:<12} ({conf*100:5.1f}%) | {pos_msg} | {tp.name}")

    # 브라우저 3D 뷰어에 띄울 대상 파일 선택 (CLI 인자 지정 가능, 없으면 첫 번째 테스트 파일)
    target_path = Path(sys.argv[1]) if len(sys.argv) > 1 else all_test_files[0]
    proc_motion, sequences, avg_probs, pred_id, predicted_label, confidence, posture_msg = run_inference_on_file(
        target_path, model, id_to_label
    )

    print(f"\n[3D 시각화 대상] {target_path.name} (Frames: {len(proc_motion)}, Windows: {len(sequences)})")
    for i, prob in enumerate(avg_probs):
        print(f"  {id_to_label[i]}: {prob.item():.4f}")
    print(f"Predicted action: {predicted_label} ({confidence*100:.1f}%) | {posture_msg}")

    output_path = ROOT / "data" / "output" / f"{target_path.stem}_{predicted_label}.csv"
    export_unity_csv(proc_motion, output_path)

    # 원본과 동일하게 브라우저에서 3D 스켈레톤 + 예측 라벨 + 신뢰도 + 자세 판별 표시
    vis = PoseViser(fps=30)
    vis.server.gui.add_text("Predicted Action", initial_value=predicted_label, disabled=True)
    vis.server.gui.add_number("Confidence", initial_value=round(confidence, 4), disabled=True)
    vis.server.gui.add_text("Target Posture", initial_value=posture_msg, disabled=True)
    vis.play_sequence(proc_motion)


if __name__ == "__main__":
    main()
