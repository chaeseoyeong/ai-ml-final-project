from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


# 제공된 베이스라인 MLP 구조 (num_classes=3 수정)
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


# 최종 제안 모델: 30프레임 시간축 패턴을 학습하는 1D-CNN 분류기
class Action1DCNN(nn.Module):
    def __init__(self, feat_dim=103, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(feat_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (B, 30, F) -> Conv1d: (B, F, 30)
        return self.classifier(self.features(x.transpose(1, 2)))


def train_single_experiment(X_train, y_train, X_val, y_val, X_test, y_test, num_classes, model_type="mlp"):
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    seq_len, feat_dim = X_train.shape[1], X_train.shape[2]
    if model_type == "mlp":
        model = ActionMLP(input_size=seq_len * feat_dim, num_classes=num_classes).to(device)
    else:
        model = Action1DCNN(feat_dim=feat_dim, num_classes=num_classes).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)),
        batch_size=BATCH_SIZE,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = -1.0
    best_state = None

    for _ in range(EPOCHS):
        model.train()
        for X, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_correct = 0
        with torch.no_grad():
            for X, y in val_loader:
                logits = model(X)
                val_correct += (logits.argmax(dim=1) == y).sum().item()

        val_acc = val_correct / len(y_val)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = torch.softmax(model(torch.tensor(X_test, dtype=torch.float32)), dim=1).numpy()
        test_preds = test_probs.argmax(axis=1)

    test_acc = accuracy_score(y_test, test_preds)
    test_f1 = f1_score(y_test, test_preds, average="macro")
    return model, best_val_acc, test_acc, test_f1, test_preds, test_probs


def main():
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}
    class_names = [id_to_label[i] for i in range(len(labels))]
    num_classes = len(labels)

    y_train = np.load(DATA_DIR / "y_train.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    experiments = [
        ("Exp1_Baseline_MLP (Raw)", "X_train.npy", "X_val.npy", "X_test.npy", "mlp", "best_mlp.pth"),
        ("Exp2_MLP + Median & FloorAlign", "X_train_proc.npy", "X_val_proc.npy", "X_test_proc.npy", "mlp", None),
        ("Exp3_MLP + KneeAngle & WristH", "X_train_feat.npy", "X_val_feat.npy", "X_test_feat.npy", "mlp", None),
        ("Exp4_Final_1DCNN + AllFeatures", "X_train_feat.npy", "X_val_feat.npy", "X_test_feat.npy", "cnn", "best_final_model.pth"),
    ]

    summary = []
    final_preds, final_probs = None, None

    for exp_name, f_tr, f_va, f_te, m_type, ckpt_name in experiments:
        X_tr = np.load(DATA_DIR / f_tr)
        X_va = np.load(DATA_DIR / f_va)
        X_te = np.load(DATA_DIR / f_te)

        model, val_acc, test_acc, test_f1, preds, probs = train_single_experiment(
            X_tr, y_train, X_va, y_val, X_te, y_test, num_classes, model_type=m_type
        )
        summary.append({
            "Experiment": exp_name,
            "Input_Shape": str(X_tr.shape[1:]),
            "Val_Acc": round(val_acc, 4),
            "Test_Acc": round(test_acc, 4),
            "Test_Macro_F1": round(test_f1, 4),
        })
        if ckpt_name:
            torch.save(model.state_dict(), MODEL_DIR / ckpt_name)
        if exp_name.startswith("Exp4_"):
            final_preds, final_probs = preds, probs

    df_res = pd.DataFrame(summary)
    print("\n=== 실험 결과 요약 (보고서 02장 표 작성용) ===")
    print(df_res.to_string(index=False))
    df_res.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)

    # 보고서 템플릿 3장 코드와 동일한 형식으로 혼동 행렬 저장
    cm = confusion_matrix(y_test, final_preds)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title("Confusion Matrix (Final 1D-CNN)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    print(f"\nConfusion matrix saved → {RESULTS_DIR / 'confusion_matrix.png'}")

    # 실패 분석용 오분류 클립 출력
    with open(DATA_DIR / "test_clip_sources.json", "r", encoding="utf-8") as f:
        clip_sources = json.load(f)

    print("\n=== 테스트셋 오분류 클립 (보고서 03장 실패 분석 & 데모 실패 장면용) ===")
    for idx, (src, gt, pr) in enumerate(zip(clip_sources, y_test, final_preds)):
        if gt != pr:
            print(f"Clip {idx:03d} | {src} | 실제: {id_to_label[int(gt)]} -> 예측: {id_to_label[int(pr)]} ({final_probs[idx, pr]*100:.1f}%)")


if __name__ == "__main__":
    main()
