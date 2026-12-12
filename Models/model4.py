import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

TEXT_COL  = "title"
LABEL_COL = "labels"

datasets = {
    "BB": {
        "train": pd.read_csv("Data/BB_train.csv"),
        "test":  pd.read_csv("Data/BB_val.csv"),
    },
    "BBS": {
        "train": pd.read_csv("Data/BBS_train.csv"),
        "test":  pd.read_csv("Data/BBS_val.csv"),
    },
    "YTC": {
        "train": pd.read_csv("Data/YTC_train.csv"),
        "test":  pd.read_csv("Data/YTC_val.csv"),
    },
}

MODEL_NAME   = "prajjwal1/bert-tiny"
MAX_LEN      = 128
BATCH_SIZE   = 32
EPOCHS       = 3
LR           = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)


class TitleDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            [str(x) for x in texts],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        self.labels = torch.tensor(
            labels, dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: value[idx]
            for key, value in self.encodings.items()
        }

        item["labels"] = self.labels[idx]
        return item


def fit_predict(X_train, y_train, X_test, y_test, name):
    train_loader = DataLoader(
        TitleDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    test_loader = DataLoader(
        TitleDataset(X_test, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    ).to(DEVICE)

    no_decay = ["bias", "LayerNorm.weight"]
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay)],
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(param_groups, lr=LR)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += out.loss.item()
        print(f"  {name} epoch {epoch + 1}/{EPOCHS} — "
              f"loss {running_loss / len(train_loader):.4f}")

    model.eval()
    all_preds = []
    with torch.inference_mode():
        for batch in test_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = model(**batch).logits
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
    y_pred = np.concatenate(all_preds)

    metrics = {
        "model":        name,
        "accuracy":     accuracy_score(y_test, y_pred),
        "precision":    precision_score(y_test, y_pred, zero_division=0),
        "recall":       recall_score(y_test, y_pred, zero_division=0),
        "f1":           f1_score(y_test, y_pred, zero_division=0),
        "train_size":   len(X_train),
        "test_size":    len(X_test),
        "pos_rate":     float(np.mean(y_test)),
        "n_features":   model.config.hidden_size,
    }
    return metrics, y_pred, model


def plot_confusion(y_true, y_pred, name, labels=("neg", "pos")):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name} — Confusion Matrix")
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout(); plt.show()


results, reports = [], {}

#Run training for each dataset
for name, splits in datasets.items():
    train_df, test_df = splits["train"], splits["test"]
    X_train = train_df[TEXT_COL].astype(str).values
    y_train = train_df[LABEL_COL].astype(int).values
    X_test  = test_df[TEXT_COL].astype(str).values
    y_test  = test_df[LABEL_COL].astype(int).values

    print(f"\n{name}")

    m, y_pred, model = fit_predict(X_train, y_train, X_test, y_test, name)
    results.append(m)
    reports[name] = classification_report(
        y_test, y_pred, target_names=["neg", "pos"], zero_division=0
    )

    print(reports[name])
    plot_confusion(y_test, y_pred, name)

    #Output predictions
    preds_df = pd.DataFrame({
        "row_index": np.arange(len(y_test)),
        "title":     X_test,
        "y_true":    y_test,
        "y_pred":    y_pred,
    })
    out_path = f"Predictions/model3_{name}.csv"
    preds_df.to_csv(out_path, index=False)

results_df = pd.DataFrame(results).set_index("model")
print(results_df.round(4).to_string())

#Comparison
metrics_to_plot = ["accuracy", "precision", "recall", "f1"]
ax = results_df[metrics_to_plot].plot(
    kind="bar", figsize=(11, 5), rot=0, colormap="viridis"
)
ax.set_title("BERT Fine-tuning")
ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", padding=2, fontsize=8)
plt.tight_layout(); plt.show()