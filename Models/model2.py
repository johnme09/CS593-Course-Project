import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

TEXT_COL  = "title"
LABEL_COL = "labels"

datasets = {
    "YTC": {
        "train": pd.read_csv("Data/YTC_train.csv"),
        "test":  pd.read_csv("Data/YTC_val.csv"),
    },
    "BB": {
        "train": pd.read_csv("Data/BB_train.csv"),
        "test":  pd.read_csv("Data/BB_val.csv"),
    },
    "BBS": {
        "train": pd.read_csv("Data/BBS_train.csv"),
        "test":  pd.read_csv("Data/BBS_val.csv"),
    },
}

C             = 1.0          
MAX_FEAT_WORD = 50_000
MAX_FEAT_CHAR = 100_000
WORD_NGRAMS   = (1, 2)
CHAR_NGRAMS   = (3, 5)

def fit_predict(X_train, y_train, X_test, y_test, name):
    # Identical feature pipeline to Model 1 so the comparison is fair.
    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=WORD_NGRAMS,
        max_features=MAX_FEAT_WORD, sublinear_tf=True,
        strip_accents="unicode", lowercase=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=CHAR_NGRAMS,
        max_features=MAX_FEAT_CHAR, sublinear_tf=True,
        strip_accents="unicode", lowercase=True,
    )
    features = FeatureUnion([("word", word_vec), ("char", char_vec)])

    X_tr = features.fit_transform(X_train)
    X_te = features.transform(X_test)

    clf = LinearSVC(
        C=C,
        class_weight="balanced",
        max_iter=5000,
        dual=True,     
    )
    clf.fit(X_tr, y_train)

    y_pred = clf.predict(X_te)
    y_score = clf.decision_function(X_te)

    metrics = {
        "model":        name,
        "accuracy":     accuracy_score(y_test, y_pred),
        "precision":    precision_score(y_test, y_pred, zero_division=0),
        "recall":       recall_score(y_test, y_pred, zero_division=0),
        "f1":           f1_score(y_test, y_pred, zero_division=0),
        "train_size":   len(X_train),
        "test_size":    len(X_test),
        "pos_rate":     float(np.mean(y_test)),
        "n_features":   X_tr.shape[1],
        "mean_margin":  float(np.mean(np.abs(y_score))),  # SVM-specific
    }
    return metrics, y_pred, y_score, features, clf


def plot_confusion(y_true, y_pred, name, labels=("neg", "pos")):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name} — Confusion Matrix (Linear SVM)")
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

    print(f"\n{name} — Linear SVM")

    m, y_pred, y_score, feats, clf = fit_predict(X_train, y_train, X_test, y_test, name)
    results.append(m)
    reports[name] = classification_report(
        y_test, y_pred, target_names=["neg", "pos"], zero_division=0
    )

    print(reports[name])
    plot_confusion(y_test, y_pred, name)

    preds_df = pd.DataFrame({
        "row_index":    np.arange(len(y_test)),
        "title":        X_test,
        "y_true":       y_test,
        "y_pred":       y_pred,
        "svm_margin":   y_score,
    })
    out_path = f"Predictions/model2_{name}.csv"
    preds_df.to_csv(out_path, index=False)

results_df = pd.DataFrame(results).set_index("model")
print(results_df.round(4).to_string())

#Comparison
metrics_to_plot = ["accuracy", "precision", "recall", "f1"]
ax = results_df[metrics_to_plot].plot(
    kind="bar", figsize=(11, 5), rot=0, colormap="plasma"
)
ax.set_title("TF-IDF + Linear SVM")
ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", padding=2, fontsize=8)
plt.tight_layout(); plt.show()