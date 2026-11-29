import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)


class RandomForestDetector:
    
    def __init__(self, params_dict):
        self.csv_path = params_dict["csv_path"]
        self.n_estimators = params_dict.get("n_estimators")
        self.max_depth = params_dict.get("max_depth")
        self.random_state = params_dict.get("random_state")
        self.output_dir = params_dict.get("output_dir")

    def load_data(self):
        df = pd.read_csv(self.csv_path)
        flux_cols = [f"flux_{i:04d}" for i in range(1000)]
        X = df[flux_cols].values
        y = df["label"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )

        # 350 samples per class
        rng = np.random.default_rng(self.random_state)
        X0 = X_train[y_train == 0]
        X1 = X_train[y_train == 1]
        X0 = X0[rng.choice(len(X0), 350, replace=False)]
        X1 = X1[rng.choice(len(X1), 350, replace=False)]

        X_train = np.vstack([X0, X1])
        y_train = np.array([0] * 350 + [1] * 350)

        idx = np.arange(len(X_train))
        rng.shuffle(idx)
        return X_train[idx], X_test, y_train[idx], y_test

    def run(self):
        X_train, X_test, y_train, y_test = self.load_data()

        rf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
            oob_score=True,
        )
        rf.fit(X_train, y_train)
        print(f"OOB Score: {rf.oob_score_:.4f}")

        # Youden's J
        proba = rf.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, proba)
        best_thresh = thresholds[np.argmax(tpr - fpr)]
        y_pred = (proba >= best_thresh).astype(int)

        auc = roc_auc_score(y_test, proba)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        print(f"Optimal threshold (Youden's J): {best_thresh:.4f}")
        print(f"AUC-ROC: {auc:.4f}")
        print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
        print("\nConfusion Matrix:\n", cm)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Non-Planet", "Planet"], digits=4))

        self._save_plots(y_test, cm, proba, best_thresh)

    def _save_plots(self, y_true, cm, proba, threshold):
        os.makedirs(self.output_dir, exist_ok=True)

        # confusion matrix
        plt.figure()
        plt.imshow(cm, cmap="Blues")
        plt.colorbar()
        plt.xticks([0, 1], ["Non-Planet", "Planet"])
        plt.yticks([0, 1], ["Non-Planet", "Planet"])
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(f"Confusion Matrix (threshold={threshold:.3f})")
        for i in range(2):
            for j in range(2):
                plt.text(j, i, cm[i, j], ha="center", va="center")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "confusion_matrix_rf.png"))
        plt.close()

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, proba)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, proba):.4f}")
        plt.plot([0, 1], [0, 1], "--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "roc_curve_rf.png"))
        plt.close()

        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, proba)
        plt.figure()
        plt.plot(recall, precision, label=f"AP = {average_precision_score(y_true, proba):.4f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "pr_curve_rf.png"))
        plt.close()