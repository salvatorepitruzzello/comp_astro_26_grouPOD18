import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score,
    roc_curve,
)


class CNNDetector:

    def __init__(self, params_dict):
        self.csv_path = params_dict["csv_path"]
        self.n_bins = params_dict.get("n_bins", 1000)
        self.samples_per_class = params_dict.get("samples_per_class", 350)
        self.test_size = params_dict.get("test_size", 0.2)
        self.random_state = params_dict.get("random_state")
        self.conv_filters = params_dict.get("conv_filters")
        self.kernel_sizes = params_dict.get("kernel_sizes")
        self.dense_units = params_dict.get("dense_units")
        self.conv_dropout = params_dict.get("conv_dropout")
        self.gap_dropout = params_dict.get("gap_dropout")
        self.dense_dropout = params_dict.get("dense_dropout")
        self.focal_gamma = params_dict.get("focal_gamma")
        self.focal_alpha = params_dict.get("focal_alpha")
        self.learning_rate = params_dict.get("learning_rate")
        self.output_dir = params_dict.get("output_dir")

    def load_data(self):
        df = pd.read_csv(self.csv_path)
        flux_cols = [f"flux_{i:04d}" for i in range(self.n_bins)]
        X = df[flux_cols].values
        y = df["label"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        idx0 = np.random.choice(np.where(y_train == 0)[0], self.samples_per_class, replace=False)
        idx1 = np.random.choice(np.where(y_train == 1)[0], self.samples_per_class, replace=False)
        X_train = np.vstack([X_train[idx0], X_train[idx1]])
        y_train = np.concatenate([np.zeros(self.samples_per_class), np.ones(self.samples_per_class)])

        idx = np.arange(len(X_train))
        np.random.shuffle(idx)
        X_train, y_train = X_train[idx], y_train[idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).reshape(-1, self.n_bins, 1)
        X_test = scaler.transform(X_test).reshape(-1, self.n_bins, 1)

        return X_train, X_test, y_train, y_test

    def run(self):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, models, regularizers
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        import tensorflow.keras.backend as K

        np.random.seed(self.random_state)
        tf.random.set_seed(self.random_state)

        X_train, X_test, y_train, y_test = self.load_data()

        gamma, alpha = self.focal_gamma, self.focal_alpha

        def focal_loss(y_true, y_pred):
            y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
            pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
            alpha_factor = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
            return K.mean(-alpha_factor * K.pow(1 - pt, gamma) * K.log(pt))

        model = models.Sequential([layers.Input(shape=(self.n_bins, 1))])
        for i, (filters, k_size) in enumerate(zip(self.conv_filters, self.kernel_sizes)):
            model.add(layers.Conv1D(filters, kernel_size=k_size, padding="same", activation="relu"))
            model.add(layers.BatchNormalization())
            if i < len(self.conv_filters) - 1:
                model.add(layers.MaxPooling1D(2))
                model.add(layers.Dropout(self.conv_dropout))
            else:
                model.add(layers.GlobalAveragePooling1D())
                model.add(layers.Dropout(self.gap_dropout))

        for units in self.dense_units:
            model.add(layers.Dense(units, activation="relu", kernel_regularizer=regularizers.l2(0.001)))
            model.add(layers.Dropout(self.dense_dropout))

        model.add(layers.Dense(1, activation="sigmoid"))

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=focal_loss,
            metrics=["accuracy", keras.metrics.AUC(name="auc"), keras.metrics.Recall(name="recall")],
        )
        model.summary()

        callbacks = [
            EarlyStopping(monitor="val_auc", patience=20, restore_best_weights=True, mode="max", verbose=1),
            ReduceLROnPlateau(monitor="val_auc", factor=0.5, patience=8, min_lr=1e-7, mode="max", verbose=1),
        ]

        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=200,
            batch_size=32,
            callbacks=callbacks,
            verbose=1,
        )

        # Youden's J opt thres
        proba = model.predict(X_test, verbose=0).flatten()
        fpr, tpr, thresholds = roc_curve(y_test, proba)
        best_thresh = thresholds[np.argmax(tpr - fpr)]
        y_pred = (proba >= best_thresh).astype(int)

        auc = roc_auc_score(y_test, proba)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        print(f"\nOptimal threshold (Youden's J): {best_thresh:.4f}")
        print(f"AUC-ROC: {auc:.4f}")
        print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
        print("\nConfusion Matrix:\n", cm)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Non-Planet", "Planet"], digits=4, zero_division=0))

        os.makedirs(self.output_dir, exist_ok=True)
        self._save_plots(cm, history, best_thresh)

    def _save_plots(self, cm, history, threshold):
        plt.figure(figsize=(6, 5))
        plt.imshow(cm, cmap="Blues")
        plt.colorbar()
        plt.xticks([0, 1], ["Non-Planet", "Planet"])
        plt.yticks([0, 1], ["Non-Planet", "Planet"])
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(f"CNN Confusion Matrix (threshold={threshold:.3f})")
        for i in range(2):
            for j in range(2):
                plt.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm.sum() * 100:.1f}%)", ha="center", va="center")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "confusion_matrix_final.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(10, 7))
        for idx, (key, title) in enumerate([("loss", "Loss"), ("accuracy", "Accuracy"), ("auc", "AUC"), ("recall", "Recall")], 1):
            plt.subplot(2, 2, idx)
            plt.plot(history.history[key], label="Train")
            plt.plot(history.history[f"val_{key}"], label="Val")
            plt.title(title)
            plt.xlabel("Epoch")
            plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "training_history_final.png"), dpi=300)
        plt.close()