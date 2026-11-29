import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(100, 128 * 11 * 11)
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 11 -> 22
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 22 -> 44
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        out = self.fc(z).view(z.size(0), 128, 11, 11)
        return self.conv_blocks(out)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),  # 44 -> 22
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # 22 -> 11
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 11 * 11, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.fc(self.conv_blocks(x))


class DreamGAN:
    
    def __init__(self, params_dict):
        self.data_path = params_dict["data_path"]
        self.epochs = params_dict.get("epochs", 100)
        self.batch_size = params_dict.get("batch_size", 32)
        self.lr = params_dict.get("learning_rate", 0.0002)
        self.n_samples = params_dict.get("n_samples", 4)
        self.output_dir = params_dict.get("output_dir", ".")
        self.seed = params_dict.get("random_state", 42)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_data(self):
        df = pd.read_csv(self.data_path)
        if "label" in df.columns:
            df = df[df["label"] == 1]

        flux_cols = [c for c in df.columns if c.startswith("flux_") and not c.startswith("flux_err")]
        X = df[flux_cols].values.astype(np.float32)
        
        if X.shape[1] >= 1936:
            X = X[:, :1936]
        else:
            old_x = np.linspace(0, 1, X.shape[1])
            new_x = np.linspace(0, 1, 1936)
            X = np.array([np.interp(new_x, old_x, row) for row in X], dtype=np.float32)

        # Smooth photometric noise
        kernel = np.ones(25, dtype=np.float32) / 25
        X = np.array(
            [np.convolve(np.pad(row, 12, mode="edge"), kernel, mode="valid") for row in X],
            dtype=np.float32,
        )

        # dip centering
        X = np.array([np.roll(row, 968 - int(np.argmin(row))) for row in X], dtype=np.float32)

        # asymmetric z-score scaling into [-1, 1] for Tanh
        med = np.median(X, axis=1, keepdims=True)
        std = np.std(X, axis=1, keepdims=True) + 1e-8
        z = np.clip((X - med) / std, -4.0, 1.0)
        X_norm = 2.0 * (z + 4.0) / 5.0 - 1.0

        return torch.tensor(X_norm.reshape(-1, 1, 44, 44), dtype=torch.float32)

    def run(self):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        os.makedirs(self.output_dir, exist_ok=True)

        loader = DataLoader(TensorDataset(self._load_data()), batch_size=self.batch_size, shuffle=True)

        G = Generator().to(self.device)
        D = Discriminator().to(self.device)

        criterion = nn.BCELoss()
        opt_G = torch.optim.Adam(G.parameters(), lr=self.lr, betas=(0.5, 0.999))
        opt_D = torch.optim.Adam(D.parameters(), lr=self.lr, betas=(0.5, 0.999))

        for epoch in range(1, self.epochs + 1):
            d_loss_sum, g_loss_sum = 0.0, 0.0
            for (real_imgs,) in loader:
                real_imgs = real_imgs.to(self.device)
                bsz = real_imgs.size(0)
                ones = torch.ones((bsz, 1), device=self.device)
                zeros = torch.zeros((bsz, 1), device=self.device)
                
                opt_D.zero_grad()
                z = torch.randn(bsz, 100, device=self.device)
                fake_imgs = G(z)
                loss_D = 0.5 * (criterion(D(real_imgs), ones) + criterion(D(fake_imgs.detach()), zeros))
                loss_D.backward()
                opt_D.step()
                
                opt_G.zero_grad()
                loss_G = criterion(D(fake_imgs), ones)
                loss_G.backward()
                opt_G.step()

                d_loss_sum += loss_D.item()
                g_loss_sum += loss_G.item()

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Epoch [{epoch}/{self.epochs}] | "
                    f"D Loss: {d_loss_sum / len(loader):.4f} | "
                    f"G Loss: {g_loss_sum / len(loader):.4f}"
                )

        
        G.eval()
        with torch.no_grad():
            z = torch.randn(self.n_samples, 100, device=self.device)
            curves_1d = G(z).cpu().numpy().reshape(self.n_samples, 1936)

        plt.figure(figsize=(10, 2.5 * self.n_samples))
        for i in range(self.n_samples):
            plt.subplot(self.n_samples, 1, i + 1)
            plt.plot(curves_1d[i], lw=1)
            plt.ylabel("Norm. Flux")
            plt.title(f"Synthetic Transit Light Curve #{i + 1}")
        plt.xlabel("Time Index")
        plt.tight_layout()

        out_path = os.path.join(self.output_dir, "dream_light_curves.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved generated light curves to {out_path}")