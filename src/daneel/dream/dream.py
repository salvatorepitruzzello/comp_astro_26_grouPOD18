import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Generator(nn.Module):
    def __init__(self, latent_dim=100, img_size=44):
        super().__init__()
        self.init_size = img_size // 4  # 11
        self.fc = nn.Linear(latent_dim, 128 * self.init_size * self.init_size)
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
        out = self.fc(z).view(z.size(0), 128, self.init_size, self.init_size)
        return self.conv_blocks(out)


class Discriminator(nn.Module):
    def __init__(self, img_size=44):
        super().__init__()
        down_size = img_size // 4  # 11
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
            nn.Linear(64 * down_size * down_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.fc(self.conv_blocks(x))


class DreamGAN:

    def __init__(self, params_dict):
        self.data_path = params_dict["data_path"]
        self.img_size = params_dict.get("img_size")  # 1936
        self.n_points = self.img_size * self.img_size
        self.latent_dim = params_dict.get("latent_dim")
        self.epochs = params_dict.get("epochs")
        self.batch_size = params_dict.get("batch_size")
        self.lr = params_dict.get("learning_rate")
        self.n_samples = params_dict.get("n_samples")
        self.output_dir = params_dict.get("output_dir")
        self.seed = params_dict.get("random_state")

    def _load_data(self):
        df = pd.read_csv(self.data_path)
        if "label" in df.columns:
            df = df[df["label"] == 1]

        flux_cols = [c for c in df.columns if c.startswith("flux_") and not c.startswith("flux_err")]
        X = df[flux_cols].values.astype(np.float32)

        if X.shape[1] >= self.n_points:
            X = X[:, : self.n_points]
        else:
            old_x = np.linspace(0, 1, X.shape[1])
            new_x = np.linspace(0, 1, self.n_points)
            X = np.array([np.interp(new_x, old_x, row) for row in X], dtype=np.float32)

        # Min-Max scaling
        row_min = X.min(axis=1, keepdims=True)
        row_max = X.max(axis=1, keepdims=True)
        X_norm = 2.0 * (X - row_min) / (row_max - row_min + 1e-8) - 1.0

        self.flux_min = float(np.median(row_min))
        self.flux_max = float(np.median(row_max))

        X_img = X_norm.reshape(-1, 1, self.img_size, self.img_size)
        return torch.tensor(X_img, dtype=torch.float32)

    def run(self):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        os.makedirs(self.output_dir, exist_ok=True)

        loader = DataLoader(TensorDataset(self._load_data()), batch_size=self.batch_size, shuffle=True)

        G = Generator(self.latent_dim, self.img_size)
        D = Discriminator(self.img_size)

        criterion = nn.BCELoss()
        opt_G = torch.optim.Adam(G.parameters(), lr=self.lr, betas=(0.5, 0.999))
        opt_D = torch.optim.Adam(D.parameters(), lr=self.lr, betas=(0.5, 0.999))

        for epoch in range(1, self.epochs + 1):
            g_loss_epoch, d_loss_epoch = 0.0, 0.0
            for (real_imgs,) in loader:
                bsz = real_imgs.size(0)
                real_labels = torch.ones((bsz, 1))
                fake_labels = torch.zeros((bsz, 1))

                #train discriminator
                opt_D.zero_grad()
                z = torch.randn(bsz, self.latent_dim)
                fake_imgs = G(z)
                loss_D = 0.5 * (
                    criterion(D(real_imgs), real_labels)
                    + criterion(D(fake_imgs.detach()), fake_labels)
                )
                loss_D.backward()
                opt_D.step()

                #train generator
                opt_G.zero_grad()
                loss_G = criterion(D(fake_imgs), real_labels)
                loss_G.backward()
                opt_G.step()

                d_loss_epoch += loss_D.item()
                g_loss_epoch += loss_G.item()

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Epoch [{epoch}/{self.epochs}] | "
                    f"D Loss: {d_loss_epoch / len(loader):.4f} | "
                    f"G Loss: {g_loss_epoch / len(loader):.4f}"
                )

        self._plot_results(G)

    def _plot_results(self, G):
        G.eval()
        with torch.no_grad():
            z = torch.randn(self.n_samples, self.latent_dim)
            gen_imgs = G(z).numpy()

        curves_1d = gen_imgs.reshape(self.n_samples, self.n_points)
        curves_1d = self.flux_min + 0.5 * (curves_1d + 1.0) * (self.flux_max - self.flux_min)

        plt.figure(figsize=(10, 2.5 * self.n_samples))
        for i in range(self.n_samples):
            plt.subplot(self.n_samples, 1, i + 1)
            plt.plot(curves_1d[i], lw=1)
            plt.axhline(1.0, color="steelblue", ls="--", lw=0.8)
            plt.ylabel("Flux (original scale)")
            plt.title(f"Synthetic Transit Light Curve #{i + 1}")
        plt.xlabel("Time Index")
        plt.tight_layout()

        lc_path = os.path.join(self.output_dir, "dream_light_curves.png")
        plt.savefig(lc_path, dpi=150)
        plt.close()
        print(f"Saved generated light curves to {lc_path}")