import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("FI_PROVIDER", "tcp")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import corner
import taurex.log

from mpi4py import MPI
from taurex.binning import FluxBinner
from taurex.cache import CIACache, OpacityCache
from taurex.chemistry import ConstantGas, TaurexChemistry
from taurex.contributions import (
    AbsorptionContribution,
    CIAContribution,
    RayleighContribution,
    SimpleCloudsContribution,
)
from taurex.data.spectrum.array import ArraySpectrum
from taurex.model import TransmissionModel
from taurex.optimizer.multinest import MultiNestOptimizer
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Isothermal

R_EARTH_RJUP = 6371.0 / 71492.0
M_EARTH_MJUP = 1.0 / 317.83


def rebin_spectrum(wl, depth, err, R=55):
    # Inverse-variance weighted rebinning at constant spectral resolution R
    n_bins = int(np.ceil(R * np.log(wl.max() / wl.min())))
    edges = np.geomspace(wl.min(), wl.max(), n_bins + 1)
    wl_b, d_b, e_b = [], [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (wl >= lo) & (wl <= hi if i == n_bins - 1 else wl < hi)
        if np.any(m):
            w = 1.0 / err[m] ** 2
            wl_b.append(np.sum(w * wl[m]) / np.sum(w))
            d_b.append(np.sum(w * depth[m]) / np.sum(w))
            e_b.append(1.0 / np.sqrt(np.sum(w)))
    return np.array(wl_b), np.array(d_b), np.array(e_b)


class Retrieval:
    def __init__(self, params, base_dir="."):
        base = Path(base_dir)
        resolve = lambda p: str((base / Path(p).expanduser()).resolve())

        self.p = params
        self.cfg = params["retrieve"]
        self.xsec_path = resolve(params["opacity_path"])
        self.cia_path = resolve(params["cia_path"])
        self.dat_file = resolve(self.cfg["spectrum"])
        self.out_dir = resolve(self.cfg.get("output_dir", "."))
        self.prefix = self.cfg.get("output_prefix", "retrieval")
        self.live_points = int(self.cfg.get("live_points"))
        self.plot_R = float(self.cfg.get("plot_resolution", 55))
        self.fit = {k: [float(b) for b in v] for k, v in self.cfg["fit"].items()}

        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()

    def build_model(self):
        star, planet, atm = self.p["star"], self.p["planet"], self.p["atmosphere"]

        taurex.log.disableLogging()
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(self.xsec_path)
        CIACache().set_cia_path(self.cia_path)

        obs = ArraySpectrum(np.loadtxt(self.dat_file))

        chemistry = TaurexChemistry(
            fill_gases=["H2", "He"],
            ratio=float(atm.get("he_h2_ratio", 0.172)),
        )
        for mol, vmr in atm["molecules"].items():
            chemistry.addGas(ConstantGas(mol, mix_ratio=float(vmr)))

        nlayers = int(atm.get("n_layers", 100))
        temp = Isothermal(T=float(atm["temperature"]))
        temp.nlayers = nlayers

        tm = TransmissionModel(
            planet=Planet(
                planet_radius=float(planet["radius_earth"]) * R_EARTH_RJUP,
                planet_mass=float(planet["mass_earth"]) * M_EARTH_MJUP,
            ),
            temperature_profile=temp,
            chemistry=chemistry,
            star=BlackbodyStar(
                temperature=float(star["temperature"]),
                radius=float(star["radius"]),
            ),
            atm_min_pressure=float(atm.get("min_pressure", 1e-1)),
            atm_max_pressure=float(atm.get("max_pressure", 1e6)),
            nlayers=nlayers,
        )
        tm.add_contribution(AbsorptionContribution())
        tm.add_contribution(CIAContribution(cia_pairs=["H2-H2", "H2-He"]))
        tm.add_contribution(RayleighContribution())
        if atm.get("clouds_pressure") is not None:
            tm.add_contribution(
                SimpleCloudsContribution(clouds_pressure=float(atm["clouds_pressure"]))
            )

        tm.build()
        _ = tm.model(obs.wavenumberGrid)
        return tm, obs

    def run(self):
        if self.rank == 0:
            os.makedirs(self.out_dir, exist_ok=True)
        self.comm.Barrier()
        os.chdir(self.out_dir)
        outdir = f"multinest_{self.prefix}"
        if self.rank == 0:
            os.makedirs(outdir, exist_ok=True)
        self.comm.Barrier()

        tm, obs = self.build_model()
        if self.rank == 0:
            print(f"Active Gases: {tm.chemistry.activeGases} | Fit: {list(self.fit)}", flush=True)

        opt = MultiNestOptimizer(
            multi_nest_path=outdir, num_live_points=self.live_points, resume=False
        )
        opt.set_model(tm)
        opt.set_observed(obs)
        for name, bounds in self.fit.items():
            opt.enable_fit(name)
            opt.set_boundary(name, bounds)

        opt.fit()
        taurex.log.disableLogging()

        if self.rank == 0:
            self.save_results(opt, tm, obs)
        self.comm.Barrier()

    def save_results(self, opt, tm, obs):
        _, map0, _, vals0 = list(opt.get_solution())[0]
        vals0 = dict(vals0)
        st = vals0.get("Statistics", {})
        logz = st.get("local log-evidence", st.get("Log-Evidence", np.nan))
        logz_err = st.get("local log-evidence error", st.get("Log-Evidence-Error", np.nan))

        samples = np.asarray(vals0["tracedata"])
        weights_norm = np.asarray(vals0["weights"])
        weights_norm /= weights_norm.sum()

        # retrieved median model
        med_params = np.median(samples, axis=0)
        wl_hi = np.linspace(obs.wavelengthGrid.min() * 0.98, obs.wavelengthGrid.max() * 1.02, 400)
        hi_wn = np.sort(10000.0 / wl_hi)
        opt.update_model(med_params)
        mid = FluxBinner(hi_wn).bin_model(tm.model(hi_wn))[1]

        # txt
        lines = [
            f"{self.prefix} | logZ = {logz:.3f} +/- {logz_err:.3f}",
            f"  {'parameter':20s} {'median':>10s} {'-1sigma':>9s} {'+1sigma':>9s}",
        ]
        for name, pdata in vals0["fit_params"].items():
            med, sm, sp = float(pdata["value"]), float(pdata["sigma_m"]), float(pdata["sigma_p"])
            lines.append(f"  {name:20s} {med:10.4f} {sm:9.4f} {sp:9.4f}")

        text = "\n".join(lines) + "\n"
        print("\n" + text)
        with open(os.path.join(self.out_dir, f"{self.prefix}.txt"), "w") as f:
            f.write(text)

        # binned plot for visualization
        order = np.argsort(obs.wavelengthGrid)
        wl_b, sp_b, err_b = rebin_spectrum(
            obs.wavelengthGrid[order], obs.spectrum[order], obs.errorBar[order], R=self.plot_R
        )
        wl_plot = 10000.0 / hi_wn

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(wl_plot, mid * 1e6, lw=1.4, label="Median model")
        ax.errorbar(
            wl_b, sp_b * 1e6, yerr=err_b * 1e6, fmt="o", color="k", ms=4, elinewidth=0.9,
            label=f"Data (binned to R={int(self.plot_R)})",
        )
        ax.set_xlabel(r"Wavelength ($\mu$m)")
        ax.set_ylabel(r"Transit depth $(R_p/R_s)^2$ [ppm]")
        ax.set_title(self.prefix)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(self.out_dir, f"{self.prefix}_spectrum.png"), dpi=150)
        plt.close(fig)

        # corner plot
        fig_c = corner.corner(
            samples,
            weights=weights_norm,
            labels=list(vals0["fit_params"].keys()),
            bins=30,
            smooth=1.0,
            levels=(0.68, 0.95),
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_fmt=".3g",
        )
        fig_c.suptitle(f"{self.prefix} - Posteriors", fontsize=13)
        fig_c.subplots_adjust(top=0.92)
        fig_c.savefig(os.path.join(self.out_dir, f"{self.prefix}_posteriors.png"), dpi=130)
        plt.close(fig_c)