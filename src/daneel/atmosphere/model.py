import os
import numpy as np
import matplotlib.pyplot as plt
import taurex.log

from taurex.cache import OpacityCache, CIACache
from taurex.temperature import Isothermal
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import (
    AbsorptionContribution,
    CIAContribution,
    RayleighContribution,
)


class AtmosphereModel:

    def __init__(self, params):
        self.params = params

    def run(self):
        p = self.params

        taurex.log.disableLogging()
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(p["xsec_path"])
        CIACache().set_cia_path(p["cia_path"])

        planet_name = p.get("planet_name", "Planet")
        nlayers = int(p.get("nlayers"))
        p_min = float(p.get("atm_min_pressure"))
        p_max = float(p.get("atm_max_pressure"))
        uncertainty = float(p.get("uncertainty"))
        fill_gases = p.get("fill_gases", ["H2", "He"])
        he_h2_ratio = float(p.get("he_h2_ratio"))
        cia_pairs = p.get("cia_pairs", ["H2-H2", "H2-He"])

        temp = Isothermal(T=float(p["temperature"]))
        temp.nlayers = nlayers
        planet = Planet(
            planet_radius=float(p["planet_radius"]),
            planet_mass=float(p["planet_mass"]),
        )
        star = BlackbodyStar(
            temperature=float(p["star_temperature"]),
            radius=float(p["star_radius"]),
        )

        
        chemistry = TaurexChemistry(fill_gases=fill_gases, ratio=he_h2_ratio)
        for gas, vmr in p["active_gases"].items():
            chemistry.addGas(ConstantGas(gas, mix_ratio=float(vmr)))

        tm = TransmissionModel(
            planet=planet,
            temperature_profile=temp,
            chemistry=chemistry,
            star=star,
            atm_min_pressure=p_min,
            atm_max_pressure=p_max,
            nlayers=nlayers,
        )
        tm.add_contribution(AbsorptionContribution())
        tm.add_contribution(CIAContribution(cia_pairs=cia_pairs))
        tm.add_contribution(RayleighContribution())
        tm.build()

        native_grid, rprs, tau, _ = tm.model()

        print("Active gases:", tm.chemistry.activeGases)
        print("Inactive gases:", tm.chemistry.inactiveGases)
        assert not np.isnan(rprs).any(), "Nan values present"

        wl = 10000.0 / native_grid
        order = np.argsort(wl)
        wl = wl[order]
        depth = rprs[order]
        err = np.full_like(depth, uncertainty)

        #saved files

        output_dir = p.get("output_dir", ".")
        os.makedirs(output_dir, exist_ok=True)
        prefix = p.get("output_prefix", "Assignment3_taskE")

        spectrum_file = os.path.join(output_dir, f"{prefix}_spectrum.dat")
        plot_file = os.path.join(output_dir, f"{prefix}_spectrum.png")
        params_file = os.path.join(output_dir, f"{prefix}_parameters.txt")

        np.savetxt(
            spectrum_file,
            np.column_stack((wl, depth, err)),
            header="wavelength_um transit_depth uncertainty",
            fmt="%.8e",
        )

        plt.figure(figsize=(8, 5))
        plt.plot(wl, depth, lw=0.4, label=f"Synthetic spectrum ({len(wl)} pts)")
        plt.xscale("log")
        plt.xlabel(r"Wavelength [$\mu$m]")
        plt.ylabel(r"Transit Depth $(R_p/R_s)^2$")
        plt.title(f"{planet_name} - Synthetic Transmission Spectrum")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_file, dpi=150)
        plt.close()

        with open(params_file, "w") as f:
            f.write(f"Planet: {planet_name}\n")
            f.write(f"Planet radius [R_Jup]: {float(p['planet_radius'])}\n")
            f.write(f"Planet mass [M_Jup]: {float(p['planet_mass'])}\n")
            f.write(f"Star temperature [K]: {float(p['star_temperature'])}\n")
            f.write(f"Star radius [R_Sun]: {float(p['star_radius'])}\n")
            f.write(f"Temperature profile: Isothermal (T = {float(p['temperature'])} K)\n")
            f.write(f"Atmosphere pressure range [Pa]: {p_min:.1e} - {p_max:.1e} (nlayers = {nlayers})\n")
            f.write(f"Fill gases: {', '.join(fill_gases)} (ratio = {he_h2_ratio})\n")
            f.write("Active gases (VMR):\n")
            for i, gas in enumerate(tm.chemistry.activeGases):
                vmr = tm.chemistry.activeGasMixProfile[i][0]
                f.write(f"  {gas}: {vmr:.6e}\n")
            f.write(f"Contributions: Absorption, CIA ({', '.join(cia_pairs)}), Rayleigh\n")
            f.write(f"Uncertainty: {uncertainty:.1e} ({uncertainty * 1e6:.1f} ppm)\n")
            f.write(f"Spectrum points: {len(wl)} ({wl.min():.3f} - {wl.max():.3f} um)\n")