import argparse
from datetime import datetime, timezone

from daneel.detection import CNNDetector
from daneel.detection import TransitModel, RandomForestDetector
from daneel.parameters import Parameters
from daneel.dream import DreamGAN
from daneel.atmosphere import AtmosphereModel
import os
from daneel.atmosphere import Retrieval


def main():
    parser = argparse.ArgumentParser(description="Model and analyse exoplanet transits.")

    parser.add_argument(
        "-i",
        "--input",
        dest="input_file",
        type=str,
        required=True,
        help="Input par file to pass",
    )

    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("-t", "--transit", action="store_true", help="Plot a transit light curve")
    actions.add_argument("-d", "--detection", dest="detection", type=str, choices=["rf", "cnn"], help="Run exoplanet detection (e.g. rf, cnn)",
    )
    actions.add_argument("--dream", action="store_true", help="Train a GAN to generate synthetic transit light curves")
    #actions.add_argument("-d", "--detect", action="store_true", help="Run exoplanet detection")
    #actions.add_argument("-a", "--atmosphere", action="store_true", help="Run atmospheric characterisation")
    actions.add_argument("-a", "--atmosphere", choices=["model", "retrieve"], help="Run atmospheric modelling or retrieval")
    parser.add_argument("-o", "--output", default="lc.png", help="Output image for --transit")

    args = parser.parse_args()

    """Launch Daneel"""
    start = datetime.now(timezone.utc)

    input_pars = Parameters(args.input_file).params

    if args.transit:
        transit = TransitModel(input_pars['transit'])
        transit.plot_light_curve(args.output)
    elif args.detection:
        if args.detection == "rf":
            rf_detector = RandomForestDetector(input_pars["rf"])
            rf_detector.run()
        elif args.detection == "cnn":
            cnn_detector = CNNDetector(input_pars["cnn"])
            cnn_detector.run()
        else:
            parser.error(f"detection method '{args.detection}' is not implemented yet")
         
    #elif args.detect:
        #parser.error("detection is not implemented yet; use --transit")
        
    elif args.dream:
        dreamer = DreamGAN(input_pars["dream"])
        dreamer.run()
    #elif args.atmosphere:
    #    parser.error("atmospheric characterisation is not implemented yet; use --transit")

    elif args.atmosphere:
        if args.atmosphere == "model":
            atm = AtmosphereModel(input_pars["atmosphere"])
            atm.run()
        elif args.atmosphere == "retrieve":
            base_dir = os.path.dirname(os.path.abspath(args.input_file))
            ret = Retrieval(input_pars["atmosphere"], base_dir=base_dir)
            ret.run()

    finish = datetime.now(timezone.utc)
    print(f"Daneel completed in {(finish - start).total_seconds():.2f}s")


if __name__ == "__main__":
    main()
