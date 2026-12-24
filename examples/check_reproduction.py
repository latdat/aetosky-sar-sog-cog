"""Check that aetos-sar-io + aetos-sar-refocus reproduce the proof of concept on three real ships.

Needs the full SLC GeoTIFF and JSON of the scene named in iceye_ships.json (not in this repository).
PASS means "same numbers as the proof of concept". It does not mean that the velocities are right.
One ship takes about 5 to 10 minutes and 3 GB of RAM.

    python check_reproduction.py <scene>_SLC.tif <scene>_SLC.json --ship ship_1
"""
import argparse
import json
from pathlib import Path
import sys

from aetos_sar_io import open_iceye_slc
from aetos_sar_refocus import RadarParams, refocus_chip

LIMIT = 1e-6  # m/s


def main():
    data = json.loads(Path(__file__).with_name("iceye_ships.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif")
    parser.add_argument("json")
    parser.add_argument("--ship", choices=[s["id"] for s in data["ships"]], help="default: all three")
    args = parser.parse_args()
    for path in (args.tif, args.json):
        if not Path(path).is_file():
            parser.error(f"file not found: {path}")

    scene = open_iceye_slc(args.tif, args.json)
    passed = True
    for ship in data["ships"]:
        if args.ship not in (None, ship["id"]):
            continue
        chip, _ = scene.read_chip(ship["raw_window"])
        # sigma_conj sets the sign of v_curv; the reference values used 1. See "Sign convention" in the README.
        radar = RadarParams(**scene.radar_params(ship["lat_deg"], ship["lon_deg"]), sigma_conj=1)
        res = refocus_chip(chip, radar, ship["bbox_normalised"])
        ours = {"v_curv_6s": res.v_curv, "v_curv_full": res.v_full, "seg_spread": res.seg_spread}
        worst = max(abs(ours[k] - v) for k, v in ship["reference"].items())
        passed &= worst <= LIMIT
        print(f"{ship['id']}: " + ", ".join(f"{k}={v:+.6f}" for k, v in ours.items())
              + f" m/s, clear={res.clear}, largest difference from reference={worst:.3e} m/s", flush=True)
        if ship["warning"]:
            print(f"  warning: {ship['warning']}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
