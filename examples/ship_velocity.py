"""From an ICEYE SLC product to ship velocities: read, detect, refocus.

    python ship_velocity.py <scene>_SLC.tif <scene>_SLC.json --ships 1

Prints v_curv for the brightest detections. No land mask is used, so bright objects on land are listed
too. Reading the whole scene takes minutes for a 15 GB product; one ship then takes about 5 to 10 minutes and
3 GB of RAM.
"""
import argparse
from pathlib import Path

from aetos_sar_analytics import detect_ships
from aetos_sar_io import open_iceye_slc
from aetos_sar_refocus import RadarParams, refocus_chip

LOOKS = (24, 24)
MARGIN = (256, 1500)  # rows, columns around the box; see "Chip size" in the sar-refocus README


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif")
    parser.add_argument("json")
    parser.add_argument("--ships", type=int, default=1, help="number of detections to measure, brightest first")
    args = parser.parse_args()
    for path in (args.tif, args.json):
        if not Path(path).is_file():
            parser.error(f"file not found: {path}")

    scene = open_iceye_slc(args.tif, args.json)
    p = scene.params
    # Detection needs the spacing on the ground (dr_ground_m), not the slant-range spacing (dr_m).
    ships = detect_ships(scene.multilook_intensity(*LOOKS), LOOKS, (p["dr_ground_m"], p["da_m"]))
    print(f"{len(ships)} detections", flush=True)
    for n, ship in enumerate(ships[:args.ships], 1):
        r0, r1, c0, c1 = ship.bbox_rc
        # Cut a chip around the box, still in the raw TIFF grid.
        w0, w1 = max(0, r0 - MARGIN[0]), min(scene.shape[0], r1 + MARGIN[0])
        x0, x1 = max(0, c0 - MARGIN[1]), min(scene.shape[1], c1 + MARGIN[1])
        chip, nodata = scene.read_chip((w0, w1, x0, x1))
        if nodata.any():
            print(f"{n}: skipped, {int(nodata.sum())} pixels are missing in the product")
            continue
        # Box relative to the chip, then flipped into the frame that refocus_chip uses.
        rows, cols = chip.shape
        b0, b1, d0, d1 = r0 - w0, r1 - w0, c0 - x0, c1 - x0
        if p["o_r"] == -1:
            b0, b1 = rows - b1, rows - b0
        if p["o_a"] == -1:
            d0, d1 = cols - d1, cols - d0
        lat, lon = scene.image_to_ground(ship.row, ship.col)
        radar = RadarParams(**scene.radar_params(lat, lon), sigma_conj=1)  # sets the sign, see the README
        res = refocus_chip(chip, radar, (b0, b1, d0, d1))
        print(f"{n}: lat={lat:.5f} lon={lon:.5f} v_curv={res.v_curv:+.2f} m/s clear={res.clear} "
              f"full aperture={res.v_full:+.2f} seg_spread={res.seg_spread:.2f}", flush=True)


if __name__ == "__main__":
    main()
