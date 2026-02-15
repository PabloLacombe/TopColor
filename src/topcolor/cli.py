from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

from .extract import ColorCluster, extract_colors, save_coverage_bar, save_swatch


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="topcolor",
        description="Extract dominant colors from an image without manually selecting k.",
    )
    parser.add_argument("image", type=Path, help="Path to the image file.")
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="How many ranked colors to return (default: 10).",
    )
    parser.add_argument(
        "--min-percent",
        type=float,
        default=0.5,
        help="Ignore colors that represent less than this percentage (default: 0.5).",
    )
    parser.add_argument(
        "--merge-delta-e",
        type=float,
        default=12.0,
        help="Merge colors closer than this LAB distance (default: 12.0).",
    )
    parser.add_argument(
        "--shade-merge-delta-e",
        type=float,
        default=None,
        help=(
            "Second-stage merge distance for adjacent shade variants "
            "(default: merge-delta-e + 5)."
        ),
    )
    parser.add_argument(
        "--quantize-colors",
        type=int,
        default=128,
        help="Pre-quantization palette size before adaptive merging (default: 128).",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=200_000,
        help="Downscale large images above this pixel count for speed (default: 200000).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON instead of a table.",
    )
    parser.add_argument(
        "--swatch",
        type=Path,
        help="Optional output image path for a color swatch summary.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated artifacts (default: ./outputs).",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Do not generate visualization files in the output directory.",
    )
    return parser


def _clusters_to_dicts(clusters: list) -> list[dict]:
    return [
        {
            "rank": i + 1,
            "hex": c.hex,
            "rgb": c.rgb,
            "percent": round(c.percent, 4),
            "pixel_count": c.pixel_count,
        }
        for i, c in enumerate(clusters)
    ]


def _hsv(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    r, g, b = rgb
    return colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)


def _hue_distance_deg(h1: float, h2: float) -> float:
    d = abs((h1 * 360.0) - (h2 * 360.0))
    return min(d, 360.0 - d)


def _build_semantic_summary(clusters: list) -> dict:
    primary_min_percent = 7.0
    secondary_min_percent = 0.8

    primary = [c for c in clusters if c.percent >= primary_min_percent]
    if not primary:
        primary = clusters[: min(3, len(clusters))]

    primary_hsv = [_hsv(c.rgb) for c in primary]

    secondary: list = []
    neutral_added = False
    for c in clusters:
        if c in primary:
            continue
        if c.percent < secondary_min_percent:
            continue
        h, s, v = _hsv(c.rgb)

        too_close_to_primary = False
        for hp, sp, vp in primary_hsv:
            if _hue_distance_deg(h, hp) < 16 and abs(s - sp) < 0.20 and abs(v - vp) < 0.20:
                too_close_to_primary = True
                break
        if too_close_to_primary:
            continue

        if s < 0.12:
            if neutral_added:
                continue
            neutral_added = True
            secondary.append(c)
            continue

        too_close_to_secondary = False
        for sc in secondary:
            hs, ss, vs = _hsv(sc.rgb)
            if _hue_distance_deg(h, hs) < 18 and abs(s - ss) < 0.18 and abs(v - vs) < 0.18:
                too_close_to_secondary = True
                break
        if too_close_to_secondary:
            continue

        secondary.append(c)
        if len(secondary) >= 6:
            break

    return {
        "primary": _clusters_to_dicts(primary),
        "secondary": _clusters_to_dicts(secondary),
    }


def _merge_color_families(clusters: list[ColorCluster]) -> list[ColorCluster]:
    if not clusters:
        return []

    total_pixels = sum(c.pixel_count for c in clusters)
    families: list[dict] = []

    for c in sorted(clusters, key=lambda x: x.pixel_count, reverse=True):
        h, s, v = _hsv(c.rgb)
        best_idx = -1
        best_score = float("inf")

        for i, fam in enumerate(families):
            fh, fs, fv = _hsv(fam["rgb"])
            hd = _hue_distance_deg(h, fh)
            sd = abs(s - fs)
            vd = abs(v - fv)

            is_neutral_pair = s < 0.14 and fs < 0.14
            if is_neutral_pair:
                if vd > 0.22:
                    continue
                score = (vd / 0.22) + (sd / 0.14)
            else:
                if hd > 18 or sd > 0.36 or vd > 0.45:
                    continue
                score = (hd / 18.0) + (sd / 0.36) + (vd / 0.45)

            if score < best_score:
                best_score = score
                best_idx = i

        if best_idx == -1:
            families.append(
                {
                    "r_sum": c.rgb[0] * c.pixel_count,
                    "g_sum": c.rgb[1] * c.pixel_count,
                    "b_sum": c.rgb[2] * c.pixel_count,
                    "count": c.pixel_count,
                    "rgb": c.rgb,
                }
            )
            continue

        fam = families[best_idx]
        fam["r_sum"] += c.rgb[0] * c.pixel_count
        fam["g_sum"] += c.rgb[1] * c.pixel_count
        fam["b_sum"] += c.rgb[2] * c.pixel_count
        fam["count"] += c.pixel_count
        cnt = fam["count"]
        fam["rgb"] = (
            int(round(fam["r_sum"] / cnt)),
            int(round(fam["g_sum"] / cnt)),
            int(round(fam["b_sum"] / cnt)),
        )

    merged: list[ColorCluster] = []
    for fam in families:
        cnt = int(fam["count"])
        rgb = fam["rgb"]
        merged.append(
            ColorCluster(
                rgb=rgb,
                hex="#{:02X}{:02X}{:02X}".format(*rgb),
                percent=(100.0 * cnt / total_pixels),
                pixel_count=cnt,
            )
        )

    return sorted(merged, key=lambda x: x.pixel_count, reverse=True)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")

    clusters = extract_colors(
        args.image,
        quantize_colors=args.quantize_colors,
        min_percent=args.min_percent,
        merge_delta_e=args.merge_delta_e,
        shade_merge_delta_e=args.shade_merge_delta_e,
        max_pixels=args.max_pixels,
    )

    if not clusters:
        raise SystemExit("No dominant colors found. Try lowering --min-percent.")

    detailed_clusters = clusters
    clusters = _merge_color_families(detailed_clusters)[: args.top]

    out_dir = args.output_dir / args.image.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    semantic = _build_semantic_summary(clusters)
    raw_colors_json_path = out_dir / "raw_colors.json"
    raw_colors_json_path.write_text(
        json.dumps(_clusters_to_dicts(detailed_clusters), indent=2),
        encoding="utf-8",
    )
    colors_json_path = out_dir / "colors.json"
    colors_json_path.write_text(json.dumps(_clusters_to_dicts(clusters), indent=2), encoding="utf-8")
    semantic_json_path = out_dir / "semantic.json"
    semantic_json_path.write_text(json.dumps(semantic, indent=2), encoding="utf-8")

    if args.swatch:
        save_swatch(clusters, args.swatch)
    if not args.no_viz:
        save_swatch(clusters, out_dir / "swatch.png")
        save_coverage_bar(clusters, out_dir / "coverage_bar.png")

    if args.json:
        print(json.dumps(_clusters_to_dicts(clusters), indent=2))
        print(f"\nSaved: {raw_colors_json_path}")
        print(f"\nSaved: {colors_json_path}")
        print(f"Saved: {semantic_json_path}")
        if not args.no_viz:
            print(f"Saved: {out_dir / 'swatch.png'}")
            print(f"Saved: {out_dir / 'coverage_bar.png'}")
        return

    print("Rank  HEX      RGB               Percent")
    print("----  -------  ----------------  -------")
    for i, c in enumerate(clusters, start=1):
        print(f"{i:>4}  {c.hex:<7}  {str(c.rgb):<16}  {c.percent:>6.2f}%")

    names = ["Primary", "Secondary", "Tertiary"]
    for idx, name in enumerate(names):
        if idx < len(clusters):
            c = clusters[idx]
            print(f"{name}: {c.hex} ({c.percent:.2f}%)")

    print("\nPrimary palette:")
    for item in semantic["primary"]:
        print(f"- {item['hex']} ({item['percent']:.2f}%)")
    print("Secondary accents:")
    for item in semantic["secondary"]:
        print(f"- {item['hex']} ({item['percent']:.2f}%)")

    print(f"\nSaved: {raw_colors_json_path}")
    print(f"Saved: {colors_json_path}")
    print(f"Saved: {semantic_json_path}")
    if not args.no_viz:
        print(f"Saved: {out_dir / 'swatch.png'}")
        print(f"Saved: {out_dir / 'coverage_bar.png'}")


if __name__ == "__main__":
    main()
