from __future__ import annotations

from io import BytesIO
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageColor, ImageDraw, UnidentifiedImageError


@dataclass(slots=True)
class ColorCluster:
    rgb: tuple[int, int, int]
    hex: str
    percent: float
    pixel_count: int


def _resize_if_needed(img: Image.Image, max_pixels: int) -> Image.Image:
    width, height = img.size
    total = width * height
    if total <= max_pixels:
        return img
    scale = (max_pixels / total) ** 0.5
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float64) / 255.0
    mask = x > 0.04045
    x = np.where(mask, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)

    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = x @ m.T

    white = np.array([0.95047, 1.00000, 1.08883])
    xyz = xyz / white
    eps = 216 / 24389
    kappa = 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)

    l = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([l, a, b], axis=1)


def _hex_from_rgb(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def _compute_adjacency_stats(
    labels: np.ndarray, cluster_count: int
) -> tuple[dict[tuple[int, int], int], np.ndarray]:
    pair_contacts: dict[tuple[int, int], int] = {}
    boundary = np.zeros(cluster_count, dtype=np.int64)

    def _accumulate(a: np.ndarray, b: np.ndarray) -> None:
        diff = a != b
        if not np.any(diff):
            return
        aa = a[diff].astype(np.int64)
        bb = b[diff].astype(np.int64)
        boundary[:] += np.bincount(aa, minlength=cluster_count)
        boundary[:] += np.bincount(bb, minlength=cluster_count)

        lo = np.minimum(aa, bb)
        hi = np.maximum(aa, bb)
        pairs = np.stack([lo, hi], axis=1)
        uniq, counts = np.unique(pairs, axis=0, return_counts=True)
        for (x, y), c in zip(uniq, counts, strict=True):
            key = (int(x), int(y))
            pair_contacts[key] = pair_contacts.get(key, 0) + int(c)

    _accumulate(labels[:, :-1], labels[:, 1:])
    _accumulate(labels[:-1, :], labels[1:, :])
    return pair_contacts, boundary


def _spatially_merge_clusters(
    clusters: list[dict[str, np.ndarray | int]],
    labels: np.ndarray,
    *,
    total_pixels: int,
    shade_merge_delta_e: float,
    min_contact_ratio: float = 0.08,
    max_smaller_percent: float = 12.0,
) -> list[dict[str, np.ndarray | int]]:
    if len(clusters) < 2:
        return clusters

    pair_contacts, boundary = _compute_adjacency_stats(labels, len(clusters))
    if not pair_contacts:
        return clusters

    parent = np.arange(len(clusters), dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for (i, j), contact in sorted(pair_contacts.items(), key=lambda kv: kv[1], reverse=True):
        ri = find(i)
        rj = find(j)
        if ri == rj:
            continue

        ci = clusters[ri]
        cj = clusters[rj]
        count_i = int(ci["count"])
        count_j = int(cj["count"])
        smaller_percent = 100.0 * min(count_i, count_j) / total_pixels
        if smaller_percent > max_smaller_percent:
            continue

        d = float(np.linalg.norm(ci["lab"] - cj["lab"]))
        if d > shade_merge_delta_e:
            continue

        smaller_boundary = max(1, int(min(boundary[i], boundary[j])))
        contact_ratio = contact / smaller_boundary
        if contact_ratio < min_contact_ratio:
            continue

        union(ri, rj)

    groups: dict[int, list[int]] = {}
    for idx in range(len(clusters)):
        r = find(idx)
        groups.setdefault(r, []).append(idx)

    merged: list[dict[str, np.ndarray | int]] = []
    for members in groups.values():
        total = sum(int(clusters[m]["count"]) for m in members)
        lab = sum(clusters[m]["lab"] * int(clusters[m]["count"]) for m in members) / total
        rgb = sum(clusters[m]["rgb"] * int(clusters[m]["count"]) for m in members) / total
        merged.append({"lab": lab, "rgb": rgb, "count": int(total)})

    return merged


def _open_image_rgb(image_path: str | Path) -> Image.Image:
    path = Path(image_path)
    try:
        return Image.open(path).convert("RGB")
    except UnidentifiedImageError:
        if path.suffix.lower() != ".jxl":
            raise

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError(
                "This file looks like JPEG XL (.jxl), but Pillow cannot decode it in this setup "
                "and 'ffmpeg' is not installed. Install ffmpeg (brew install ffmpeg) or convert "
                "the image to PNG/JPG first."
            ) from None

        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-f", "image2pipe", "-vcodec", "png", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip() or "unknown ffmpeg error"
            raise RuntimeError(f"Failed to decode JPEG XL via ffmpeg: {err}") from None

        return Image.open(BytesIO(proc.stdout)).convert("RGB")


def extract_colors(
    image_path: str | Path,
    *,
    quantize_colors: int = 128,
    min_percent: float = 0.5,
    merge_delta_e: float = 12.0,
    shade_merge_delta_e: float | None = None,
    max_pixels: int = 200_000,
) -> list[ColorCluster]:
    img = _open_image_rgb(image_path)
    img = _resize_if_needed(img, max_pixels=max_pixels)
    width, height = img.size

    quantized = img.quantize(
        colors=quantize_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    ).convert("RGB")

    pixels = np.array(quantized).reshape(-1, 3)
    colors, inverse, counts = np.unique(pixels, axis=0, return_inverse=True, return_counts=True)
    total_pixels = int(counts.sum())

    order = np.argsort(counts)[::-1]
    colors = colors[order]
    counts = counts[order]
    orig_idx = order
    labs = _rgb_to_lab(colors)

    clusters: list[dict[str, np.ndarray | int]] = []
    color_to_cluster = np.empty(len(order), dtype=np.int64)

    for rgb, lab, count, source_idx in zip(colors, labs, counts, orig_idx, strict=True):
        if not clusters:
            clusters.append(
                {
                    "lab": lab.astype(np.float64),
                    "rgb": rgb.astype(np.float64),
                    "count": int(count),
                }
            )
            color_to_cluster[int(source_idx)] = 0
            continue

        centroids = np.vstack([c["lab"] for c in clusters])
        distances = np.linalg.norm(centroids - lab, axis=1)
        idx = int(np.argmin(distances))

        if distances[idx] <= merge_delta_e:
            c = clusters[idx]
            old_count = int(c["count"])
            new_count = old_count + int(count)
            weight_old = old_count / new_count
            weight_new = int(count) / new_count
            c["lab"] = c["lab"] * weight_old + lab * weight_new
            c["rgb"] = c["rgb"] * weight_old + rgb * weight_new
            c["count"] = new_count
            color_to_cluster[int(source_idx)] = idx
        else:
            clusters.append(
                {
                    "lab": lab.astype(np.float64),
                    "rgb": rgb.astype(np.float64),
                    "count": int(count),
                }
            )
            color_to_cluster[int(source_idx)] = len(clusters) - 1

    # Second-stage shade merge: only merge similar colors that are highly adjacent in the image.
    # This collapses shading/texture variants while preserving separated regions.
    pixel_cluster_labels = color_to_cluster[inverse].reshape(height, width)
    if shade_merge_delta_e is None:
        shade_merge_delta_e = merge_delta_e + 10.0
    clusters = _spatially_merge_clusters(
        clusters,
        pixel_cluster_labels,
        total_pixels=total_pixels,
        shade_merge_delta_e=shade_merge_delta_e,
    )

    result: list[ColorCluster] = []
    for c in clusters:
        count = int(c["count"])
        percent = 100.0 * count / total_pixels
        if percent < min_percent:
            continue
        rgb_float = np.clip(np.rint(c["rgb"]), 0, 255).astype(int)
        rgb = (int(rgb_float[0]), int(rgb_float[1]), int(rgb_float[2]))
        result.append(
            ColorCluster(
                rgb=rgb,
                hex=_hex_from_rgb(rgb),
                percent=percent,
                pixel_count=count,
            )
        )

    return sorted(result, key=lambda c: c.pixel_count, reverse=True)


def save_swatch(clusters: list[ColorCluster], output_path: str | Path) -> None:
    if not clusters:
        raise ValueError("No clusters available to render.")

    width = 1100
    row_h = 80
    height = row_h * len(clusters)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    for i, c in enumerate(clusters):
        top = i * row_h
        draw.rectangle([0, top, 240, top + row_h], fill=c.rgb)
        text_color = "black"
        luminance = (0.299 * c.rgb[0]) + (0.587 * c.rgb[1]) + (0.114 * c.rgb[2])
        if luminance < 95:
            text_color = "white"
        draw.text((18, top + 28), c.hex, fill=text_color)
        label = f"{i + 1:>2}. {c.hex}  RGB{c.rgb}  {c.percent:6.2f}%"
        draw.text((270, top + 28), label, fill=ImageColor.getrgb("black"))

    image.save(output_path)


def save_coverage_bar(clusters: list[ColorCluster], output_path: str | Path) -> None:
    if not clusters:
        raise ValueError("No clusters available to render.")

    width = 1200
    band_height = 140
    text_height = 170
    height = band_height + text_height
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    start_x = 0
    for c in clusters:
        w = int(round(width * (c.percent / 100.0)))
        end_x = min(width, start_x + max(1, w))
        draw.rectangle([start_x, 0, end_x, band_height], fill=c.rgb)
        start_x = end_x

    if start_x < width:
        draw.rectangle([start_x, 0, width, band_height], fill=clusters[-1].rgb)

    y = band_height + 20
    for i, c in enumerate(clusters, start=1):
        line = f"{i:>2}. {c.hex:<7} {c.percent:6.2f}%  RGB{c.rgb}"
        draw.text((20, y), line, fill="black")
        y += 28
        if y > height - 24:
            break

    image.save(output_path)
