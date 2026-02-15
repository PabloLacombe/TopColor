# TopColor

Extract dominant image colors without manually choosing a fixed `k`.

## Why this approach

Instead of plain k-means, this pipeline:

1. Pre-quantizes the image to remove pixel-level noise.
2. Merges nearby colors in CIELAB color space using a distance threshold (`--merge-delta-e`).
3. Drops tiny artifacts with a minimum coverage filter (`--min-percent`).
4. Ranks remaining colors by image coverage.

That gives adaptive behavior:

- mostly one hue with shade variation -> merged into a few dominant clusters
- rainbow-like image -> keeps more distinct clusters
- tiny artifacts -> filtered out

## Install

```bash
cd /Users/pablolacombe/Documents/Github/TopColor
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Usage

```bash
topcolor /absolute/path/to/image.jpg
```

Example with tuning + swatch output:

```bash
topcolor /absolute/path/to/image.jpg \
  --top 12 \
  --min-percent 0.3 \
  --merge-delta-e 10 \
  --swatch /absolute/path/to/palette.png
```

JSON output:

```bash
topcolor /absolute/path/to/image.jpg --json
```

By default each run also writes artifacts under:
- `./outputs/<image-stem>/raw_colors.json` (pre-family detailed clusters)
- `./outputs/<image-stem>/colors.json` (merged color families)
- `./outputs/<image-stem>/semantic.json`
- `./outputs/<image-stem>/swatch.png`
- `./outputs/<image-stem>/coverage_bar.png`

Custom output directory:

```bash
topcolor /absolute/path/to/image.jpg --output-dir /absolute/path/to/outputs
```

Disable visualization files:

```bash
topcolor /absolute/path/to/image.jpg --no-viz
```

JPEG XL (`.jxl`) note:
- If Pillow cannot decode `.jxl` directly, `topcolor` will try `ffmpeg` automatically.
- Install with: `brew install ffmpeg`

## Tuning tips

- `--merge-delta-e` (default `12.0`):
  - lower -> split similar shades more aggressively
  - higher -> merge shades into broader color families
- `--shade-merge-delta-e` (default `merge-delta-e + 10`):
  - merges shade variants only when they are spatially adjacent in the image
  - helps collapse duplicates like texture/highlight shades without merging far-apart regions
- `--min-percent` (default `0.5`):
  - lower -> keep minor accents
  - higher -> suppress small artifacts/noise
- `--quantize-colors` (default `128`):
  - higher -> more detail before merging (slower)
  - lower -> stronger simplification

## CLI options

```text
topcolor IMAGE [--top N] [--min-percent P] [--merge-delta-e D]
               [--shade-merge-delta-e S]
               [--quantize-colors Q] [--max-pixels M]
               [--json] [--swatch OUTPUT.png]
               [--output-dir DIR] [--no-viz]
```
