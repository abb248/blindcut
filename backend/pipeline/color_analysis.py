"""Poster photometry & dominant color extraction using Pillow + NumPy."""

from __future__ import annotations

import colorsys
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02x}{g:02x}{b:02x}"


def analyze_image_bytes(raw: bytes, num_colors: int = 4) -> dict[str, Any]:
    """Extract dominant hex palette plus normalized brightness, warmth, and saturation."""
    with Image.open(BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        small = rgb.resize((64, 96), Image.Resampling.BILINEAR)

        arr = np.asarray(small, dtype=np.float32) / 255.0
        # Perceptual luminance (Rec. 709)
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        brightness = float(np.clip(np.mean(luma), 0.0, 1.0))

        # Warmth: red+yellow vs blue balance in [-1, 1]
        warm_channel = (arr[:, :, 0] + 0.35 * arr[:, :, 1]) - (1.35 * arr[:, :, 2])
        warmth = float(np.clip(np.mean(warm_channel), -1.0, 1.0))

        # Saturation via HSV max-min / max
        cmax = np.max(arr, axis=2)
        cmin = np.min(arr, axis=2)
        delta = cmax - cmin
        sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
        saturation = float(np.clip(np.mean(sat), 0.0, 1.0))

        quantized = small.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette() or []
        counts = sorted(quantized.getcolors() or [], key=lambda x: x[0], reverse=True)

        dominant_hex: list[str] = []
        for _count, idx in counts[:num_colors]:
            base = idx * 3
            if base + 2 < len(palette):
                r, g, b = palette[base], palette[base + 1], palette[base + 2]
                dominant_hex.append(_rgb_to_hex(r, g, b))

        # Classify simple human-readable lighting cue for semantic document + XAI
        if brightness < 0.32:
            tone = "dark noir shadowy"
        elif brightness > 0.62:
            tone = "bright airy sunlit"
        else:
            tone = "balanced atmospheric"

        if warmth > 0.15:
            temp = "warm amber golden"
        elif warmth < -0.12:
            temp = "cold blue cyan"
        else:
            temp = "neutral muted"

        # Accent hue summary for UI/XAI
        h_vals = []
        for hx in dominant_hex:
            r, g, b = int(hx[1:3], 16) / 255.0, int(hx[3:5], 16) / 255.0, int(hx[5:7], 16) / 255.0
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            if s > 0.2 and v > 0.15:
                h_vals.append(round(h * 360))

        return {
            "dominant_hex": dominant_hex,
            "brightness": round(brightness, 3),
            "warmth": round(warmth, 3),
            "saturation": round(saturation, 3),
            "lighting_cue": f"{tone}, {temp}",
            "accent_hues": h_vals,
        }
