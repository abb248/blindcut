"""Poster photometry & dominant color extraction using sRGB-linearized OKLab (Pillow + NumPy)."""

from __future__ import annotations

import colorsys
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02x}{g:02x}{b:02x}"


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_rgb_to_oklab(rgb_lin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bjorn Ottosson's perceptual OKLab transform (pure NumPy, exact)."""
    r, g, b = rgb_lin[:, :, 0], rgb_lin[:, :, 1], rgb_lin[:, :, 2]
    l_c = np.cbrt(np.maximum(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b))
    m_c = np.cbrt(np.maximum(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b))
    s_c = np.cbrt(np.maximum(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))

    ok_L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    ok_a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    ok_b = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return ok_L, ok_a, ok_b


def analyze_image_bytes(raw: bytes, num_colors: int = 4) -> dict[str, Any]:
    """Extract dominant hex palette plus perceptual OKLab lightness, warmth, dark ratio, and saturation."""
    with Image.open(BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        small = rgb.resize((64, 96), Image.Resampling.BILINEAR)

        arr = np.asarray(small, dtype=np.float32) / 255.0
        rgb_lin = _srgb_to_linear(arr)
        ok_L, ok_a, ok_b = _linear_rgb_to_oklab(rgb_lin)

        oklab_L = float(np.clip(np.mean(ok_L), 0.0, 1.0))
        # Perceptual warmth: yellow-amber (+b) + warm red (+a) vs cold cyan-blue (-b)
        oklab_warmth = float(np.clip(np.mean(ok_b + 0.40 * ok_a) * 3.5, -1.0, 1.0))
        oklab_dark_ratio = float(np.clip(np.mean(ok_L < 0.28), 0.0, 1.0))

        # Keep Rec.709 brightness/saturation for UI display compatibility
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        brightness = float(np.clip(np.mean(luma), 0.0, 1.0))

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

        if oklab_L < 0.36:
            tone = "dark noir shadowy"
        elif oklab_L > 0.64:
            tone = "bright airy sunlit"
        else:
            tone = "balanced atmospheric"

        if oklab_warmth > 0.14:
            temp = "warm amber golden"
        elif oklab_warmth < -0.12:
            temp = "cold blue cyan"
        else:
            temp = "neutral muted"

        h_vals = []
        for hx in dominant_hex:
            r, g, b = int(hx[1:3], 16) / 255.0, int(hx[3:5], 16) / 255.0, int(hx[5:7], 16) / 255.0
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            if s > 0.2 and v > 0.15:
                h_vals.append(round(h * 360))

        return {
            "dominant_hex": dominant_hex,
            "brightness": round(brightness, 4),
            "warmth": round(oklab_warmth, 4),
            "saturation": round(saturation, 4),
            "oklab_L": round(oklab_L, 4),
            "oklab_warmth": round(oklab_warmth, 4),
            "oklab_dark_ratio": round(oklab_dark_ratio, 4),
            "lighting_cue": f"{tone}, {temp}",
            "accent_hues": h_vals,
        }
