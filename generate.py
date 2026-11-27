"""Generate the 1024x1024 editorial world-news cover for Friday, 27 November 2026."""

from __future__ import annotations

import math
from pathlib import Path

import cairo
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
FONTS_DIR = ASSETS / "fonts"
OUT_PATH = ROOT / "entry.png"

S = 2  # 2x supersampling (2048x2048 -> 1024x1024)
SIZE = 1024 * S

# Full floating Afro-Eurasia & Indo-Pacific crossroads globe
GLOBE_CX = 512.0
GLOBE_CY = 542.0
GLOBE_R = 368.0
LON0_DEG = 60.0
LAT0_DEG = 18.0

# Palette: midnight cosmos, cool cyan/teal corridors vs warm amber/crimson friction
COSMOS_TOP = (4, 9, 22)
COSMOS_BOT = (7, 15, 34)
OCEAN_DEEP = np.array([5.0, 15.0, 36.0], dtype=np.float32)
OCEAN_LIT = np.array([15.0, 48.0, 92.0], dtype=np.float32)
LAND_NIGHT = np.array([16.0, 28.0, 48.0], dtype=np.float32)
LAND_DAY = np.array([36.0, 58.0, 88.0], dtype=np.float32)

AMBER = (245, 158, 11)
ORANGE = (251, 146, 60)
CRIMSON = (239, 68, 68)
TEAL = (20, 184, 166)
CYAN = (34, 211, 238)
ICE_BLUE = (96, 165, 250)
IVORY = (248, 250, 252)
SLATE_TEXT = (203, 213, 225)


def project_lonlat(lon_deg: float, lat_deg: float) -> tuple[float, float, float]:
    """Forward orthographic spherical projection onto 1024-space canvas."""
    lon = math.radians(lon_deg - LON0_DEG)
    lat = math.radians(lat_deg)
    lat0 = math.radians(LAT0_DEG)
    cos_lat = math.cos(lat)
    sin_lat = math.sin(lat)
    cos_lat0 = math.cos(lat0)
    sin_lat0 = math.sin(lat0)

    x_s = cos_lat * math.sin(lon)
    y_s = -(cos_lat0 * sin_lat - sin_lat0 * cos_lat * math.cos(lon))
    z_s = sin_lat0 * sin_lat + cos_lat0 * cos_lat * math.cos(lon)
    return GLOBE_CX + GLOBE_R * x_s, GLOBE_CY + GLOBE_R * y_s, z_s


def inverse_project_globe(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray, in_globe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse orthographic projection from normalized sphere coords to (lon_deg, lat_deg)."""
    lon0 = math.radians(LON0_DEG)
    lat0 = math.radians(LAT0_DEG)
    cos_l0 = math.cos(lat0)
    sin_l0 = math.sin(lat0)

    y_up = -ny
    rho = np.sqrt(nx * nx + y_up * y_up)
    c = np.arcsin(np.clip(rho, 0.0, 1.0))
    sin_c = np.sin(c)
    cos_c = nz

    safe_rho = np.where(rho > 1e-6, rho, 1.0)
    lat = np.where(
        in_globe,
        np.arcsin(np.clip(cos_c * sin_l0 + (y_up * sin_c * cos_l0) / safe_rho, -1.0, 1.0)),
        0.0,
    )
    lon = np.where(
        in_globe,
        lon0 + np.arctan2(nx * sin_c, safe_rho * cos_l0 * cos_c - y_up * sin_l0 * sin_c),
        0.0,
    )
    lon_deg = (np.degrees(lon) + 180.0) % 360.0 - 180.0
    lat_deg = np.degrees(lat)
    return lon_deg, lat_deg


def sample_equirectangular(tex: np.ndarray, lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Bilinearly sample an equirectangular (H, W) texture at (lon_deg, lat_deg)."""
    h, w = tex.shape
    u = ((lon_deg + 180.0) / 360.0) * (w - 1)
    v = ((90.0 - lat_deg) / 180.0) * (h - 1)
    return map_coordinates(tex, [v, u], order=1, mode="nearest")


def render_base_globe() -> np.ndarray:
    """Render deep cosmos, stars, Rayleigh rim, and Afro-Eurasia / Indo-Pacific 3D Earth."""
    rng = np.random.default_rng(20261127)

    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    dx = xx - GLOBE_CX * S
    dy = yy - GLOBE_CY * S
    r_px = np.sqrt(dx * dx + dy * dy)
    r_max = GLOBE_R * S
    in_globe = r_px <= r_max

    # 1. Deep cosmos gradient + subtle equatorial cosmic haze
    v_frac = yy / float(SIZE - 1)
    canvas = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    for c in range(3):
        canvas[:, :, c] = COSMOS_TOP[c] * (1.0 - v_frac) + COSMOS_BOT[c] * v_frac

    neb = np.exp(-((yy - 0.50 * SIZE - 0.12 * (xx - 0.5 * SIZE)) ** 2) / (2.0 * (220.0 * S) ** 2))
    canvas[:, :, 0] += neb * 4.0
    canvas[:, :, 1] += neb * 14.0
    canvas[:, :, 2] += neb * 26.0

    # Deterministic stars outside the globe
    n_stars = 460
    sx = rng.integers(0, SIZE, size=n_stars)
    sy = rng.integers(int(0.11 * SIZE), int(0.93 * SIZE), size=n_stars)
    sb = rng.uniform(0.22, 1.0, size=n_stars) ** 1.9
    sr = rng.choice([0, 1, 2], size=n_stars, p=[0.74, 0.20, 0.06])
    for i in range(n_stars):
        x0, y0 = int(sx[i]), int(sy[i])
        if math.hypot(x0 - GLOBE_CX * S, y0 - GLOBE_CY * S) <= r_max + 14 * S:
            continue
        bright = 200.0 * float(sb[i])
        tint = np.array([bright * 0.84, bright * 0.94, bright * 1.06], dtype=np.float32)
        if i % 5 == 0:
            tint = np.array([bright * 1.05, bright * 0.94, bright * 0.78], dtype=np.float32)
        rad = int(sr[i])
        y_lo, y_hi = max(0, y0 - rad), min(SIZE, y0 + rad + 1)
        x_lo, x_hi = max(0, x0 - rad), min(SIZE, x0 + rad + 1)
        for py in range(y_lo, y_hi):
            for px in range(x_lo, x_hi):
                fall = math.exp(-((px - x0) ** 2 + (py - y0) ** 2) / max(0.55, rad * 0.8))
                canvas[py, px] += tint * fall

    # 2. Outer Rayleigh atmospheric halo
    dist_out = np.maximum(0.0, r_px - r_max)
    atmo_outer = np.exp(-dist_out / (22.0 * S)) * (~in_globe)
    atmo_tight = np.exp(-dist_out / (4.2 * S)) * (~in_globe)
    sun_bias = np.clip(0.55 + 0.50 * ((dx / (r_max + 1.0)) * 0.62 - (dy / (r_max + 1.0)) * 0.55), 0.24, 1.32)

    canvas[:, :, 0] += (atmo_outer * 12.0 + atmo_tight * 78.0) * sun_bias
    canvas[:, :, 1] += (atmo_outer * 72.0 + atmo_tight * 186.0) * sun_bias
    canvas[:, :, 2] += (atmo_outer * 168.0 + atmo_tight * 244.0) * sun_bias

    # 3. Spherical geometry + Natural Earth 50m textures
    nx = np.where(in_globe, dx / r_max, 0.0)
    ny = np.where(in_globe, dy / r_max, 0.0)
    nz = np.where(in_globe, np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny)), 0.0)

    lon_deg, lat_deg = inverse_project_globe(nx, ny, nz, in_globe)

    land_tex = np.asarray(Image.open(ASSETS / "earth_land_50m.png"), dtype=np.float32) / 255.0
    bord_tex = np.asarray(Image.open(ASSETS / "earth_borders_50m.png"), dtype=np.float32) / 255.0

    land = np.where(in_globe, sample_equirectangular(land_tex, lon_deg, lat_deg), 0.0)
    borders = np.where(in_globe, sample_equirectangular(bord_tex, lon_deg, lat_deg), 0.0)

    # Lighting from upper-east (illuminates Indo-Pacific/Asia dawn, keeps Sahel/West in twilight)
    lx, ly, lz = 0.58, -0.38, 0.72
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    terminator = np.clip((ndotl - 0.10) / 0.74, 0.0, 1.0)
    fresnel = np.where(in_globe, (1.0 - nz) ** 3.0, 0.0)

    relief = (
        0.5
        + 0.25 * np.sin(lon_deg * 0.24 + lat_deg * 0.18) * np.cos(lon_deg * 0.15 - lat_deg * 0.26)
        + 0.25 * np.sin(lon_deg * 0.48 - lat_deg * 0.42)
    )
    land_blur = gaussian_filter(land, sigma=1.3 * S)
    coast_rim = np.clip(land_blur * (1.0 - land) * 1.95, 0.0, 1.0)
    inland_depth = gaussian_filter(land, sigma=6.5 * S) * land

    ocean_col = OCEAN_DEEP[None, None, :] + (OCEAN_LIT - OCEAN_DEEP)[None, None, :] * (terminator[:, :, None] ** 1.18)
    ocean_col += relief[:, :, None] * 2.2
    hx, hy, hz = 0.36, -0.28, 0.89
    spec = (np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0) ** 24.0) * np.clip(1.0 - yy / (0.85 * SIZE), 0.0, 1.0)
    ocean_col += spec[:, :, None] * np.array([20.0, 56.0, 90.0], dtype=np.float32) * (1.0 - land[:, :, None])

    land_col = LAND_NIGHT[None, None, :] + (LAND_DAY - LAND_NIGHT)[None, None, :] * (terminator[:, :, None] ** 1.05)
    land_col += inland_depth[:, :, None] * np.array([7.0, 11.0, 15.0], dtype=np.float32)
    land_col += (relief[:, :, None] - 0.5) * 5.0

    globe_rgb = ocean_col * (1.0 - land[:, :, None]) + land_col * land[:, :, None]
    globe_rgb += coast_rim[:, :, None] * np.array([26.0, 82.0, 128.0], dtype=np.float32)
    globe_rgb += (borders * land)[:, :, None] * np.array([22.0, 40.0, 62.0], dtype=np.float32) * 0.55
    globe_rgb += fresnel[:, :, None] * np.array([24.0, 102.0, 192.0], dtype=np.float32) * sun_bias[:, :, None]

    # 4. Real Natural Earth 50m city lights
    cities = np.load(ASSETS / "earth_cities.npz")["cities"]
    light_layer = np.zeros((SIZE, SIZE), dtype=np.float32)
    for clon, clat, pop in cities:
        px, py, pz = project_lonlat(float(clon), float(clat))
        if pz <= 0.08:
            continue
        strength = min(1.3, max(0.16, math.log10(max(pop, 1e4)) - 3.9))
        ox = int(px * S)
        oy = int(py * S)
        if 2 <= ox < SIZE - 2 and 2 <= oy < SIZE - 2:
            light_layer[oy - 1 : oy + 1, ox - 1 : ox + 1] += strength
        if pop >= 1_500_000:
            for _ in range(4):
                jx = int((px + rng.normal(0, 2.8)) * S)
                jy = int((py + rng.normal(0, 2.4)) * S)
                if 2 <= jx < SIZE - 2 and 2 <= jy < SIZE - 2:
                    light_layer[jy, jx] += strength * 0.45

    light_soft = gaussian_filter(light_layer, sigma=1.25 * S)
    globe_rgb[:, :, 0] += light_soft * 76.0
    globe_rgb[:, :, 1] += light_soft * 54.0
    globe_rgb[:, :, 2] += light_soft * 20.0

    canvas[in_globe] = globe_rgb[in_globe]
    return np.clip(canvas, 0.0, 255.0)


def cairo_surface_to_rgba(surf: cairo.ImageSurface) -> np.ndarray:
    raw = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape(SIZE, SIZE, 4)
    rgba = np.empty((SIZE, SIZE, 4), dtype=np.float32)
    rgba[:, :, 0] = raw[:, :, 2]
    rgba[:, :, 1] = raw[:, :, 1]
    rgba[:, :, 2] = raw[:, :, 0]
    rgba[:, :, 3] = raw[:, :, 3]
    alpha = rgba[:, :, 3:4] / 255.0
    mask = alpha > 1e-4
    rgba[:, :, :3] = np.where(mask, np.minimum(255.0, rgba[:, :, :3] / np.maximum(alpha, 1e-4)), 0.0)
    return rgba


def draw_great_arc(
    ctx: cairo.Context,
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    lift_px: float,
    color: tuple[float, float, float, float],
    width: float,
    dashed: bool = False,
    steps: int = 38,
) -> None:
    """Draw a smooth elevated geodesic arc between two world coordinates."""
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        lon = lon0 + (lon1 - lon0) * t
        lat = lat0 + (lat1 - lat0) * t
        px, py, pz = project_lonlat(lon, lat)
        if pz < -0.05:
            continue
        arch = math.sin(math.pi * t) * lift_px
        pts.append((px * S, (py - arch) * S))
    if len(pts) < 2:
        return
    ctx.save()
    ctx.set_source_rgba(*color)
    ctx.set_line_width(width * S)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([8.0 * S, 6.0 * S])
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.stroke()
    ctx.restore()


def draw_ai_chip_and_servers(ctx: cairo.Context, cx: float, cy: float) -> None:
    """Crisp neutral AI semiconductor die + paused server rack motif (NO brand logos)."""
    ctx.save()
    ctx.translate(cx * S, cy * S)
    sc = 0.88 * S

    # Subtle cyan-amber digital circuit halo
    halo = cairo.RadialGradient(0, 0, 8 * sc, 0, 0, 74 * sc)
    halo.add_color_stop_rgba(0.0, 0.08, 0.58, 0.72, 0.34)
    halo.add_color_stop_rgba(1.0, 0.04, 0.12, 0.24, 0.0)
    ctx.set_source(halo)
    ctx.arc(0, 0, 74 * sc, 0, 2 * math.pi)
    ctx.fill()

    # Left: Neutral silicon processor die with pins & gold/cyan traces
    dx, dy = -34.0, 0.0
    ctx.save()
    ctx.translate(dx * sc, dy * sc)
    # IC pins
    ctx.set_source_rgba(0.85, 0.70, 0.32, 0.90)
    ctx.set_line_width(1.6 * sc)
    for k in range(-3, 4):
        off = k * 5.2 * sc
        ctx.move_to(-24 * sc, off)
        ctx.line_to(-18 * sc, off)
        ctx.move_to(18 * sc, off)
        ctx.line_to(24 * sc, off)
        ctx.move_to(off, -24 * sc)
        ctx.line_to(off, -18 * sc)
        ctx.move_to(off, 18 * sc)
        ctx.line_to(off, 24 * sc)
    ctx.stroke()

    # Substrate & silicon die
    ctx.set_source_rgba(0.10, 0.17, 0.28, 0.98)
    ctx.rectangle(-18 * sc, -18 * sc, 36 * sc, 36 * sc)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.22, 0.82, 0.93, 0.85)
    ctx.set_line_width(1.4 * sc)
    ctx.stroke()

    # Inner silicon core & micro-grid
    ctx.set_source_rgba(0.18, 0.45, 0.66, 0.92)
    ctx.rectangle(-10 * sc, -10 * sc, 20 * sc, 20 * sc)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.96, 0.68, 0.18, 0.92)
    ctx.set_line_width(1.0 * sc)
    ctx.stroke()
    ctx.set_source_rgba(0.55, 0.92, 1.0, 0.65)
    ctx.set_line_width(0.8 * sc)
    for g in [-5, 0, 5]:
        ctx.move_to(-8 * sc, g * sc)
        ctx.line_to(8 * sc, g * sc)
        ctx.move_to(g * sc, -8 * sc)
        ctx.line_to(g * sc, 8 * sc)
    ctx.stroke()
    ctx.restore()

    # Right: Paused AI server rack silhouette with amber pause badge
    rx, ry = 32.0, 0.0
    ctx.save()
    ctx.translate(rx * sc, ry * sc)
    ctx.set_source_rgba(0.18, 0.25, 0.36, 0.98)
    ctx.rectangle(-17 * sc, -27 * sc, 34 * sc, 54 * sc)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.58, 0.70, 0.84, 0.82)
    ctx.set_line_width(1.3 * sc)
    ctx.stroke()

    # Server blade bays
    for row in range(5):
        by = (-22 + row * 9.5) * sc
        ctx.set_source_rgba(0.08, 0.13, 0.22, 0.95)
        ctx.rectangle(-13 * sc, by, 26 * sc, 6.5 * sc)
        ctx.fill()
        ctx.set_source_rgba(0.96, 0.62, 0.04, 0.88)
        ctx.arc(9 * sc, by + 3.2 * sc, 1.5 * sc, 0, 2 * math.pi)
        ctx.fill()

    # Crisp pause medallion overlapping top-right corner of rack
    ctx.set_source_rgba(0.96, 0.62, 0.04, 0.98)
    ctx.arc(14 * sc, -22 * sc, 10.5 * sc, 0, 2 * math.pi)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.05, 0.09, 0.16, 0.98)
    ctx.set_line_width(1.4 * sc)
    ctx.stroke()
    # Two vertical pause bars
    ctx.set_source_rgba(0.05, 0.09, 0.16, 0.98)
    ctx.rectangle(10.5 * sc, -26.5 * sc, 2.6 * sc, 9.0 * sc)
    ctx.rectangle(14.9 * sc, -26.5 * sc, 2.6 * sc, 9.0 * sc)
    ctx.fill()
    ctx.restore()

    # Link trace connecting die and server rack
    ctx.set_source_rgba(0.96, 0.62, 0.04, 0.85)
    ctx.set_line_width(1.8 * sc)
    ctx.set_dash([3.5 * sc, 3.0 * sc])
    ctx.move_to(-8 * sc, 0)
    ctx.line_to(13 * sc, 0)
    ctx.stroke()
    ctx.set_dash([])
    ctx.restore()


def draw_tariff_barrier(ctx: cairo.Context, x: float, y: float, angle_deg: float = 0.0) -> None:
    """Draw sharp amber/red tariff barrier chevrons along Pacific/China trade arc."""
    ctx.save()
    ctx.translate(x * S, y * S)
    ctx.rotate(math.radians(angle_deg))
    for i, col in enumerate([(0.96, 0.62, 0.04, 0.98), (0.94, 0.27, 0.27, 0.98)]):
        ox = (i - 0.5) * 9 * S
        ctx.set_source_rgba(*col)
        ctx.set_line_width(2.8 * S)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(ox - 4.5 * S, -9 * S)
        ctx.line_to(ox + 3.5 * S, 0)
        ctx.line_to(ox - 4.5 * S, 9 * S)
        ctx.stroke()
    ctx.restore()


def draw_gaza_flood_tents(ctx: cairo.Context, cx: float, cy: float) -> None:
    """Restrained winter storm clouds, rain streaks, and flooded tent silhouettes."""
    ctx.save()
    ctx.translate(cx * S, cy * S)
    sc = 0.72 * S

    # Storm cloud bank
    ctx.set_source_rgba(0.16, 0.24, 0.36, 0.90)
    for ox, oy, rad in [(-14, -18, 10), (-2, -21, 13), (12, -18, 10)]:
        ctx.arc(ox * sc, oy * sc, rad * sc, 0, 2 * math.pi)
    ctx.fill()

    # Slanted winter rain streaks
    ctx.set_source_rgba(0.56, 0.78, 0.96, 0.68)
    ctx.set_line_width(1.1 * sc)
    for rx in [-16, -6, 4, 14]:
        ctx.move_to(rx * sc, -8 * sc)
        ctx.line_to((rx - 4) * sc, 4 * sc)
    ctx.stroke()

    # Rising floodwater band
    ctx.set_source_rgba(0.18, 0.56, 0.82, 0.62)
    ctx.rectangle(-28 * sc, 13 * sc, 56 * sc, 6 * sc)
    ctx.fill()

    # Two displacement tent silhouettes
    for tx, tw, th in [(-12, 20, 14), (11, 18, 12)]:
        ctx.set_source_rgba(0.68, 0.76, 0.86, 0.94)
        ctx.move_to((tx - tw * 0.5) * sc, 14 * sc)
        ctx.line_to(tx * sc, (14 - th) * sc)
        ctx.line_to((tx + tw * 0.5) * sc, 14 * sc)
        ctx.close_path()
        ctx.fill_preserve()
        ctx.set_source_rgba(0.96, 0.62, 0.04, 0.80)
        ctx.set_line_width(1.0 * sc)
        ctx.stroke()

    ctx.restore()


def draw_kuwait_radar(ctx: cairo.Context, cx: float, cy: float) -> None:
    """Military air-defense radar dish silhouette with amber/crimson strike pulse."""
    ctx.save()
    ctx.translate(cx * S, cy * S)
    sc = 0.76 * S

    # Alert strike rings
    for rad, al in [(18, 0.85), (27, 0.45)]:
        ctx.set_source_rgba(0.94, 0.27, 0.27, al)
        ctx.set_line_width(1.5 * sc)
        ctx.arc(0, -4 * sc, rad * sc, math.radians(-155), math.radians(15))
        ctx.stroke()

    # Radar pedestal & dish
    ctx.set_source_rgba(0.55, 0.65, 0.78, 0.96)
    ctx.move_to(-10 * sc, 16 * sc)
    ctx.line_to(-4 * sc, 2 * sc)
    ctx.line_to(4 * sc, 2 * sc)
    ctx.line_to(10 * sc, 16 * sc)
    ctx.close_path()
    ctx.fill()

    ctx.set_source_rgba(0.78, 0.86, 0.95, 0.98)
    ctx.arc(0, -4 * sc, 12 * sc, math.radians(-145), math.radians(25))
    ctx.stroke()
    ctx.set_line_width(2.4 * sc)
    ctx.move_to(0, 2 * sc)
    ctx.line_to(8 * sc, -10 * sc)
    ctx.stroke()

    # Strike spark
    ctx.set_source_rgba(0.98, 0.68, 0.14, 0.98)
    ctx.arc(8 * sc, -10 * sc, 3.2 * sc, 0, 2 * math.pi)
    ctx.fill()

    ctx.restore()


def draw_sahel_beacon(ctx: cairo.Context, cx: float, cy: float) -> None:
    """Arid Sahel border contour & incident marker at Sanam (Niger-Mali frontier)."""
    ctx.save()
    ctx.translate(cx * S, cy * S)
    sc = 0.82 * S

    # Concentric alert ring
    for rad, al in [(14, 0.75), (24, 0.38)]:
        ctx.set_source_rgba(0.98, 0.56, 0.20, al)
        ctx.set_line_width(1.5 * sc)
        ctx.arc(0, 0, rad * sc, 0, 2 * math.pi)
        ctx.stroke()

    # Shield/post contour
    ctx.set_source_rgba(0.98, 0.62, 0.22, 0.96)
    ctx.move_to(0, -9 * sc)
    ctx.line_to(8 * sc, 0)
    ctx.line_to(0, 9 * sc)
    ctx.line_to(-8 * sc, 0)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_dprk_nuclear_node(ctx: cairo.Context, cx: float, cy: float) -> None:
    """Subtle crimson tactical nuclear alert pulse on the Korean Peninsula."""
    ctx.save()
    ctx.translate(cx * S, cy * S)
    sc = 0.80 * S

    for rad, al in [(13, 0.85), (22, 0.45)]:
        ctx.set_source_rgba(0.94, 0.27, 0.27, al)
        ctx.set_line_width(1.5 * sc)
        ctx.arc(0, 0, rad * sc, 0, 2 * math.pi)
        ctx.stroke()

    # Minimalist atomic/trefoil indicator
    ctx.set_source_rgba(0.98, 0.35, 0.35, 0.98)
    ctx.arc(0, 0, 3.2 * sc, 0, 2 * math.pi)
    ctx.fill()
    for ang in [30, 150, 270]:
        a0 = math.radians(ang - 24)
        a1 = math.radians(ang + 24)
        ctx.move_to(4.5 * math.cos(a0) * sc, 4.5 * math.sin(a0) * sc)
        ctx.arc(0, 0, 9.5 * sc, a0, a1)
        ctx.line_to(4.5 * math.cos(a1) * sc, 4.5 * math.sin(a1) * sc)
        ctx.close_path()
        ctx.fill()
    ctx.restore()


def composite_rgba(base: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    a = overlay_rgba[:, :, 3:4] / 255.0
    return base * (1.0 - a) + overlay_rgba[:, :, :3] * a


def load_font(filename: str, size_pt: int, axes: list[float] | None = None) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(FONTS_DIR / filename), size_pt * S)
    if axes is not None:
        font.set_variation_by_axes(axes)
    return font


def draw_leader_pin(
    ctx: cairo.Context,
    start: tuple[float, float],
    elbow: tuple[float, float],
    target: tuple[float, float],
    color: tuple[int, int, int],
) -> None:
    """Draw a crisp editorial leader pin from a plaque to a geographic hotspot."""
    r, g, b = color[0] / 255.0, color[1] / 255.0, color[2] / 255.0
    ctx.save()
    ctx.set_source_rgba(r, g, b, 0.88)
    ctx.set_line_width(1.6 * S)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.move_to(start[0] * S, start[1] * S)
    ctx.line_to(elbow[0] * S, elbow[1] * S)
    ctx.line_to(target[0] * S, target[1] * S)
    ctx.stroke()

    ctx.set_source_rgba(r, g, b, 0.36)
    ctx.arc(target[0] * S, target[1] * S, 6.0 * S, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgba(r, g, b, 1.0)
    ctx.arc(target[0] * S, target[1] * S, 2.8 * S, 0, 2 * math.pi)
    ctx.fill()
    ctx.restore()


def draw_editorial_callout(
    img: Image.Image,
    x: int,
    y: int,
    min_w: int,
    accent: tuple[int, int, int],
    tag: str,
    title: str,
    detail: str,
    f_tag: ImageFont.FreeTypeFont,
    f_title: ImageFont.FreeTypeFont,
    f_detail: ImageFont.FreeTypeFont,
    align_right_to: int | None = None,
) -> tuple[int, int, int, int]:
    """Draw a sleek editorial plaque; optionally right-align to align_right_to."""
    d_tmp = ImageDraw.Draw(img)
    pad_x = 12 * S
    pad_right = 13 * S
    pad_y = 8 * S

    max_tw = max(
        d_tmp.textbbox((0, 0), tag, font=f_tag)[2],
        d_tmp.textbbox((0, 0), title, font=f_title)[2],
        d_tmp.textbbox((0, 0), detail, font=f_detail)[2],
    )
    pw = max(min_w * S, pad_x + max_tw + pad_right)
    if align_right_to is not None:
        px = align_right_to * S - pw
    else:
        px = x * S
    py = y * S

    h_tag = 13 * S
    h_title = 20 * S
    h_detail = 16 * S
    ph = pad_y * 2 + h_tag + 3 * S + h_title + 3 * S + h_detail

    scrim = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    sd.rounded_rectangle([px, py, px + pw, py + ph], radius=7 * S, fill=(5, 10, 22, 224))
    sd.rounded_rectangle([px, py, px + pw, py + ph], radius=7 * S, outline=(148, 163, 184, 52), width=S)
    sd.rounded_rectangle([px, py + 5 * S, px + 4 * S, py + ph - 5 * S], radius=2 * S, fill=(*accent, 250))
    img.alpha_composite(scrim)

    d = ImageDraw.Draw(img)
    tx = px + pad_x
    ty = py + pad_y
    d.text((tx, ty), tag, font=f_tag, fill=(*accent, 255))
    ty += h_tag + 3 * S
    d.text((tx, ty), title, font=f_title, fill=(*IVORY, 255))
    ty += h_title + 3 * S
    d.text((tx, ty), detail, font=f_detail, fill=(*SLATE_TEXT, 245))
    return px // S, py // S, pw // S, ph // S


def render_poster() -> Image.Image:
    base = render_base_globe()

    # Exact projected geographic coordinates on the 60°E, 18°N globe
    niger_x, niger_y, _ = project_lonlat(2.5, 15.3)      # Sanam, Niger-Mali border
    eu_x, eu_y, _ = project_lonlat(4.3, 50.8)           # Brussels / EU
    moscow_x, moscow_y, _ = project_lonlat(37.6, 55.7)  # Eastern Europe / Russia
    gaza_x, gaza_y, _ = project_lonlat(34.4, 31.5)      # Gaza
    kuwait_x, kuwait_y, _ = project_lonlat(47.9, 29.3)  # Kuwait
    china_x, china_y, _ = project_lonlat(116.4, 39.9)   # China
    dprk_x, dprk_y, _ = project_lonlat(125.7, 39.0)     # Pyongyang
    thai_x, thai_y, _ = project_lonlat(100.5, 13.7)     # Thailand
    sg_x, sg_y, _ = project_lonlat(103.8, 1.3)          # Singapore / Malaysia
    indo_x, indo_y, _ = project_lonlat(108.0, -5.0)     # Indonesia

    vec_surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, SIZE, SIZE)
    ctx = cairo.Context(vec_surf)
    ctx.set_source_rgba(0, 0, 0, 0)
    ctx.set_operator(cairo.OPERATOR_SOURCE)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)

    # Subtle graticule clipped to Earth sphere
    ctx.save()
    ctx.arc(GLOBE_CX * S, GLOBE_CY * S, GLOBE_R * S, 0, 2 * math.pi)
    ctx.clip()
    ctx.set_source_rgba(0.55, 0.80, 0.98, 0.08)
    ctx.set_line_width(0.8 * S)
    for lat in range(-30, 76, 15):
        pts = [project_lonlat(lon, float(lat)) for lon in range(-35, 160, 4)]
        vis = [(px * S, py * S) for px, py, pz in pts if pz > 0.02]
        if len(vis) >= 2:
            ctx.move_to(*vis[0])
            for p in vis[1:]:
                ctx.line_to(*p)
            ctx.stroke()
    for lon in range(-30, 155, 15):
        pts = [project_lonlat(float(lon), lat) for lat in range(-45, 82, 4)]
        vis = [(px * S, py * S) for px, py, pz in pts if pz > 0.02]
        if len(vis) >= 2:
            ctx.move_to(*vis[0])
            for p in vis[1:]:
                ctx.line_to(*p)
            ctx.stroke()
    ctx.restore()

    # CORE CROSSROADS GEOPOLITICAL CORRIDORS:
    # 1. Cool Teal/Cyan Open Supply-Chain Corridor: EU -> Suez/Indian Ocean -> Indonesia (IEU-CEPA Critical Minerals)
    # Routed south of Gaza & Kuwait via Mediterranean/Red Sea/Arabian Sea so Middle East icons stay unobstructed
    draw_great_arc(ctx, 4.3, 50.8, 32.5, 25.0, -14.0, (0.08, 0.82, 0.80, 0.86), 2.5, dashed=False)
    draw_great_arc(ctx, 32.5, 25.0, 108.0, -5.0, -24.0, (0.08, 0.82, 0.80, 0.86), 2.5, dashed=False)
    draw_great_arc(ctx, 4.3, 50.8, 32.5, 25.0, -14.0, (0.65, 0.96, 0.98, 0.42), 5.0, dashed=False)
    draw_great_arc(ctx, 32.5, 25.0, 108.0, -5.0, -24.0, (0.65, 0.96, 0.98, 0.42), 5.0, dashed=False)

    # 2. Warm Amber/Red Tariff & AI Tech Restriction Arc: China -> ASEAN -> Pacific rim
    draw_great_arc(ctx, 116.4, 39.9, 103.8, 1.3, 16.0, (0.96, 0.62, 0.04, 0.88), 2.3, dashed=True)
    draw_great_arc(ctx, 138.0, 34.0, 116.4, 39.9, 26.0, (0.96, 0.62, 0.04, 0.82), 2.4, dashed=False)
    draw_great_arc(ctx, 100.5, 13.7, 108.0, -5.0, 10.0, (0.96, 0.62, 0.04, 0.78), 2.0, dashed=True)
    draw_tariff_barrier(ctx, 816, 364, 152)
    draw_tariff_barrier(ctx, 767, 413, 82)

    # 3. Subordinate Atlantic/Europe Diplomatic Arc: Washington/NATO -> Eastern Europe
    draw_great_arc(ctx, -18.0, 48.0, 37.6, 55.7, 18.0, (0.38, 0.65, 0.98, 0.72), 1.9, dashed=True)

    # Geographically anchored editorial vignettes
    draw_sahel_beacon(ctx, niger_x, niger_y)
    draw_gaza_flood_tents(ctx, gaza_x - 10, gaza_y - 18)
    draw_kuwait_radar(ctx, kuwait_x + 12, kuwait_y + 4)
    draw_dprk_nuclear_node(ctx, dprk_x, dprk_y)

    # Hero Tech Motif: AI Semiconductor Die & Paused Server Rack anchored near ASEAN/Indonesia
    chip_cx, chip_cy = 874.0, 610.0
    draw_ai_chip_and_servers(ctx, chip_cx, chip_cy)

    # Leader pins connecting plaques directly to geographic hotspots (clean, zero plaque crossings)
    # Left 4 plaques
    draw_leader_pin(ctx, (270, 200), (355, 240), (moscow_x, moscow_y), ICE_BLUE)          # Trump-Putin -> East Europe
    draw_leader_pin(ctx, (224, 408), (224, 468), (niger_x, niger_y), ORANGE)              # Niger-Mali -> Sanam
    draw_leader_pin(ctx, (288, 608), (336, 535), (gaza_x - 6, gaza_y - 6), AMBER)         # Gaza -> Gaza coast
    draw_leader_pin(ctx, (286, 814), (418, 638), (kuwait_x + 10, kuwait_y + 12), CRIMSON) # Kuwait -> Kuwait radar

    # Bottom-center plaque -> directly onto teal EU-Indonesia corridor over Indian Ocean
    draw_leader_pin(ctx, (492, 814), (568, 705), (624, 630), TEAL)

    # Right 3 plaques
    draw_leader_pin(ctx, (715, 200), (748, 285), (dprk_x, dprk_y), CRIMSON)                # DPRK -> Pyongyang
    draw_leader_pin(ctx, (726, 462), (705, 434), (745, 408), AMBER)                       # US-China -> East China Sea / coast
    draw_leader_pin(ctx, (780, 814), (780, 710), (sg_x - 4, sg_y - 4), CYAN)              # ASEAN pause -> Singapore/ID/MY/TH
    # Short link from ASEAN servers motif to SG/ID cluster
    draw_leader_pin(ctx, (chip_cx - 48, chip_cy), (795, 610), (indo_x - 4, indo_y - 8), AMBER)

    vec_rgba = cairo_surface_to_rgba(vec_surf)
    composed = composite_rgba(base, vec_rgba)

    # Subtle localized volumetric bloom
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    glow_mask = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    for gx, gy, rad, col in [
        (niger_x, niger_y, 24, (251, 146, 60)),
        (kuwait_x + 12, kuwait_y, 26, (239, 68, 68)),
        (dprk_x, dprk_y, 24, (239, 68, 68)),
        (chip_cx, chip_cy, 46, (34, 211, 238)),
        (indo_x, indo_y, 32, (20, 184, 166)),
    ]:
        g = np.exp(-((xx - gx * S) ** 2 + (yy - gy * S) ** 2) / (2.0 * (rad * S) ** 2))
        for c in range(3):
            glow_mask[:, :, c] += g * col[c] * 0.22
    composed = np.clip(composed + glow_mask, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(composed, mode="RGB").convert("RGBA")

    # Typography
    f_masthead_date = load_font("Ubuntu-B.ttf", 19)
    f_masthead_title = load_font("PlayfairDisplay.ttf", 48, [850])
    f_tag = load_font("Ubuntu-B.ttf", 11)
    f_card_title = load_font("Ubuntu-B.ttf", 16)
    f_card_detail = load_font("Newsreader.ttf", 13, [520, 18])
    f_footer = load_font("Ubuntu-M.ttf", 12)

    # Top Masthead
    d = ImageDraw.Draw(img)
    d.rectangle([30 * S, 14 * S, (1024 - 30) * S, 16 * S], fill=(*TEAL, 230))
    dateline = "FRIDAY, 27 NOVEMBER 2026   •   WORLD NEWS IN ONE IMAGE"
    dbbox = d.textbbox((0, 0), dateline, font=f_masthead_date)
    dw = dbbox[2] - dbbox[0]
    d.text(((SIZE - dw) // 2, 23 * S), dateline, font=f_masthead_date, fill=(251, 191, 36, 255))

    title = "THE WORLD AT A CROSSROADS"
    tbbox = d.textbbox((0, 0), title, font=f_masthead_title)
    tw = tbbox[2] - tbbox[0]
    d.text(((SIZE - tw) // 2 + 2, 48 * S + 2), title, font=f_masthead_title, fill=(0, 0, 0, 190))
    d.text(((SIZE - tw) // 2, 48 * S), title, font=f_masthead_title, fill=(*IVORY, 255))

    d.line([(30 * S, 112 * S), ((1024 - 30) * S, 112 * S)], fill=(148, 163, 184, 95), width=S)
    d.line([(412 * S, 112 * S), (612 * S, 112 * S)], fill=(*AMBER, 225), width=2 * S)

    # 8 Clean Perimeter Plaques (Left 4, Bottom-Center 1, Right 3)
    draw_editorial_callout(
        img, 22, 134, 282, ICE_BLUE,
        "EUROPE DIPLOMACY",
        "TRUMP URGES PUTIN",
        "Calls to halt Europe aggression; no deal",
        f_tag, f_card_title, f_card_detail,
    )

    draw_editorial_callout(
        img, 22, 342, 270, ORANGE,
        "SAHEL SECURITY",
        "NIGER–MALI: 13+ KILLED",
        "Dawn raid at Sanam post; 20 wounded",
        f_tag, f_card_title, f_card_detail,
    )

    draw_editorial_callout(
        img, 22, 588, 272, AMBER,
        "GAZA HUMANITARIAN",
        "WINTER FLOODS HIT TENTS",
        "Storms flood ~70,000 displacement shelters",
        f_tag, f_card_title, f_card_detail,
    )

    draw_editorial_callout(
        img, 22, 814, 294, CRIMSON,
        "MIDDLE EAST  •  KUWAIT",
        "2 ITALIANS KILLED IN STRIKE",
        "Drone hit at military site; Iran denies role",
        f_tag, f_card_title, f_card_detail,
    )

    draw_editorial_callout(
        img, 344, 814, 290, TEAL,
        "SUPPLY-CHAIN CORRIDOR",
        "EU–INDONESIA PACT",
        "Active IEU-CEPA link for critical minerals",
        f_tag, f_card_title, f_card_detail,
    )

    draw_editorial_callout(
        img, 0, 134, 294, CRIMSON,
        "GLOBAL SECURITY  •  DPRK",
        "EXPANDS NUCLEAR ARSENAL",
        "Kim orders tactical warheads; spurns talks",
        f_tag, f_card_title, f_card_detail,
        align_right_to=1002,
    )

    draw_editorial_callout(
        img, 0, 446, 272, AMBER,
        "US–CHINA TRADE & TECH",
        "14-PARTNER TARIFFS & CURBS",
        "Proposed duties & AI chip rule; China warns",
        f_tag, f_card_title, f_card_detail,
        align_right_to=1002,
    )

    draw_editorial_callout(
        img, 0, 814, 294, CYAN,
        "ASEAN TECH IMPACT",
        "AI SERVERS PAUSED: ID·MY·SG·TH",
        "Shipments halted under US export-control rule",
        f_tag, f_card_title, f_card_detail,
        align_right_to=1002,
    )

    # Dark Scrim Footer Bar
    footer_scrim = Image.new("RGBA", img.size, (0, 0, 0, 0))
    fd = ImageDraw.Draw(footer_scrim)
    fd.rectangle([0, 952 * S, SIZE, SIZE], fill=(4, 8, 20, 242))
    fd.line([(30 * S, 952 * S), ((1024 - 30) * S, 952 * S)], fill=(148, 163, 184, 92), width=S)
    img.alpha_composite(footer_scrim)

    d = ImageDraw.Draw(img)
    d.text((30 * S, 971 * S), "27 NOVEMBER 2026  •  AFRO-EURASIA & INDO-PACIFIC CROSSROADS", font=f_footer, fill=(170, 184, 204, 240))

    key_items = [
        ("TARIFF / TECH FRICTION", AMBER),
        ("SECURITY ALERT", CRIMSON),
        ("MINERAL CORRIDOR", TEAL),
        ("DIPLOMACY", ICE_BLUE),
    ]
    kx = 994 * S
    for label, col in reversed(key_items):
        lb = d.textbbox((0, 0), label, font=f_footer)
        lw = lb[2] - lb[0]
        kx -= lw
        d.text((kx, 971 * S), label, font=f_footer, fill=(210, 220, 234, 245))
        kx -= 13 * S
        d.ellipse([kx, 974 * S, kx + 8 * S, 982 * S], fill=(*col, 255))
        kx -= 16 * S

    final = img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    return final


def main() -> None:
    poster = render_poster()
    poster.save(OUT_PATH, format="PNG", optimize=True)
    size_bytes = OUT_PATH.stat().st_size
    print(f"Wrote {OUT_PATH} ({poster.size[0]}x{poster.size[1]}, {size_bytes:,} bytes)")


if __name__ == "__main__":
    main()
