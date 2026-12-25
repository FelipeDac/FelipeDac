import base64
import json
import math
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).parent
LAT, LON = -29.684, -51.132
TZ = timezone(timedelta(hours=-3))
ATTEMPTS = 5
SYNODIC = 29.530588853
NEW_MOON = datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)

DUSK = [
    (-18, "#04050d", "#0a0d20", "#1b1a38"),
    (-11, "#090822", "#1c1244", "#4a2261"),
    (-5, "#150d3a", "#5b1e6c", "#d8466f"),
    (0, "#241a58", "#a22f78", "#ff8a5c"),
    (6, "#3d4f8f", "#c98a98", "#ffc98f"),
    (16, "#3f7fba", "#93bbd6", "#f1e3cb"),
    (35, "#2f7cc0", "#74add9", "#d6e8ef"),
]
DAWN = [
    (-18, "#04050d", "#0a0d20", "#1b1a38"),
    (-11, "#070b20", "#14203f", "#2f3d63"),
    (-5, "#101c3f", "#3a4c79", "#c98f8c"),
    (0, "#27407a", "#8a93b4", "#f7c39a"),
    (6, "#3f6fae", "#a9bccf", "#fbdcb2"),
    (16, "#3f7fba", "#93bbd6", "#f1e3cb"),
    (35, "#2f7cc0", "#74add9", "#d6e8ef"),
]


def rgb(code):
    return np.array([int(code[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def sun_altitude(moment):
    utc = moment.astimezone(timezone.utc)
    days = (utc - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400
    mean = math.radians((357.529 + 0.98560028 * days) % 360)
    ecliptic = math.radians((280.459 + 0.98564736 * days + 1.915 * math.degrees(math.sin(mean)) * math.pi / 180 + 0.02 * math.sin(2 * mean)) % 360)
    tilt = math.radians(23.439)
    declination = math.asin(math.sin(tilt) * math.sin(ecliptic))
    ascension = math.atan2(math.cos(tilt) * math.sin(ecliptic), math.cos(ecliptic))
    sidereal = math.radians((280.46061837 + 360.98564736629 * days + LON) % 360)
    hour_angle = (sidereal - ascension + math.pi) % (2 * math.pi) - math.pi
    lat = math.radians(LAT)
    altitude = math.asin(math.sin(lat) * math.sin(declination) + math.cos(lat) * math.cos(declination) * math.cos(hour_angle))
    return math.degrees(altitude), hour_angle > 0


def moon_age(moment):
    return ((moment - NEW_MOON).total_seconds() / 86400) % SYNODIC


def moon_name(age):
    names = ["lua nova", "lua crescente", "quarto crescente", "lua crescente", "lua cheia", "lua minguante", "quarto minguante", "lua minguante"]
    return names[int(age / SYNODIC * 8 + 0.5) % 8]


def sky_name(code, cover):
    if code >= 95:
        return "temporal"
    if code in (45, 48):
        return "neblina"
    if 51 <= code <= 57:
        return "garoa"
    if 61 <= code <= 82:
        return "chuva"
    if cover < 25:
        return "céu limpo"
    if cover < 70:
        return "algumas nuvens"
    return "nublado"


def noise(shape, seed, scale):
    rng = np.random.default_rng(seed)
    total = np.zeros(shape, np.float32)
    weight = 1.0
    size = scale
    for _ in range(6):
        grid = rng.random((max(2, int(shape[0] / size * 2.6)) + 3, max(2, int(shape[1] / size)) + 3), np.float32)
        total += weight * cv2.resize(grid, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
        weight *= 0.52
        size = max(3, size / 2)
    return (total - total.min()) / (total.max() - total.min())


def palette(altitude, evening):
    keys = DUSK if evening else DAWN
    levels = [k[0] for k in keys]
    return [np.array([np.interp(altitude, levels, [rgb(k[n])[c] for k in keys]) for c in range(3)], np.float32) for n in (1, 2, 3)]


def paint(moment, code, cover, seed=7):
    city = cv2.imread(str(HERE / "city.png"), cv2.IMREAD_UNCHANGED)
    labels = cv2.imread(str(HERE / "windows.png"), cv2.IMREAD_UNCHANGED)
    height, width = labels.shape
    alpha = city[..., 3:].astype(np.float32) / 255
    photo = city[..., 2::-1].astype(np.float32) / 255
    altitude, evening = sun_altitude(moment)
    night = float(np.clip((-altitude + 1) / 11, 0, 1))
    glow = float(np.exp(-((altitude + 1) / 6.5) ** 2))
    gray = cover / 100
    top, middle, horizon = palette(altitude, evening)
    ramp = np.linspace(0, 1, height, dtype=np.float32) * height / 430
    ramp = np.clip(ramp, 0, 1)[:, None, None]
    sky = np.where(ramp < 0.55, top + (middle - top) * (ramp / 0.55), middle + (horizon - middle) * ((ramp - 0.55) / 0.45))
    sky = np.repeat(sky, width, 1).astype(np.float32)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)

    if altitude > -9:
        sun_x = 640 if evening else 330
        sun_y = 395 - altitude * 13
        distance = np.hypot(xs - sun_x, (ys - sun_y) * 1.15)
        strength = (1 - 0.8 * gray) * np.clip((altitude + 9) / 8, 0, 1)
        sky += (np.exp(-distance / 150) * 0.42 * strength)[..., None] * rgb("#ffb27a" if altitude < 12 else "#fff3dc")
        if -1.2 < altitude < 60:
            disc = np.clip(25 - np.hypot(xs - sun_x, ys - sun_y) + 0.5, 0, 1) * (1 - 0.92 * gray)
            sky = sky * (1 - disc[..., None]) + disc[..., None] * (rgb("#ffe0b0") if altitude < 12 else rgb("#fffaf0"))

    if night > 0.35:
        age = moon_age(moment)
        hour = moment.hour + moment.minute / 60
        lit = (1 - math.cos(2 * math.pi * age / SYNODIC)) / 2
        rise = (18 + age / SYNODIC * 24 - 12) % 24
        travelled = ((hour - rise) % 24) / 12
        if travelled < 1 and lit > 0.02:
            moon_x = 1230 - travelled * 560
            moon_y = 330 - math.sin(math.pi * travelled) * 235
            radius = 33
            dx, dy = (xs - moon_x) / radius, (ys - moon_y) / radius
            inside = np.clip((1 - np.hypot(dx, dy)) * radius + 0.5, 0, 1)
            limb = np.sqrt(np.clip(1 - dy ** 2, 0, 1))
            phase = math.cos(2 * math.pi * age / SYNODIC)
            side = -dx if age < SYNODIC / 2 else dx
            shade = np.clip((side - phase * limb) * radius / 2.5 + 0.5, 0, 1)
            seas = np.ones_like(xs)
            for cx, cy, cr, depth in ((-.32, -.28, .36, .17), (.2, -.36, .27, .14), (.3, .04, .3, .15), (-.45, .2, .3, .13), (.02, .45, .2, .08)):
                seas -= depth * np.exp(-(((dx - cx) ** 2 + (dy - cy) ** 2) / (cr ** 2)) ** 1.6)
            veil = 1 - 0.75 * gray ** 1.5
            halo = np.exp(-np.hypot(xs - moon_x, ys - moon_y) / 95) * 0.34 * lit * night
            sky += halo[..., None] * rgb("#aeb9e8") * veil
            mix = (inside * shade * veil * night)[..., None]
            sky = sky * (1 - mix) + mix * rgb("#f6f0e2") * seas[..., None]

    amount = np.interp(cover, [0, 20, 60, 100], [0, 0.16, 0.55, 1])
    if amount > 0:
        texture = noise((height, width), seed + moment.timetuple().tm_yday * 24 + moment.hour, 420)
        threshold = 0.80 - 0.62 * amount
        cloud = np.clip((texture - threshold) / 0.26, 0, 1) ** 1.2 * (0.45 + 0.5 * amount)
        relief = np.clip((texture - np.roll(texture, 9, 0)) * 5 + 0.5, 0, 1)
        bright = np.clip(horizon * 0.75 + 0.25 * (1 - night), 0, 1) if night < 0.9 else rgb("#2c2d4c")
        shadow = middle * 0.62 + 0.06
        tone = shadow + (bright - shadow) * relief[..., None]
        flat = tone.mean(axis=2, keepdims=True)
        tone = tone + (flat - tone) * min(0.55, amount * 0.6) * (1 - glow * 0.7)
        sky = sky * (1 - cloud[..., None]) + tone * cloud[..., None]

    luma = photo @ np.array([.3, .59, .11], np.float32)
    luma = luma[..., None]
    day_look = photo * (1 - 0.18 * gray) + (luma - photo) * 0.25 * gray
    dusk_look = (luma * 0.55 + photo * 0.45) ** 1.25 * (horizon * 0.62 + middle * 0.32 + 0.05)
    night_look = (luma * 0.75 + photo * 0.25) ** 1.35 * np.array([.17, .19, .36], np.float32) + np.array([.008, .009, .022], np.float32)
    warm = float(np.clip((16 - altitude) / 14, 0, 1))
    scene = day_look * (1 - warm) + dusk_look * warm
    scene = scene * (1 - night) + night_look * night
    haze = np.clip(1 - np.abs(ys - 400) / 150, 0, 1)[..., None] * (0.10 + 0.22 * glow + 0.18 * gray) * (1 - 0.35 * night)
    far = np.clip((520 - ys) / 160, 0, 1)[..., None]
    scene = scene * (1 - haze * far) + horizon * haze * far

    image = np.clip(sky, 0, 1) * (1 - alpha) + scene * alpha
    twinkle = []
    if night > 0.12:
        rng = np.random.default_rng(11)
        count = int(labels.max()) + 1
        order = rng.random(count)
        hour = moment.hour + moment.minute / 60
        share = float(np.interp(hour, [0, 1.5, 4, 5.5, 7, 17, 19.5, 22, 24], [.27, .13, .05, .10, .16, .22, .46, .42, .27]))
        temper = rng.random(count)
        colors = np.where(temper[:, None] < .72, rgb("#ffbe72"), np.where(temper[:, None] < .93, rgb("#ffe6bd"), rgb("#a9c8ff"))).astype(np.float32)
        level = (order < share) * (0.55 + 0.45 * rng.random(count)).astype(np.float32)
        level[0] = 0
        light = colors[labels] * level[labels][..., None] * min(1, night * 1.5)
        image = image * (1 - 0.85 * (light.max(axis=2, keepdims=True))) + light * 0.95
        small = cv2.resize(light, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.2), (width, height)) * 0.9 + cv2.resize(cv2.GaussianBlur(small, (0, 0), 9), (width, height)) * 0.8
        street = np.exp(-(((xs - 462) / 46) ** 2 + ((ys - 690) / 75) ** 2)) * 0.5 * night
        image += bloom + street[..., None] * rgb("#ff9a4d") * (luma + 0.15)
        candidates = [i for i in range(1, count) if share <= order[i] < share + 0.06]
        for i in candidates[:26]:
            y, x = np.where(labels == i)
            if y.size and y.max() - y.min() < 16:
                twinkle.append((int(x.min()), int(y.min()), int(x.max() - x.min() + 1), int(y.max() - y.min() + 1), "#ffc680" if temper[i] < .72 else "#ffe9c6"))

    veil_text = np.exp(-((xs / 620) ** 2 + (ys / 190) ** 2)) * 0.34 * (1 - night)
    image *= 1 - veil_text[..., None]
    if code in (45, 48):
        fog = (0.25 + 0.6 * noise((height, width), seed + 1, 700) * np.clip(ys / 420, 0, 1))[..., None]
        image = image * (1 - fog) + (horizon * 0.6 + middle * 0.3) * fog
    grain = np.random.default_rng(1).normal(0, 0.007, (height, width, 1)).astype(np.float32)
    return np.clip(image + grain, 0, 1), twinkle, night, altitude, alpha[..., 0]


class Type:
    def __init__(self):
        self.font = TTFont(HERE / "font.woff2")
        self.glyphs = self.font.getGlyphSet()
        self.map = self.font.getBestCmap()

    def path(self, text, x, y, size):
        scale = size / self.font["head"].unitsPerEm
        pen = SVGPathPen(self.glyphs, ntos=lambda v: f"{v:.1f}")
        for char in text:
            glyph = self.glyphs[self.map[ord(char)]]
            glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, y)))
            x += glyph.width * scale
        return pen.getCommands()


def compose(moment, weather, quality=86):
    code, cover, temperature = weather
    image, twinkle, night, altitude, alpha = paint(moment, code, cover)
    height, width = image.shape[:2]
    _, encoded = cv2.imencode(".jpg", (image[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
    picture = base64.b64encode(encoded).decode()
    rng = np.random.default_rng(23)
    extra = ""
    clear = np.clip(1 - cover / 75, 0, 1)
    if night > 0.6 and clear > 0:
        for i in range(int(130 * clear)):
            x, y = rng.uniform(8, width - 8), 300 * rng.random() ** 1.3 + 6
            size = 0.45 + 0.95 * rng.random() ** 4
            shine = (0.25 + 0.65 * rng.random()) * (night - 0.3) * (1 - y / 420)
            if alpha[int(y), int(x)] > 0.02:
                continue
            pulse = f'<animate attributeName="opacity" values="{shine:.2f};{shine * .3:.2f};{shine:.2f}" dur="{rng.uniform(4, 9):.1f}s" begin="-{rng.uniform(0, 9):.1f}s" repeatCount="indefinite"/>' if i % 3 == 0 else ""
            extra += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{size:.2f}" fill="#fff" opacity="{shine:.2f}">{pulse}</circle>'
    for x, y, w, h, color in twinkle:
        period = rng.uniform(24, 70)
        start = rng.uniform(.1, .5)
        extra += f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" opacity="0"><animate attributeName="opacity" values="0;0;.85;.85;0;0" keyTimes="0;{start:.2f};{start + .01:.2f};{start + .4:.2f};{start + .41:.2f};1" dur="{period:.0f}s" repeatCount="indefinite"/></rect>'
    if 51 <= code <= 82 or code >= 95:
        drops = "".join(f"M{x:.0f} {y:.0f}l-3 {length:.0f}" for x, y, length in zip(rng.uniform(0, width + 60, 190), rng.uniform(0, height, 190), rng.uniform(11, 26, 190)))
        extra += f'<g stroke="#cfd8f2" stroke-width="1" opacity=".3"><g><path d="{drops}"/><path d="{drops}" transform="translate(0 -{height})"/><animateTransform attributeName="transform" type="translate" from="0 0" to="-84 {height}" dur="1s" repeatCount="indefinite"/></g></g>'
    type_ = Type()
    ink = "#f6f1e7"
    stamp = f"{moment.hour}h{moment.minute:02d}"
    parts = [f"{temperature:.0f} °C", sky_name(code, cover)]
    if night > 0.5 and cover < 85:
        parts.append(moon_name(moon_age(moment)))
    detail = ", ".join(parts)
    title = f"Novo Hamburgo às {stamp}, {detail}"
    text = f'<path d="{type_.path("Novo Hamburgo, " + stamp, 48, 84, 46)}"/><path opacity=".82" d="{type_.path(detail, 49, 124, 27)}"/>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img"><title>{title}</title><defs><clipPath id="c"><rect width="{width}" height="{height}" rx="8"/></clipPath></defs><g clip-path="url(#c)"><image width="{width}" height="{height}" href="data:image/jpeg;base64,{picture}"/>{extra}<g fill="{ink}">{text}</g></g></svg>', title


def fetch_weather():
    url = f"https://api.open-meteo.com/v1/forecast?latitude={LAT}&longitude={LON}&current=temperature_2m,weather_code,cloud_cover"
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                current = json.load(response)["current"]
            return current["weather_code"], current["cloud_cover"], current["temperature_2m"]
        except (OSError, ValueError, KeyError) as error:
            print(f"weather attempt {attempt + 1}/{ATTEMPTS} failed: {error}", file=sys.stderr)
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(10 * 2 ** attempt)


if __name__ == "__main__":
    svg, title = compose(datetime.now(TZ), fetch_weather())
    Path(sys.argv[1]).write_text(svg, encoding="utf-8")
    print(title)
