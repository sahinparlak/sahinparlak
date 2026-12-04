"""Redraw the YouTube posters with each channel's latest video title.

Reads the public RSS feed of every channel in CHANNELS and writes
assets/poster-<key>.png. If a feed cannot be read, that poster is left as is.
Run from the repository root: python scripts/render_latest.py
"""
import sys
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "scripts" / "art"
ASSETS = ROOT / "assets"

CHANNELS = [
    dict(key="bay", channel_id="UCvYPs3Jt-UCneHEI8vhouYw", name="BAY MEDSIN", color="#f28b82"),
    dict(key="mr", channel_id="UCUssU_LpH408Ffub16OQqag", name="MR MEDSIN", color="#f9d49a"),
]
WIDTH, PAD, SCALE, MAX_LINES = 196, 8, 4, 2
ACCENT, TEXT, DARK = "#52e5e4", "#dfe7f5", "#05061a"

ORDER = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,!?:;'\"-+()0123456789/%*=_$"
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16
# Turkish (and a few common) letters: base glyph + mark drawn on top.
MARKS = {"ç": ("c", "cedilla"), "Ç": ("C", "cedilla"), "ş": ("s", "cedilla"), "Ş": ("S", "cedilla"),
         "ğ": ("g", "breve"), "Ğ": ("G", "breve"), "ö": ("o", "umlaut"), "Ö": ("O", "umlaut"),
         "ü": ("u", "umlaut"), "Ü": ("U", "umlaut"), "İ": ("I", "dot"), "ı": ("i", "dotless"),
         "â": ("a", "circumflex"), "Â": ("A", "circumflex"), "î": ("i", "circumflex"),
         "û": ("u", "circumflex")}
SUBST = {"’": "'", "‘": "'", "“": '"', "”": '"', "|": "/", "–": "-", "—": "-", "…": "...", "&": "and"}


def hx(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


class Font:
    def __init__(self, path, cell, space, normalize=False):
        atlas = np.array(Image.open(path).convert("RGBA"))[:, :, 3] > 0
        self.cell, self.space, self.glyphs = cell, space, {}
        for i, ch in enumerate(ORDER):
            r, c = divmod(i, 8)
            self.glyphs[ch] = atlas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
        if normalize:  # the title atlas draws A-H one pixel taller than the other capitals
            for ch in "ABCDEFGHIJKLMNOPRSTUVWXYZ":
                m = self.glyphs[ch]
                rows = np.where(m.any(1))[0]
                while rows.max() - rows.min() > 7:
                    top, bot = rows.min(), rows.max()
                    r = min(range(top + 1, bot - 1), key=lambda r: ((m[r] != m[r + 1]).sum(), abs(r - (top + bot) / 2)))
                    m = np.vstack([np.zeros((1, m.shape[1]), bool), np.delete(m, r, 0)])
                    rows = np.where(m.any(1))[0]
                self.glyphs[ch] = m

    def glyph(self, ch):
        base, mark = MARKS.get(ch, (ch, None))
        m = self.glyphs[base]
        cols = np.where(m.any(0))[0]
        m = m[:, cols.min():cols.max() + 1]
        h = np.zeros((self.cell + 4, m.shape[1]), bool)
        h[1:1 + self.cell] = m
        rows = np.where(h.any(1))[0]
        top, bot, cx = rows.min(), rows.max(), h.shape[1] // 2
        if mark == "dotless":  # drop the dot: clear the first run of rows
            r = top
            while h[r].any():
                h[r] = False
                r += 1
        elif mark == "dot":
            h[max(top - 2, 0), cx] = True
        elif mark == "umlaut":
            h[max(top - 2, 0), [cx - 2, cx + 1]] = True
        elif mark == "breve":
            h[max(top - 3, 0), [cx - 2, cx + 1]] = True
            h[max(top - 2, 0), cx - 1:cx + 1] = True
        elif mark == "circumflex":
            h[max(top - 3, 0), cx] = True
            h[max(top - 2, 0), [cx - 1, cx + 1]] = True
        elif mark == "cedilla":
            h[bot + 1, cx] = True
            h[bot + 2, cx - 1] = True
        return h

    def mask(self, text):
        parts = []
        for i, ch in enumerate(text):
            if ch == " ":
                parts.append(np.zeros((self.cell + 4, self.space), bool))
                continue
            parts.append(self.glyph(ch))
            if i < len(text) - 1 and text[i + 1] != " ":
                parts.append(np.zeros((self.cell + 4, 1), bool))
        return np.concatenate(parts, 1) if parts else np.zeros((self.cell + 4, 1), bool)

    def width(self, text):
        return self.mask(text).shape[1]

    def draw(self, img, text, x, y, color, shadow="#010009"):
        m = self.mask(text)
        h, w = m.shape
        for dx, dy, c in ((1, 1, shadow), (0, 0, color)):
            sub = img[y + dy:y + dy + h, x + dx:x + dx + w]
            sub[m[:sub.shape[0], :sub.shape[1]]] = hx(c)


TITLE = Font(ART / "font-title.png", 16, 6, normalize=True)
BODY = Font(ART / "font-body.png", 12, 4)


def clean(title):
    title = title.split(" | ")[0].strip()  # keep the headline, drop the "| subtitle" part
    out = []
    for ch in title:
        ch = SUBST.get(ch, ch)
        for c in ch:
            if c == " " or c in ORDER or c in MARKS:
                out.append(c)
            else:
                ascii_ = unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode()
                out.append("".join(a for a in ascii_ if a in ORDER))
    return " ".join("".join(out).split())


def wrap(text, width, max_lines):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if BODY.width(trial) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    if len(lines) > max_lines:
        last = lines[max_lines - 1]
        while last and BODY.width(last + "...") > width:
            last = last[:-1].rstrip()
        lines = lines[:max_lines - 1] + [last + "..."]
    return lines


def latest_title(channel_id):
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "profile-readme-bot"})
    with urllib.request.urlopen(req, timeout=20) as r:
        root = ET.fromstring(r.read())
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entries = root.findall("a:entry", ns)
    if not entries:
        raise ValueError("feed has no videos")
    newest = max(entries, key=lambda e: e.findtext("a:published", "", ns))
    return newest.findtext("a:title", "", ns)


def poster(scene_path, name, name_color, video_title):
    scene = np.array(Image.open(scene_path).convert("RGB"))
    sh, sw, _ = scene.shape
    W = WIDTH
    H = sh - 2 + 12 + 3 + 11 + MAX_LINES * 11 + PAD + 2
    fr = np.zeros((H, W, 3), np.uint8)
    fr[:] = hx(DARK)
    ox = (W - sw) // 2
    fr[0:sh, ox:ox + sw] = scene
    fade = 22
    for y in range(sh - fade, sh):  # ordered-dither fade into the text panel
        s = 0.95 * ((y - (sh - fade)) / fade) ** 1.2
        row = fr[y]
        row[BAYER[y % 4, np.arange(W) % 4] < s] = hx(DARK)
    fr[0, :] = fr[-1, :] = fr[:, 0] = fr[:, -1] = hx("#010009")
    fr[1, 1:-1] = hx("#2a3550"); fr[1:-1, 1] = hx("#2a3550")
    fr[-2, 1:-1] = hx("#0b0d1c"); fr[1:-1, -2] = hx("#0b0d1c")
    for cx, cy, dx, dy in ((3, 3, 1, 1), (W - 4, 3, -1, 1), (3, H - 4, 1, -1), (W - 4, H - 4, -1, -1)):
        for k in range(4):
            fr[cy, cx + dx * k] = hx(ACCENT)
            fr[cy + dy * k, cx] = hx(ACCENT)
    y = sh - 2
    TITLE.draw(fr, name, PAD, y - 3, name_color)
    y += 15
    for i in range(5):  # small play triangle before the label
        fr[y + 3 + i // 2:y + 10 - (i + 1) // 2, PAD + i // 2] = hx(ACCENT)
    BODY.draw(fr, "latest video", PAD + 7, y, ACCENT)
    y += 11
    for line in wrap(clean(video_title), W - 2 * PAD, MAX_LINES):
        BODY.draw(fr, line, PAD, y, TEXT)
        y += 11
    return Image.fromarray(fr).resize((W * SCALE, H * SCALE), Image.NEAREST)


def main():
    failed = 0
    for ch in CHANNELS:
        try:
            title = latest_title(ch["channel_id"])
        except Exception as e:  # keep the existing poster if the feed is unreachable
            print(f"{ch['key']}: feed failed ({e}); poster left unchanged", file=sys.stderr)
            failed += 1
            continue
        poster(ART / f"scene-{ch['key']}.png", ch["name"], ch["color"], title).save(ASSETS / f"poster-{ch['key']}.png")
        print(f"{ch['key']}: {title}")
    return 1 if failed == len(CHANNELS) else 0


if __name__ == "__main__":
    sys.exit(main())
