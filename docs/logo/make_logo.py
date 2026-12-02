"""The Sthiti mark and lockups.

The mark is the curve of a system settling: it rises, overshoots, damps, and comes to rest at a dot on the
steady level. Sthiti means a steady, settled state, and it is also the shape of the first result: learning that
climbs and stops once nothing is left to move.

    python docs/logo/make_logo.py        # writes mark.svg, mark-dark.svg and two lockup HTML pages, then renders
                                         # logo-lockup.png / logo-lockup-dark.png with headless Chrome (Geist 600)
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PATH = "M 6 56 C 13 56, 17 9, 30 9 C 41 9, 42 35, 52 35 C 60 35, 62 23, 70 23 C 77 23, 78 28.5, 85 28.5 L 88 28.5"


def mark(curve, dot, level, w=104, h=64):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 104 64" width="%d" height="%d">'
            '<line x1="6" y1="28.5" x2="98" y2="28.5" stroke="%s" stroke-width="2" stroke-linecap="round"/>'
            '<path d="%s" fill="none" stroke="%s" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>'
            '<circle cx="96" cy="28.5" r="7" fill="%s"/></svg>' % (w, h, level, PATH, curve, dot))


LIGHT = ("#9a3412", "#1a1815", "#e7e3dc", "#1a1815")   # curve, dot, level line, wordmark
DARK = ("#da7241", "#f2efe9", "#3a3631", "#f2efe9")

if __name__ == "__main__":
    open(os.path.join(HERE, "mark.svg"), "w").write(mark(*LIGHT[:3]))
    open(os.path.join(HERE, "mark-dark.svg"), "w").write(mark(*DARK[:3]))
    for name, (curve, dot, level, ink) in (("logo-lockup", LIGHT), ("logo-lockup-dark", DARK)):
        html = ('<!doctype html><html><head><meta charset="utf-8">'
                '<link href="https://fonts.googleapis.com/css2?family=Geist:wght@600&display=swap" rel="stylesheet">'
                '<style>html,body{margin:0;background:transparent}.l{display:flex;align-items:center;gap:22px;'
                'padding:28px 36px;width:max-content}.w{font-family:Geist,sans-serif;font-weight:600;font-size:92px;'
                'letter-spacing:-0.035em;color:%s;line-height:1}</style></head><body><div class="l">%s'
                '<span class="w">Sthiti</span></div></body></html>' % (ink, mark(curve, dot, level, 182, 112)))
        page = os.path.join(HERE, name + ".html")
        open(page, "w").write(html)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--default-background-color=00000000",
                        "--force-device-scale-factor=2", "--window-size=560,170", "--virtual-time-budget=3000",
                        "--screenshot=" + os.path.join(HERE, name + ".png"), "file://" + page], check=True,
                       stderr=subprocess.DEVNULL)
        os.remove(page)
        from PIL import Image
        im = Image.open(os.path.join(HERE, name + ".png"))
        l, t, r, b = im.getbbox()
        im.crop((max(0, l - 24), max(0, t - 24), min(im.width, r + 24), min(im.height, b + 24))).save(
            os.path.join(HERE, name + ".png"), optimize=True)
        print("wrote", name + ".png")
