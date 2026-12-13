"""
Render Figure 1 of the manuscript (two-panel worked example) from the running Shiny app.

    shiny run app.py --port 8123 &
    python scripts/make_figure1.py [viewport_width=1080] [device_scale_factor=3]

Panel A: metric choice, inputs and the required n. Panel B: general formula and the formula with the
user's numbers. Help text, the clustering option, the step table and references are hidden for legibility.
Writes docs/figure_worked_example.png and .tif at 300 dpi. Needs playwright and a Chrome/Chromium binary.
"""
import asyncio, os, sys
from playwright.async_api import async_playwright
from PIL import Image, ImageDraw, ImageFont

URL = "http://127.0.0.1:8123/"
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "figure_worked_example")

HIDE_JS = """
() => {
  const hide = el => { if (el) el.style.display='none'; };
  document.querySelectorAll('.help, h3, .accordion, hr, body > .container-fluid > p').forEach(hide);
  document.querySelectorAll('p, div, small').forEach(el => {
    const t=(el.innerText||'').trim();
    if ((t.startsWith('Why:')||t.startsWith('Disclaimer:')) && el.children.length<=3) hide(el);
  });
  const ex=document.querySelector('#explanation');
  if (ex){
    ex.querySelectorAll('p').forEach(p=>{ const t=p.innerText.trim(); if(t.startsWith('Basis:')||t.startsWith('Category note:')) hide(p);});
    ex.querySelectorAll('p.ref, table.steps, mjx-assistive-mml').forEach(hide);
    ex.querySelectorAll('h6').forEach(h=>{ if(['Steps','Reference'].includes(h.innerText.trim())) hide(h);});
  }
  if (document.activeElement) document.activeElement.blur();
}
"""

async def main(width=1080, dsf=3):
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": width, "height": 1200}, device_scale_factor=dsf)
        await pg.goto(URL, wait_until="networkidle")
        await pg.wait_for_selector(".big-n")
        await pg.fill("#null", "0.686842"); await pg.press("#null", "Tab")
        await pg.check("input[name='test'][value='score']"); await pg.wait_for_timeout(1500)
        await pg.evaluate(HIDE_JS); await pg.wait_for_timeout(500)
        print("n shown:", await pg.inner_text(".big-n"))
        cards = pg.locator("bslib-layout-columns.bslib-grid > div.bslib-grid-item > div.card")
        await cards.nth(0).screenshot(path="/tmp/_A.png")
        bb = await cards.nth(1).bounding_box()
        last = await pg.locator("#explanation div.formula").last.bounding_box()
        clip = {"x": bb["x"], "y": bb["y"], "width": bb["width"], "height": last["y"] + last["height"] + 18 - bb["y"]}
        await pg.screenshot(path="/tmp/_B.png", clip=clip)
        await b.close()
    A, B = Image.open("/tmp/_A.png"), Image.open("/tmp/_B.png")
    gap, pad, lab = int(28 * dsf), int(10 * dsf), int(26 * dsf)
    out = Image.new("RGB", (A.width + B.width + gap + 2 * pad, max(A.height, B.height) + lab + 2 * pad), "white")
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(20 * dsf))
    except Exception:
        font = ImageFont.load_default()
    out.paste(A, (pad, pad + lab)); out.paste(B, (pad + A.width + gap, pad + lab))
    d.text((pad, pad), "A", fill="black", font=font); d.text((pad + A.width + gap, pad), "B", fill="black", font=font)
    out.save(OUT + ".png", dpi=(300, 300))
    out.save(OUT + ".tif", dpi=(300, 300), compression="tiff_lzw")
    print("wrote", OUT + ".png", out.size)

if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1080, int(sys.argv[2]) if len(sys.argv) > 2 else 3))
