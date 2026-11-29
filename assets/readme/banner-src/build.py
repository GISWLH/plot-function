"""Rebuild assets/readme/banner.svg (the README banner) from scratch.

    cd assets/readme/banner-src
    npm ci                                   # three.js, opentype.js, Inter, JetBrains Mono
    python -m pip install playwright pillow  # plus the package's own deps (xarray, cartopy, ...)
    python build.py [globe-query] [layout-json] [out.svg] [props-query]

Pipeline: textures.py bakes the ERA5 globe texture -> scene.html (globe) and props.html
(faded cartoon accents) are rendered with three.js in headless Chrome at 3x -> downsampled
to 2x and embedded as WebP -> compose.mjs adds the outlined wordmark and code line and writes
../banner.svg (plus build/banner-preview.png).
"""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import subprocess
import sys
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BUILD = HERE / "build"
HOST = "http://banner.local/"
CDN = "https://cdn.jsdelivr.net/npm/three@0.170.0/"
SCENE_W, SCENE_H, BANNER_W, BANNER_H = 720, 500, 1600, 500


async def _serve(route, request) -> None:
    """Serve the scene and its textures locally; answer the pinned three.js CDN from node_modules."""
    url = request.url
    if url.startswith(CDN):
        local = HERE / "node_modules" / "three" / url[len(CDN):]
        if not local.is_file():
            await route.continue_()
            return
    else:
        local = HERE / url[len(HOST):].split("?")[0]
        if url.startswith(HOST + "tex/"):
            local = BUILD / url[len(HOST):]
    if not local.is_file():
        await route.fulfill(status=404, body="missing")
        return
    ctype = "text/javascript" if local.suffix == ".js" else (mimetypes.guess_type(local.name)[0] or "application/octet-stream")
    await route.fulfill(status=200, body=local.read_bytes(), content_type=ctype)


async def render_scene(out: Path, dpr: int = 3, query: str = "", page_name: str = "scene.html",
                       size: tuple[int, int] = (SCENE_W, SCENE_H)) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            channel="chrome",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
        )
        page = await browser.new_page(viewport={"width": size[0], "height": size[1]})
        page.on("pageerror", lambda e: print("[pageerror]", e, file=sys.stderr))
        await page.route(HOST + "**", _serve)
        await page.route(CDN + "**", _serve)
        await page.goto(f"{HOST}{page_name}?w={size[0]}&h={size[1]}&dpr={dpr}{'&' + query if query else ''}")
        await page.wait_for_function("window.__done === true", timeout=300_000)
        data = await page.evaluate("document.querySelector('canvas').toDataURL('image/png')")
        out.write_bytes(base64.b64decode(data.split(",", 1)[1]))
        await browser.close()


async def screenshot(svg: Path, out: Path, scale: int = 2) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        page = await browser.new_page(viewport={"width": BANNER_W, "height": BANNER_H}, device_scale_factor=scale)
        await page.goto(svg.as_uri())
        await page.wait_for_timeout(300)
        await page.screenshot(path=str(out))
        await browser.close()


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    query = sys.argv[1] if len(sys.argv) > 1 else ""
    layout = sys.argv[2] if len(sys.argv) > 2 else ""

    print("1/5 baking the globe texture")
    subprocess.run([sys.executable, str(HERE / "textures.py"), str(REPO), str(BUILD / "tex")], check=True)

    props_query = sys.argv[4] if len(sys.argv) > 4 else ""
    layers = {}
    for step, (name, page_name, size, q) in enumerate(
        [("globe", "scene.html", (SCENE_W, SCENE_H), query), ("props", "props.html", (BANNER_W, BANNER_H), props_query)]
    ):
        print(f"{2 + step}/5 rendering the {name} at 3x")
        raw = BUILD / f"{name}@3x.png"
        for attempt in range(3):  # SwiftShader occasionally hands back an empty canvas
            asyncio.run(render_scene(raw, 3, q, page_name, size))
            if Image.open(raw).getchannel("A").getextrema()[1] == 255:
                break
            print(f"   empty render, retrying ({attempt + 1}/3)")
        else:
            sys.exit(f"render failed: the {name} canvas stayed empty")
        layers[name] = BUILD / f"{name}.webp"
        Image.open(raw).resize((size[0] * 2, size[1] * 2), Image.LANCZOS).save(layers[name], quality=90, method=6)

    print("4/5 composing the SVG")
    svg = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else HERE.parent / "banner.svg"
    subprocess.run(["node", str(HERE / "compose.mjs"), str(layers["globe"]), str(layers["props"]), str(svg)]
                   + ([layout] if layout else []), check=True)
    print("5/5 preview")
    asyncio.run(screenshot(svg, BUILD / "banner-preview.png"))
    print("done:", svg, f"({svg.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
