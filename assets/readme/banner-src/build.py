"""Rebuild assets/readme/banner.svg (the cartoon 3D README banner).

    cd assets/readme/banner-src
    npm ci                                  # three.js, opentype.js, JetBrains Mono
    python -m pip install playwright pillow
    python build.py [query] [out.svg]

scene.html (three.js, procedural toon props) is rendered in headless Chrome at 3x,
downsampled to 2x and embedded as WebP; compose.mjs adds the outlined code line.
Any number in scene.html can be overridden for look-dev, e.g. ``python build.py "px=1400&ow=3"``.
"""

from __future__ import annotations

import asyncio
import base64
import subprocess
import sys
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
HOST = "http://banner.local/"
CDN = "https://cdn.jsdelivr.net/npm/three@0.170.0/"
W, H = 1600, 540


async def _serve(route, request) -> None:
    """Serve scene.html locally and answer the pinned three.js CDN from node_modules."""
    url = request.url
    if url.startswith(CDN):
        local = HERE / "node_modules" / "three" / url[len(CDN):]
        if not local.is_file():
            await route.continue_()
            return
    else:
        local = HERE / url[len(HOST):].split("?")[0]
    if not local.is_file():
        await route.fulfill(status=404, body="missing")
        return
    ctype = "text/javascript" if local.suffix == ".js" else "text/html"
    await route.fulfill(status=200, body=local.read_bytes(), content_type=ctype)


async def render_scene(out: Path, dpr: int = 3, query: str = "") -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            channel="chrome",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
        )
        page = await browser.new_page(viewport={"width": W, "height": H})
        page.on("pageerror", lambda e: print("[pageerror]", e, file=sys.stderr))
        page.on("console", lambda m: m.type == "error" and print("[console]", m.text, file=sys.stderr))
        await page.route(HOST + "**", _serve)
        await page.route(CDN + "**", _serve)
        await page.goto(f"{HOST}scene.html?w={W}&h={H}&dpr={dpr}{'&' + query if query else ''}")
        await page.wait_for_function("window.__done === true", timeout=300_000)
        data = await page.evaluate("document.querySelector('canvas').toDataURL('image/png')")
        out.write_bytes(base64.b64decode(data.split(",", 1)[1]))
        await browser.close()


async def screenshot(svg: Path, out: Path, scale: int = 1) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        page = await browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=scale)
        await page.goto(svg.as_uri())
        await page.wait_for_timeout(300)
        await page.screenshot(path=str(out))
        await browser.close()


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    query = sys.argv[1] if len(sys.argv) > 1 else ""
    svg = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "banner.svg"

    print("1/3 rendering the three.js scene at 3x")
    raw = BUILD / "scene@3x.png"
    asyncio.run(render_scene(raw, 3, query))

    print("2/3 downsampling to 2x and encoding WebP")
    webp = BUILD / "scene.webp"
    Image.open(raw).resize((W * 2, H * 2), Image.LANCZOS).save(webp, quality=90, method=6)

    print("3/3 composing the SVG")
    subprocess.run(["node", str(HERE / "compose.mjs"), str(webp), str(svg)], check=True)
    asyncio.run(screenshot(svg, BUILD / "banner-preview.png"))
    print("done:", svg, f"({svg.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
