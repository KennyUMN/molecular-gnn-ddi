"""Record a phone-sized walkthrough of the demo app (server must run on :8765)."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1])
W, H = 412, 892

with sync_playwright() as p:
    browser = p.chromium.launch()
    # Chromium records video in CSS pixels, so render at 2x via zoom for a sharp phone-sized capture.
    ctx = browser.new_context(viewport={"width": W * 2, "height": H * 2},
                              record_video_dir=str(OUT), record_video_size={"width": W * 2, "height": H * 2})
    ctx.add_init_script("document.addEventListener('DOMContentLoaded', () => document.documentElement.style.zoom = '2')")
    page = ctx.new_page()
    page.goto("http://127.0.0.1:8765/")
    page.wait_for_selector("#common button")
    page.wait_for_timeout(1800)

    page.click("#find")
    page.type("#find", "Warfarin", delay=140)
    page.wait_for_timeout(700)
    page.click("#results button >> nth=0")
    page.wait_for_timeout(1000)
    page.click("#common button:has-text('Aspirin')")
    page.wait_for_timeout(1300)

    page.locator("#pAge").scroll_into_view_if_needed()
    page.wait_for_timeout(600)
    page.click("#pAge")
    page.type("#pAge", "68", delay=250)
    page.wait_for_timeout(2000)

    page.click("#go")
    page.wait_for_selector("#rTitle:not(:empty)", timeout=30000)
    page.wait_for_timeout(2500)
    for _ in range(6):
        page.mouse.wheel(0, 520)
        page.wait_for_timeout(700)
    page.wait_for_timeout(1500)
    ctx.close()
    browser.close()
