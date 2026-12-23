#!/usr/bin/env python3
"""Capture real Playwright screenshots of the PharmaGNN web UI for the app usage demo video."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

APP_URL = "http://127.0.0.1:8080/mobile"
CHROME_FALLBACK = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = Path(__file__).resolve().parent / "shots_usage"


def get_bbox(page: Page, selector: str) -> dict[str, float] | None:
    loc = page.locator(selector).first
    try:
        if not loc.is_visible():
            return None
        box = loc.bounding_box()
        if not box:
            return None
        return {k: round(float(v), 1) for k, v in box.items()}
    except Exception:
        return None


def capture_shot(page: Page, name: str, selectors: list[str], meta: dict[str, Any]) -> None:
    path = OUT_DIR / f"{name}.png"
    page.screenshot(path=str(path), full_page=False)
    scroll_y = page.evaluate("window.scrollY")
    boxes = {sel: get_bbox(page, sel) for sel in selectors}
    meta["shots"][name] = {
        "file": str(path),
        "scroll_y": scroll_y,
        "boxes": boxes,
    }
    print(f"[shot] {name}.png (scroll_y={scroll_y})")


def launch_browser(p):
    try:
        return p.chromium.launch(headless=True)
    except Exception as exc:
        print(f"Default Playwright chromium unavailable ({exc}); using {CHROME_FALLBACK}")
        return p.chromium.launch(headless=True, executable_path=CHROME_FALLBACK)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"viewport": {"width": 1280, "height": 720}, "shots": {}, "readings": {}}

    with sync_playwright() as p:
        browser = launch_browser(p)
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            device_scale_factor=1,
            color_scheme="light",
        )
        page = context.new_page()

        # Force light mode via localStorage before load so it renders crisp daylight clinical theme
        page.add_init_script('localStorage.setItem("color-scheme", "light");')

        # Optional delay hook for /api/predict so we can screenshot the real loading skeleton
        delay_predict = {"ms": 0}

        def handle_predict(route):
            if delay_predict["ms"] > 0:
                time.sleep(delay_predict["ms"] / 1000.0)
            route.continue_()

        page.route("**/api/predict**", handle_predict)

        page.goto(APP_URL, wait_until="networkidle")
        page.wait_for_selector("#inputA", state="visible")
        # Wait until catalog finishes loading
        page.wait_for_function("() => document.querySelector('#brandCatalog')?.textContent?.includes('drug') || true")
        page.wait_for_timeout(400)

        # 01: Initial app state
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(150)
        capture_shot(
            page,
            "01_initial",
            ["section:has(#composerTitle)", "#slotA", "#inputA", "#slotB", "#inputB", "#emptyState"],
            meta,
        )

        # 02: Focus #inputA and type Warfarin (dropdown open)
        page.locator("#inputA").click()
        page.locator("#inputA").fill("")
        page.locator("#inputA").type("Warfarin", delay=30)
        page.wait_for_selector("#listA:not([hidden]) .combo-option", state="visible")
        page.wait_for_timeout(200)
        capture_shot(
            page,
            "02_type_warfarin",
            ["#slotA", "#inputA", "#listA", "#listA .combo-option"],
            meta,
        )

        # 03: Select Warfarin from dropdown
        warfarin_opt = page.locator("#listA .combo-option", has_text="Warfarin").first
        warfarin_opt.click()
        page.wait_for_timeout(200)
        capture_shot(
            page,
            "03_warfarin_selected",
            ["#slotA", "#previewSmilesA", "#slotB", "#inputB"],
            meta,
        )

        # 04: Focus #inputB and type Aspirin (dropdown open)
        page.locator("#inputB").click()
        page.locator("#inputB").fill("")
        page.locator("#inputB").type("Aspirin", delay=30)
        page.wait_for_selector("#listB:not([hidden]) .combo-option", state="visible")
        page.wait_for_timeout(200)
        capture_shot(
            page,
            "04_type_aspirin",
            ["#slotB", "#inputB", "#listB", "#listB .combo-option"],
            meta,
        )

        # 05: Select Aspirin from dropdown -> both compounds chosen
        aspirin_opt = page.locator("#listB .combo-option", has_text="Aspirin").first
        aspirin_opt.click()
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "05_both_selected",
            ["section:has(#composerTitle)", "#slotA", "#slotB", "#previewSmilesB", "#runBtn"],
            meta,
        )

        # 06: Scroll to show Patient Context (Drugs Only) + Predict button #runBtn clearly
        page.locator("#runBtn").scroll_into_view_if_needed()
        page.evaluate("""() => {
            const btn = document.getElementById('runBtn');
            const rect = btn.getBoundingClientRect();
            const targetY = window.scrollY + rect.bottom - window.innerHeight + 60;
            window.scrollTo(0, Math.max(0, targetY));
        }""")
        page.wait_for_timeout(200)
        capture_shot(
            page,
            "06_before_predict_unimodal",
            ["#modeUnimodal", "#modeMultimodal", "#runBtn", ".action-dock"],
            meta,
        )

        # 07: Click #runBtn with brief route delay to capture genuine loading skeleton
        delay_predict["ms"] = 800
        page.locator("#runBtn").click()
        page.wait_for_selector("#loadingState:not([hidden])", state="visible")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(150)
        capture_shot(
            page,
            "07_loading_unimodal",
            ["#loadingState", "#runBtn"],
            meta,
        )

        # Wait for unimodal report to render
        delay_predict["ms"] = 0
        page.wait_for_selector("#reportStack:not([hidden])", state="visible")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(500)  # Let gauge fill transition complete

        meta["readings"]["unimodal"] = {
            "pair_title": page.locator("#resPairTitle").text_content(),
            "primary_prob": page.locator("#resPrimaryProb").text_content(),
            "severity": page.locator("#resSeverity").text_content(),
            "outcome_source": page.locator("#resOutcomeSource").text_content(),
            "clinical_mechanism": page.locator("#resClinicalMechanism").text_content(),
            "mech_top_badge": page.locator("#mechTopBadge").text_content(),
            "badges": [b.text_content() for b in page.locator("#resBadges .badge").all()],
        }

        capture_shot(
            page,
            "08_result_unimodal_top",
            [
                ".risk-header",
                "#resPairTitle",
                "#resBadges",
                "#resPrimaryProb",
                "#resSeverity",
                ".gauge-wrap",
                "#gFill",
                "#metricStrip",
                "#resClinicalMechanism",
                "article:has(#mechPanelTitle)",
            ],
            meta,
        )

        # 09: Scroll slightly down so gauge/#resClinicalMechanism + 86-class Top-3 mechanisms panel are clearly visible
        page.evaluate("""() => {
            const mech = document.getElementById('mechPanelTitle').closest('article');
            const rect = mech.getBoundingClientRect();
            const targetY = window.scrollY + rect.top - 260;
            window.scrollTo(0, Math.max(0, targetY));
        }""")
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "09_result_unimodal_mech",
            [
                "#resClinicalMechanism",
                "article:has(#mechPanelTitle)",
                "#mechPanelBody",
                "#mechTopBadge",
            ],
            meta,
        )

        # 10: Scroll so Patient Clinical Context panel (#modeMultimodal) is cleanly visible on left
        page.evaluate("""() => {
            const sec = document.getElementById('patientTitle').closest('section');
            const rect = sec.getBoundingClientRect();
            const targetY = window.scrollY + rect.top - 90;
            window.scrollTo(0, Math.max(0, targetY));
        }""")
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "10_patient_mode_tab",
            ["section:has(#patientTitle)", "#modeUnimodal", "#modeMultimodal", "#runBtn"],
            meta,
        )

        # 11: Click #modeMultimodal -> Patient Context drawer opens
        page.locator("#modeMultimodal").click()
        page.wait_for_selector("#patientForm:not([hidden])", state="visible")
        page.evaluate("""() => {
            const sec = document.getElementById('patientTitle').closest('section');
            const rect = sec.getBoundingClientRect();
            const targetY = window.scrollY + rect.top - 72;
            window.scrollTo(0, Math.max(0, targetY));
        }""")
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "11_patient_drawer_open",
            ["section:has(#patientTitle)", "#modeMultimodal", "#presetElderly", "#patientForm"],
            meta,
        )

        # 12: Click #presetElderly -> Elderly High-Risk profile populated
        page.locator("#presetElderly").click()
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "12_patient_elderly_filled",
            [
                "section:has(#patientTitle)",
                "#presetElderly",
                ".lab-grid",
                "#fAge",
                "#fEgfr",
                "#fInr",
                "#runBtn",
            ],
            meta,
        )

        # 13: Scroll down to make #runBtn clearly visible with filled Elderly labs above it
        page.evaluate("""() => {
            const btn = document.getElementById('runBtn');
            const rect = btn.getBoundingClientRect();
            const targetY = window.scrollY + rect.bottom - window.innerHeight + 65;
            window.scrollTo(0, Math.max(0, targetY));
        }""")
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "13_before_predict_multimodal",
            ["#patientForm", "#runBtn", ".action-dock", "#dockModeStatus"],
            meta,
        )

        # 14: Click #runBtn for multimodal prediction (capture loading skeleton)
        delay_predict["ms"] = 800
        page.locator("#runBtn").click()
        page.wait_for_selector("#loadingState:not([hidden])", state="visible")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(150)
        capture_shot(
            page,
            "14_loading_multimodal",
            ["#loadingState"],
            meta,
        )

        # 15: Wait for multimodal report to render
        delay_predict["ms"] = 0
        page.wait_for_selector("#reportStack:not([hidden])", state="visible")
        page.wait_for_function(
            "() => document.querySelector('#resBadges')?.textContent?.includes('Multimodal')"
        )
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(500)

        meta["readings"]["multimodal"] = {
            "pair_title": page.locator("#resPairTitle").text_content(),
            "primary_prob": page.locator("#resPrimaryProb").text_content(),
            "severity": page.locator("#resSeverity").text_content(),
            "outcome_source": page.locator("#resOutcomeSource").text_content(),
            "clinical_mechanism": page.locator("#resClinicalMechanism").text_content(),
            "mech_top_badge": page.locator("#mechTopBadge").text_content(),
            "badges": [b.text_content() for b in page.locator("#resBadges .badge").all()],
        }

        capture_shot(
            page,
            "15_result_multimodal_top",
            [
                ".risk-header",
                "#resPairTitle",
                "#resBadges",
                "#resPrimaryProb",
                "#resSeverity",
                ".gauge-wrap",
                "#gFill",
                "#metricStrip",
                "#resClinicalMechanism",
                ".composer-rail",
                ".output-stage",
            ],
            meta,
        )

        browser.close()

    meta_path = OUT_DIR / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved metadata to {meta_path}")
    print("Unimodal reading:", json.dumps(meta["readings"]["unimodal"], indent=2))
    print("Multimodal reading:", json.dumps(meta["readings"]["multimodal"], indent=2))


if __name__ == "__main__":
    main()
