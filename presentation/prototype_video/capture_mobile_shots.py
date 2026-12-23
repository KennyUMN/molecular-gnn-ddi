#!/usr/bin/env python3
"""Capture real Playwright mobile-viewport screenshots of PharmaGNN (/mobile) for the portrait demo video."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

APP_URL = "http://127.0.0.1:8080/mobile"
CHROME_FALLBACK = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = Path(__file__).resolve().parent / "shots_mobile"

# 390px iPhone mobile width x 645px visible app viewport @ 2x DPR (780x1290 retina PNGs)
# Maps cleanly onto a 672x1112 phone screen inside the 720x1280 9:16 video frame.
VP_W = 390
VP_H = 645
DPR = 2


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


def scroll_to_element(page: Page, selector: str, offset_top: int = 68) -> None:
    page.evaluate(
        """([sel, off]) => {
            const el = document.querySelector(sel);
            if (!el) return;
            const rect = el.getBoundingClientRect();
            const target = window.scrollY + rect.top - off;
            window.scrollTo(0, Math.max(0, target));
        }""",
        [selector, offset_top],
    )
    page.wait_for_timeout(200)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "viewport": {"width": VP_W, "height": VP_H, "dpr": DPR},
        "shots": {},
        "readings": {},
    }

    with sync_playwright() as p:
        browser = launch_browser(p)
        context = browser.new_context(
            viewport={"width": VP_W, "height": VP_H},
            device_scale_factor=DPR,
            color_scheme="light",
            is_mobile=True,
            has_touch=True,
        )
        page = context.new_page()
        page.add_init_script('localStorage.setItem("color-scheme", "light");')

        page.goto(APP_URL, wait_until="networkidle")
        page.wait_for_selector("#inputA", state="visible")
        page.wait_for_timeout(450)

        # 01: Initial mobile screen
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(150)
        capture_shot(
            page,
            "01_initial",
            [".topbar", "section:has(#composerTitle)", "#slotA", "#slotB"],
            meta,
        )

        # 02: Type Warfarin in Drug A (dropdown visible)
        page.locator("#inputA").click()
        page.locator("#inputA").fill("")
        page.locator("#inputA").type("Warfarin", delay=25)
        page.wait_for_selector("#listA:not([hidden]) .combo-option", state="visible")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(200)
        capture_shot(
            page,
            "02_type_warfarin",
            ["#slotA", "#inputA", "#listA", "#listA .combo-option"],
            meta,
        )

        # Select Warfarin
        page.locator("#listA .combo-option", has_text="Warfarin").first.click()
        page.wait_for_timeout(200)

        # 03: Type Aspirin in Drug B (dropdown visible)
        page.locator("#inputB").click()
        page.locator("#inputB").fill("")
        page.locator("#inputB").type("Aspirin", delay=25)
        page.wait_for_selector("#listB:not([hidden]) .combo-option", state="visible")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(200)
        capture_shot(
            page,
            "03_type_aspirin",
            ["#slotA", "#slotB", "#inputB", "#listB", "#listB .combo-option"],
            meta,
        )

        # Select Aspirin -> both selected
        page.locator("#listB .combo-option", has_text="Aspirin").first.click()
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "04_both_selected",
            ["section:has(#composerTitle)", "#slotA", "#slotB", "#previewSmilesA", "#previewSmilesB"],
            meta,
        )

        # 05: Scroll down to show Patient Context (Drugs Only) + RUN PREDICTION button
        page.evaluate("""() => {
            const btn = document.getElementById('runBtn');
            const rect = btn.getBoundingClientRect();
            const target = window.scrollY + rect.bottom - window.innerHeight + 36;
            window.scrollTo(0, Math.max(0, target));
        }""")
        page.wait_for_timeout(220)
        capture_shot(
            page,
            "05_before_predict_unimodal",
            ["#modeUnimodal", "#modeMultimodal", "#runBtn", ".action-dock"],
            meta,
        )

        # Click RUN PREDICTION (unimodal)
        page.locator("#runBtn").click()
        page.wait_for_selector("#reportStack:not([hidden])", state="visible")
        page.wait_for_timeout(600)

        meta["readings"]["unimodal"] = {
            "pair_title": page.locator("#resPairTitle").text_content(),
            "primary_prob": page.locator("#resPrimaryProb").text_content(),
            "severity": page.locator("#resSeverity").text_content(),
            "outcome_source": page.locator("#resOutcomeSource").text_content(),
            "clinical_mechanism": page.locator("#resClinicalMechanism").text_content(),
            "mech_top_badge": page.locator("#mechTopBadge").text_content(),
            "badges": [b.text_content() for b in page.locator("#resBadges .badge").all()],
        }

        # 06: Unimodal result top (score + risk label + gauge + metric strip)
        scroll_to_element(page, ".risk-header", offset_top=64)
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "06_result_unimodal_top",
            [
                ".risk-header",
                "#resPairTitle",
                "#resBadges",
                "#resPrimaryProb",
                "#resSeverity",
                ".gauge-wrap",
                "#metricStrip",
                "#resClinicalMechanism",
            ],
            meta,
        )

        # 07: Unimodal 86-class Top-3 mechanisms panel
        scroll_to_element(page, "article:has(#mechPanelTitle)", offset_top=64)
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "07_result_unimodal_mech",
            [
                "article:has(#mechPanelTitle)",
                "#mechPanelTitle",
                "#mechTopBadge",
                "#mechPanelBody",
            ],
            meta,
        )

        # 08: Open Patient Clinical Context -> select Elderly High-Risk preset
        page.locator("#modeMultimodal").click()
        page.wait_for_selector("#patientForm:not([hidden])", state="visible")
        page.locator("#presetElderly").click()
        page.wait_for_timeout(250)
        scroll_to_element(page, "section:has(#patientTitle)", offset_top=64)
        page.wait_for_timeout(200)
        capture_shot(
            page,
            "08_patient_elderly_filled",
            [
                "section:has(#patientTitle)",
                "#modeMultimodal",
                "#presetElderly",
                "#patientForm",
                ".lab-grid",
                "#fAge",
                "#fEgfr",
                "#fAlt",
                "#fAst",
                "#fInr",
            ],
            meta,
        )

        # 09: Scroll slightly down to show filled Elderly labs + RUN PREDICTION button
        page.evaluate("""() => {
            const btn = document.getElementById('runBtn');
            const rect = btn.getBoundingClientRect();
            const target = window.scrollY + rect.bottom - window.innerHeight + 28;
            window.scrollTo(0, Math.max(0, target));
        }""")
        page.wait_for_timeout(220)
        capture_shot(
            page,
            "09_before_predict_multimodal",
            ["#patientForm", "#fInr", "#runBtn", ".action-dock", "#dockModeStatus"],
            meta,
        )

        # Click RUN PREDICTION (multimodal)
        page.locator("#runBtn").click()
        page.wait_for_function(
            "() => document.querySelector('#resBadges')?.textContent?.includes('Multimodal')"
        )
        page.wait_for_timeout(600)

        meta["readings"]["multimodal"] = {
            "pair_title": page.locator("#resPairTitle").text_content(),
            "primary_prob": page.locator("#resPrimaryProb").text_content(),
            "severity": page.locator("#resSeverity").text_content(),
            "outcome_source": page.locator("#resOutcomeSource").text_content(),
            "clinical_mechanism": page.locator("#resClinicalMechanism").text_content(),
            "mech_top_badge": page.locator("#mechTopBadge").text_content(),
            "badges": [b.text_content() for b in page.locator("#resBadges .badge").all()],
        }

        # 10: Multimodal result top (High Risk + Multimodal MIMIC-IV + 27.0% + metric strip)
        scroll_to_element(page, ".risk-header", offset_top=64)
        page.wait_for_timeout(250)
        capture_shot(
            page,
            "10_result_multimodal_top",
            [
                ".risk-header",
                "#resPairTitle",
                "#resBadges",
                "#resPrimaryProb",
                "#resSeverity",
                ".gauge-wrap",
                "#metricStrip",
                "#resClinicalMechanism",
            ],
            meta,
        )

        browser.close()

    meta_path = OUT_DIR / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved metadata to {meta_path}")
    print("Unimodal:", json.dumps(meta["readings"]["unimodal"], indent=2))
    print("Multimodal:", json.dumps(meta["readings"]["multimodal"], indent=2))


if __name__ == "__main__":
    main()
