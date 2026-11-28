"""Tests for the PySAD Benchmark, Detector Selector, and Dataset Legal Guide Space."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

import pysad.models
from pysad.utils._datasets import _SOURCES
from spaces.benchmark import build_data

SPACE_DIR = Path(__file__).resolve().parents[1] / "spaces" / "benchmark"


def test_benchmark_data_covers_all_detectors_datasets_and_tables():
    """build_benchmark_data() includes every streaming detector, dataset source, and clean CSV tables."""
    data = build_data.build_benchmark_data()

    expected_detectors = {
        name
        for name in pysad.models.__all__
        if getattr(getattr(pysad.models, name), "_is_detector", True)
    }
    assert {d["name"] for d in data["detectors"]} == expected_detectors
    assert {ds["id"] for ds in data["datasets"]} == set(_SOURCES)
    assert len(data["odds"]["summary"]) > 10
    assert len(data["drift"]["summary"]) > 10
    assert len(data["univariate"]["nab"]) > 10
    assert set(data["comparisons"].keys()) == {
        "pyod",
        "river",
        "capymoa",
        "alibi_detect",
        "streamad",
    }
    assert len(data["comparisons_all"]) == 50
    assert {r["library_slug"] for r in data["comparisons_all"]} == {
        "pysad",
        "pyod",
        "river",
        "capymoa",
        "alibi_detect",
        "streamad",
    }
    assert sum(1 for r in data["comparisons_all"] if r["is_pysad"]) == 26
    assert all(r["short_name"] for r in data["comparisons_all"])

    for row in data["odds"]["summary"]:
        assert ":class:" not in row["display_name"]
    for det in data["detectors"]:
        assert ":cite:" not in det["summary"], f"Leaked :cite: in {det['name']}: {det['summary']}"
    for ds in data["datasets"]:
        assert ds["license"]
        assert ds["legal_steps"]
        assert ds["files"]
        assert ds["access_tier"] in {"open_auto", "upstream_only", "agreement_required"}


def test_benchmark_space_files_and_cross_links():
    """Benchmark Space files declare sdk: static, all tabs, links, and zero em/en dashes."""
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    html = (SPACE_DIR / "index.html").read_text(encoding="utf-8")
    assert "sdk: static" in readme
    for tab in ("odds", "drift", "univariate", "compare", "scaling", "selector", "datasets"):
        assert f'data-tab="{tab}"' in html
    assert "<select" not in html
    assert ">Choosing Anomaly Detector<" in html
    assert ">Datasets<" in html
    for target in (
        "https://github.com/selimfirat/pysad",
        "https://pysad.readthedocs.io/en/stable/",
        "selimfirat/pysad-playground",
        "selimfirat-pysad-playground.static.hf.space/notebooks/lab/index.html",
        "https://pysad.readthedocs.io/en/latest/guides/live_dashboard.html",
        "https://pysad.readthedocs.io/en/latest/guides/mcp.html",
    ):
        assert target in html

    forbidden = ("\u2014", "&mdash;", "\u2013", "&ndash;")
    for filename in ("index.html", "README.md", "build_data.py"):
        text = (SPACE_DIR / filename).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in text, f"Found {tok!r} in {filename}"


def test_benchmark_browser_tabs_selector_and_datasets():
    """Browser UI switches tabs, avoids KPI overflow, supports whole-card/box actions, and filters datasets."""
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runner:
        try:
            browser = runner.chromium.launch()
        except playwright.Error:
            try:
                browser = runner.chromium.launch(channel="chrome")
            except playwright.Error:
                pytest.skip("No installed Chromium browser")

        html = (SPACE_DIR / "index.html").read_text(encoding="utf-8")
        payload = json.dumps(build_data.build_benchmark_data())
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(4000)
        page.route(
            "**/*",
            lambda route: (
                route.fulfill(body=html, content_type="text/html")
                if route.request.is_navigation_request()
                else route.fulfill(body=payload, content_type="application/json")
                if route.request.url.endswith("/benchmark_data.json")
                else route.fulfill(body="")
            ),
        )
        page.add_init_script("window.Plotly = {react() {}};")
        page.goto("https://benchmark.test/?tab=selector")
        page.wait_for_function("document.querySelectorAll('#selectorResults .rec-card').length > 1")

        # Verify KPI strip has zero horizontal overflow at both desktop and mobile viewports.
        for vp in ({"width": 1280, "height": 900}, {"width": 390, "height": 844}):
            page.set_viewport_size(vp)
            overflows = page.evaluate(
                """() => Array.from(document.querySelectorAll('.kpi-card, .kpi-val'))
                .filter(el => el.scrollWidth > el.clientWidth + 1)
                .map(el => ({cls: el.className, text: el.textContent, sw: el.scrollWidth, cw: el.clientWidth}))"""
            )
            assert overflows == [], f"KPI overflow at {vp}: {overflows}"
        page.set_viewport_size({"width": 1280, "height": 900})

        # Exercise segmented/chip selector controls and reset action.
        page.locator("#selInputKindTabs [data-value='univariate']").click()
        assert (
            page.locator("#selInputKindTabs [data-value='univariate']").get_attribute(
                "aria-checked"
            )
            == "true"
        )
        page.locator("#selObjectiveTabs [data-value='speed']").click()
        page.locator("#selLatencyChips [data-value='2']").click()
        assert page.locator("#selLatencyReadout").text_content() == "<= 0.5 ms/pt"
        page.locator("#selCalibratorChips [data-value='SPOTProbabilityCalibrator']").click()
        assert "SPOTProbabilityCalibrator" in (
            page.locator("#selPipelineCode").text_content() or ""
        )
        page.locator("#selResetBtn").click()
        assert (
            page.locator("#selInputKindTabs [data-value='multivariate']").get_attribute(
                "aria-checked"
            )
            == "true"
        )
        assert page.locator("#selLatencyReadout").text_content() == "No limit"

        initial_meta = page.locator("#selActiveMeta").text_content()
        second_card = page.locator("#selectorResults .rec-card").nth(1)
        second_card.click()
        assert page.locator("#selActiveMeta").text_content() != initial_meta
        code = page.locator("#selPipelineCode").text_content()
        ast.parse(code)
        assert "fit_score_partial" in code

        # Clicking the whole code box copies its contents and activates visual feedback.
        page.locator("#selPipelineBox").click()
        assert "is-copied" in (page.locator("#selPipelineBox").get_attribute("class") or "")
        assert page.locator("#toast").text_content()

        # Verify summary, matrix segmented tabs, and matrix sorting.
        page.get_by_role("tab", name="ODDS Multivariate", exact=True).click()
        page.wait_for_function("document.querySelectorAll('#oddsSummaryTable tbody tr').length > 0")
        first_det = (
            page.locator("#oddsSummaryTable tbody tr").first.locator("td").first.text_content()
        )
        page.locator("#oddsSummaryTable th[data-sort='mean_auroc']").click()
        assert (
            page.locator("#oddsSummaryTable th[data-sort='mean_auroc']").get_attribute("aria-sort")
            == "ascending"
        )
        sorted_det = (
            page.locator("#oddsSummaryTable tbody tr").first.locator("td").first.text_content()
        )
        assert sorted_det != first_det

        first_matrix_ds = (
            page.locator("#oddsMatrixTable tbody tr").first.locator("td").first.text_content()
        )
        page.locator("#oddsMatrixTable th[data-sort-idx='1']").click()
        assert (
            page.locator("#oddsMatrixTable th[data-sort-idx='1']").get_attribute("aria-sort")
            == "descending"
        )
        sorted_matrix_ds = (
            page.locator("#oddsMatrixTable tbody tr").first.locator("td").first.text_content()
        )
        assert sorted_matrix_ds != first_matrix_ds
        page.locator("#oddsMatrixTabs [data-value='aupr']").click()
        assert (
            page.locator("#oddsMatrixTabs [data-value='aupr']").get_attribute("aria-checked")
            == "true"
        )

        # Cross-Library tab defaults to All libraries (6-library strip + 50 rows) and switches cleanly.
        page.get_by_role("tab", name="Cross-Library", exact=True).click()
        page.wait_for_function(
            "document.querySelectorAll('#compareLibStrip .lib-card').length === 6"
        )
        assert page.locator("#compareTable tbody tr").count() == 50
        for vp in ({"width": 1280, "height": 900}, {"width": 390, "height": 844}):
            page.set_viewport_size(vp)
            strip_overflow = page.evaluate(
                """() => Array.from(document.querySelectorAll('#compareLibStrip .lib-card'))
                .filter(el => el.scrollWidth > el.clientWidth + 1)
                .map(el => el.textContent)"""
            )
            assert strip_overflow == [], f"Lib card overflow at {vp}: {strip_overflow}"
        page.set_viewport_size({"width": 1280, "height": 900})

        page.locator("#compareMetricTabs [data-value='mean_aupr']").click()
        assert (
            page.locator("#compareMetricTabs [data-value='mean_aupr']").get_attribute(
                "aria-checked"
            )
            == "true"
        )
        page.locator("#compareSuiteTabs [data-value='river']").click()
        assert page.locator("#compareLibStrip .lib-card").count() == 2
        assert "river." in (page.locator("#compareTable").text_content() or "").lower()

        # Scaling & Calibration tab hosts dimensionality table, memory table, and calibration filter tabs.
        page.get_by_role("tab", name="Scaling & Calibration", exact=True).click()
        page.wait_for_function(
            "document.querySelectorAll('#dimSummaryTable tbody tr').length === 6"
        )
        assert page.locator("#memTable tbody tr").count() == 3
        page.locator("#calTable th[data-sort]").first.click()
        assert (
            page.locator("#calTable th[data-sort]").first.get_attribute("aria-sort") == "ascending"
        )
        all_cal_rows = page.locator("#calTable tbody tr").count()
        page.locator("#calThresholdTabs [data-value='0.99']").click()
        assert page.locator("#calTable tbody tr").count() < all_cal_rows

        page.get_by_role("tab", name="Datasets", exact=True).click()
        page.wait_for_function(
            "document.querySelectorAll('#datasetCards .dataset-card').length === 13"
        )
        first_file = (
            page.locator("#fileChecksumTable tbody tr").first.locator("td").first.text_content()
        )
        page.locator("#fileChecksumTable th[data-sort='name']").click()
        page.locator("#fileChecksumTable th[data-sort='name']").click()
        assert (
            page.locator("#fileChecksumTable th[data-sort='name']").get_attribute("aria-sort")
            == "descending"
        )
        sorted_file = (
            page.locator("#fileChecksumTable tbody tr").first.locator("td").first.text_content()
        )
        assert sorted_file != first_file

        page.locator("#fileCollectionTabs [data-value='ucr']").click()
        assert "in ucr." in (page.locator("#fileCountMeta").text_content() or "")
        page.locator("#dsTierTabs [data-value='agreement_required']").click()
        assert page.locator("#datasetCards .dataset-card").count() == 2
        ds_copy = page.locator("#datasetCards .copy-box").first
        ds_copy.click()
        assert "is-copied" in (ds_copy.get_attribute("class") or "")

        # Verify ?tab=compare&suite=river and ?tab=scaling deep links.
        page.goto("https://benchmark.test/?tab=compare&suite=river")
        page.wait_for_function("document.querySelectorAll('#compareTable tbody tr').length > 0")
        assert (
            page.locator("#compareSuiteTabs [data-value='river']").get_attribute("aria-checked")
            == "true"
        )
        assert "river." in (page.locator("#compareTable").text_content() or "").lower()

        page.goto("https://benchmark.test/?tab=scaling")
        page.wait_for_function(
            "document.querySelectorAll('#dimSummaryTable tbody tr').length === 6"
        )
        assert (
            page.get_by_role("tab", name="Scaling & Calibration", exact=True).get_attribute(
                "aria-selected"
            )
            == "true"
        )
        browser.close()
