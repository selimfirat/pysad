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
    for tab in ("odds", "drift", "univariate", "compare", "selector", "datasets"):
        assert f'data-tab="{tab}"' in html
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

        # Verify summary, matrix, and plain calibration tables are all sortable.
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

        page.get_by_role("tab", name="Cross-Library & Scaling", exact=True).click()
        page.wait_for_function("document.querySelectorAll('#calTable tbody tr').length > 0")
        page.locator("#calTable th[data-sort]").first.click()
        assert (
            page.locator("#calTable th[data-sort]").first.get_attribute("aria-sort") == "ascending"
        )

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

        page.locator("#dsTierFilter").select_option("agreement_required")
        assert page.locator("#datasetCards .dataset-card").count() == 2
        ds_copy = page.locator("#datasetCards .copy-box").first
        ds_copy.click()
        assert "is-copied" in (ds_copy.get_attribute("class") or "")

        # Verify ?tab=compare&suite=river selects the requested comparison library.
        page.goto("https://benchmark.test/?tab=compare&suite=river")
        page.wait_for_function("document.querySelectorAll('#compareTable tbody tr').length > 0")
        assert page.locator("#compareSuiteSelect").input_value() == "river"
        assert "river." in (page.locator("#compareTable").text_content() or "").lower()
        browser.close()
