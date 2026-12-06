"""Browser tests for the unified PySAD Space without downloading the WebAssembly runtime."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import pytest

from spaces.pysad_space import build_data, engine

SPACE_DIR = Path(__file__).resolve().parents[1] / "spaces" / "pysad_space"


@pytest.fixture(scope="module")
def browser():
    """Use an existing browser when Playwright is available."""
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runner:
        try:
            instance = runner.chromium.launch()
        except playwright.Error:
            try:
                instance = runner.chromium.launch(channel="chrome")
            except playwright.Error:
                pytest.skip("No installed Chromium browser")
        yield instance
        instance.close()


@pytest.fixture(scope="module")
def payload():
    """Use real engine output for worker responses."""
    return engine.run_playground_json(
        stream_name=engine.STREAM_SYNTHETIC,
        detectors=["LODA"],
        calibrator_name=engine.CALIBRATOR_CONFORMAL,
        max_points=300,
    )


@pytest.fixture(scope="module")
def benchmark_payload():
    """Build real benchmark_data.json payload once for browser tests."""
    return json.dumps(build_data.build_benchmark_data())


@pytest.fixture
def page(browser, payload, benchmark_payload):
    """Load the unified page with local worker, benchmark data, and clipboard substitutes."""
    html = (SPACE_DIR / "index.html").read_text(encoding="utf-8")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.set_default_timeout(4000)

    def handle_route(route):
        url = route.request.url
        if route.request.is_navigation_request():
            if "/notebooks/lab/" in url:
                route.fulfill(
                    body="<!DOCTYPE html><html><body>JupyterLite stub</body></html>",
                    content_type="text/html",
                )
            else:
                route.fulfill(body=html, content_type="text/html")
        elif url.endswith("/benchmark_data.json"):
            route.fulfill(body=benchmark_payload, content_type="application/json")
        else:
            route.fulfill(body="")

    page.route("**/*", handle_route)
    page.add_init_script(
        """
        window.Plotly = {react(element) { if (element) element.on = () => {}; }};
        window.requests = [];
        window.copied = null;
        Object.defineProperty(navigator, 'clipboard', {
          value: {writeText: async text => { window.copied = text; }}
        });
        window.Worker = class {
          postMessage(request) {
            window.requests.push(request);
            setTimeout(() => this.onmessage({data: {
              id: request.id,
              result: request.method === 'evaluate' ? PAYLOAD : null
            }}), 0);
          }
        };
        """.replace("PAYLOAD", payload)
    )
    yield page
    page.close()


def test_benchmarks_selector_notebooks_datasets_and_harmonization(page):
    """All unified tabs work cleanly and Choosing Anomaly Detector harmonizes with Playground."""
    page.goto("https://space.test/?tab=selector")
    page.wait_for_function("document.querySelectorAll('#selectorResults .rec-card').length > 1")

    # Verify KPI strip has zero horizontal overflow at both desktop and mobile viewports.
    page.get_by_role("tab", name="Benchmarks", exact=True).click()
    for vp in ({"width": 1280, "height": 900}, {"width": 390, "height": 844}):
        page.set_viewport_size(vp)
        overflows = page.evaluate(
            """() => Array.from(document.querySelectorAll('.kpi-card, .kpi-val'))
            .filter(el => el.scrollWidth > el.clientWidth + 1)
            .map(el => ({cls: el.className, text: el.textContent, sw: el.scrollWidth, cw: el.clientWidth}))"""
        )
        assert overflows == [], f"KPI overflow at {vp}: {overflows}"
    page.set_viewport_size({"width": 1280, "height": 900})

    # Verify summary, matrix, and calibration tables are sortable.
    page.wait_for_function("document.querySelectorAll('#oddsSummaryTable tbody tr').length > 0")
    first_det = page.locator("#oddsSummaryTable tbody tr").first.locator("td").first.text_content()
    page.locator("#oddsSummaryTable th[data-sort='mean_auroc']").click()
    assert (
        page.locator("#oddsSummaryTable th[data-sort='mean_auroc']").get_attribute("aria-sort")
        == "ascending"
    )
    sorted_det = page.locator("#oddsSummaryTable tbody tr").first.locator("td").first.text_content()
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

    page.get_by_role("tab", name="Cross-Library", exact=True).click()
    page.wait_for_function("document.querySelectorAll('#compareLibStrip .lib-card').length === 6")
    assert page.locator("#compareSuiteSelect").input_value() == "all"
    page.locator("#compareMetricSelect").select_option("mean_aupr")
    assert "Mean AUPR" in (page.locator("#compareTable").text_content() or "")

    page.get_by_role("tab", name="Scaling & Calibration", exact=True).click()
    page.wait_for_function("document.querySelectorAll('#calTable tbody tr').length > 0")
    assert page.locator("#dimSummaryTable tbody tr").count() > 0
    page.locator("#calTable th[data-sort]").first.click()
    assert page.locator("#calTable th[data-sort]").first.get_attribute("aria-sort") == "ascending"

    # Choosing Anomaly Detector: card selection, code copy, and Playground handoff.
    page.locator(".nav-tab[data-tab='selector']").click()
    initial_meta = page.locator("#selActiveMeta").text_content()
    second_card = page.locator("#selectorResults .rec-card").nth(1)
    second_card.click()
    assert page.locator("#selActiveMeta").text_content() != initial_meta
    code = page.locator("#selPipelineCode").text_content()
    ast.parse(code)
    assert "fit_score_partial" in code

    page.locator("#selPipelineBox").click()
    assert "is-copied" in (page.locator("#selPipelineBox").get_attribute("class") or "")
    assert page.locator("#toast").text_content()

    # Clicking "Test in Playground" on a detector card hands off into the Playground tab and boots worker.
    target_det = page.locator("#selectorResults [data-sel-test]").first.get_attribute(
        "data-sel-test"
    )
    page.locator("#selectorResults [data-sel-test]").first.click()
    page.wait_for_function("window.__pysadPlaygroundReady")
    options = page.evaluate("window.requests.find(r => r.method === 'evaluate').options")
    assert options["detectors"] == [target_det]
    assert page.locator("#tab-playground").is_visible()

    # Sidebar bridge returns smoothly to Choosing Anomaly Detector.
    page.locator("#pgOpenSelectorBtn").click()
    assert page.locator("#tab-selector").is_visible()

    # Notebooks tab lazy-loads JupyterLite iframe and switches between notebooks.
    page.locator(".nav-tab[data-tab='notebooks']").click()
    assert "nyc_taxi_alerts.ipynb" in (page.locator("#notebooksFrame").get_attribute("src") or "")
    page.locator(".notebook-card[data-nb='quickstart.ipynb']").click()
    assert "quickstart.ipynb" in (page.locator("#notebooksFrame").get_attribute("src") or "")

    # Datasets tab renders all 13 collections, filters, and copies snippets.
    page.locator(".nav-tab[data-tab='datasets']").click()
    page.wait_for_function("document.querySelectorAll('#datasetCards .dataset-card').length === 13")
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

    # Verify ?tab=compare&suite=river and ?tab=scaling deep links work.
    page.goto("https://space.test/?tab=scaling")
    assert page.locator("#subtab-scaling").is_visible()
    page.goto("https://space.test/?tab=compare&suite=river")
    page.wait_for_function("document.querySelectorAll('#compareTable tbody tr').length > 0")
    assert page.locator("#compareSuiteSelect").input_value() == "river"
    assert "river." in (page.locator("#compareTable").text_content() or "").lower()

    # Theme toggle cycles cleanly.
    page.locator("#themeToggleBtn").click()
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "light"
    page.locator("#themeToggleBtn").click()
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"


def test_shared_feature_reaches_worker_and_restores_control(page):
    """A shared feature controls scoring and remains selected after results load."""
    page.goto("https://space.test/?tab=playground&feature=sensor_3&detectors=LODA&threshold=0.970")
    page.wait_for_function("window.__pysadPlaygroundReady")
    options = page.evaluate("window.requests.find(r => r.method === 'evaluate').options")
    assert options["primary_feature_name"] == "sensor_3"
    assert options["detectors"] == ["LODA"]
    assert options["threshold"] == 0.970
    assert page.locator("#featureSelect").input_value() == "sensor_3"


@pytest.mark.parametrize("injected", ["{bad", "null", "{}", "[null]", '[{"index": "bad"}]'])
def test_invalid_shared_injections_do_not_stop_startup(page, injected):
    """Invalid injection parameters leave the page ready with no injections."""
    page.goto("https://space.test/?tab=playground&" + urlencode({"injected": injected}))
    page.wait_for_function("window.__pysadPlaygroundReady")
    options = page.evaluate("window.requests.find(r => r.method === 'evaluate').options")
    assert options["injected"] == []


def test_copy_pipeline_and_share_csv_settings(page):
    """CSV bytes stay local while the copy buttons expose code and settings."""
    page.goto("https://space.test/?tab=playground&detectors=LODA")
    page.wait_for_function("window.__pysadPlaygroundReady")
    page.locator("#streamSelect").select_option("Upload CSV")
    csv_bytes = b"cpu,label\n" + b"0.2,0\n" * 40
    page.locator("#csvFileInput").set_input_files(
        {"name": "private.csv", "mimeType": "text/csv", "buffer": csv_bytes}
    )
    page.wait_for_function("window.requests.some(r => r.csvBytes?.length > 0)")
    uploaded = page.evaluate(
        "Array.from(window.requests.find(r => r.csvBytes?.length > 0).csvBytes)"
    )
    assert bytes(uploaded) == csv_bytes
    page.get_by_role("button", name="Copy Python pipeline", exact=True).click()
    assert page.evaluate("window.copied") == page.locator("#pipelineCode").text_content()
    assert "fit_score_partial" in page.evaluate("window.copied")
    page.locator("#metricsTable th[data-sort='auroc']").click()
    assert (
        page.locator("#metricsTable th[data-sort='auroc']").get_attribute("aria-sort")
        == "descending"
    )
    page.get_by_role("button", name="Copy share link", exact=True).click()
    link = page.evaluate("window.copied")
    params = parse_qs(urlparse(link).query)
    assert params["tab"] == ["playground"]
    assert params["stream"] == ["Upload CSV"]
    assert params["detectors"] == ["LODA"]
    assert "private.csv" not in link
    assert "cpu" not in link


def test_share_link_restores_experiment_settings(page):
    """Copying and reopening a link keeps the selected experiment settings."""
    settings = {
        "detectors": "LODA",
        "calibrator": engine.CALIBRATOR_SPOT,
        "threshold": "0.970",
        "calWindow": "400",
        "points": "800",
        "feature": "sensor_2",
        "injected": '[{"index":250,"feature_idx":1,"magnitude_sigma":7}]',
        "inspect": "250",
    }
    page.goto("https://space.test/?" + urlencode(settings))
    page.wait_for_function("window.__pysadPlaygroundReady")
    original = page.evaluate("window.requests.find(r => r.method === 'evaluate').options")
    page.locator("#copyLinkBtn").click()
    page.wait_for_function("window.copied !== null")
    shared_url = page.evaluate("window.copied")
    page.goto(shared_url)
    page.wait_for_function("window.__pysadPlaygroundReady")
    restored = page.evaluate("window.requests.find(r => r.method === 'evaluate').options")
    assert restored == original
    assert restored["primary_feature_name"] == "sensor_2"
    assert restored["injected"] == [{"index": 250, "feature_idx": 1, "magnitude_sigma": 7}]


def test_dynamic_url_detector_is_supported_in_browser(page):
    """Any auto-discovered PySAD detector passed via ?detectors= is added and selected."""
    page.goto("https://space.test/?detectors=SDOstream")
    page.wait_for_function("window.__pysadPlaygroundReady")
    options = page.evaluate("window.requests.find(r => r.method === 'evaluate').options")
    assert options["detectors"] == ["SDOstream"]
    assert page.locator('#detectorGroup input[value="SDOstream"]').is_checked()


def test_combined_playground_split_buttons_sync_tray(page):
    """Split Playground buttons toggle the shared selection bar across Benchmarks and Selector."""
    page.goto("https://space.test/?tab=benchmarks")
    page.wait_for_function("document.querySelectorAll('#oddsSummaryTable .pg-split').length > 0")

    assert page.locator("#playgroundTrayBar").is_visible()
    add_btn = page.locator("#oddsSummaryTable .pg-split-toggle[aria-pressed='false']").first
    det_name = add_btn.get_attribute("data-tray-det")
    assert det_name
    assert add_btn.text_content() == "+"

    add_btn.click()
    toggled = page.locator(f"#oddsSummaryTable .pg-split-toggle[data-tray-det='{det_name}']")
    assert toggled.get_attribute("aria-pressed") == "true"
    assert toggled.text_content() == "\u2713"
    assert det_name in (page.locator("#trayChips").text_content() or "")

    # Removing the chip from the shared bar syncs the Benchmarks table button state.
    page.locator(f"#trayChips [data-remove-det='{det_name}']").click()
    assert toggled.get_attribute("aria-pressed") == "false"
    assert toggled.text_content() == "+"

    # Selector cards share the same bar and toggle cleanly between "+ Add" and "✓ Added".
    page.locator(".nav-tab[data-tab='selector']").click()
    page.wait_for_function("document.querySelectorAll('#selectorResults .pg-split').length > 0")
    assert page.locator("#playgroundTrayBar").is_visible()
    sel_add = page.locator("#selectorResults .pg-split-toggle[aria-pressed='false']").first
    sel_det = sel_add.get_attribute("data-sel-compare")
    assert sel_det
    assert sel_add.text_content() == "+ Add"
    sel_add.click()
    sel_toggled = page.locator(f"#selectorResults .pg-split-toggle[data-sel-compare='{sel_det}']")
    assert sel_toggled.get_attribute("aria-pressed") == "true"
    assert sel_toggled.text_content() == "\u2713 Added"

    # Opening Playground hides the external selection bar.
    page.locator("#trayOpenPlaygroundBtn").click()
    assert page.locator("#tab-playground").is_visible()
    assert not page.locator("#playgroundTrayBar").is_visible()


def test_real_world_domain_presets_and_one_click_copy(page):
    """Clicking domain preset cards configures Playground, supports deep links, and copies code."""
    page.goto("https://space.test/?preset=fraud")
    page.wait_for_function("window.__pysadPlaygroundReady")
    assert page.locator("#tab-playground").is_visible()
    assert (
        page.locator('#presetCards .preset-card[data-preset="fraud"]').get_attribute("aria-pressed")
        == "true"
    )
    first_opts = page.evaluate("window.requests.find(r => r.method === 'evaluate').options")
    assert first_opts["stream_name"] == engine.STREAM_FRAUD
    assert first_opts["detectors"] == ["LocalOutlierProbability", "RSHash", "LODA"]

    # Switch via 1-click preset card to Spacecraft Telemetry (SPOT calibrator).
    page.locator('#presetCards .preset-card[data-preset="spacecraft"]').click()
    page.wait_for_function(
        "window.requests.some(r => r.method === 'evaluate' && r.options.stream_name.includes('Spacecraft'))"
    )
    sc_opts = page.evaluate("window.requests.filter(r => r.method === 'evaluate').at(-1).options")
    assert sc_opts["stream_name"] == engine.STREAM_SPACECRAFT
    assert set(sc_opts["detectors"]) == {"HalfSpaceTrees", "RSHash", "LODA"}
    assert sc_opts["calibrator_name"] == engine.CALIBRATOR_SPOT
    assert (
        page.locator('#presetCards .preset-card[data-preset="spacecraft"]').get_attribute(
            "aria-pressed"
        )
        == "true"
    )

    # 1-click Copy pipeline button in the preset panel copies the active Python snippet.
    page.locator("#presetCopyBtn").click()
    assert page.evaluate("window.copied") == page.locator("#pipelineCode").text_content()
    assert "fit_score_partial" in page.evaluate("window.copied")

    # Verify zero horizontal overflow in preset cards on desktop and mobile.
    for vp in ({"width": 1280, "height": 900}, {"width": 390, "height": 844}):
        page.set_viewport_size(vp)
        overflows = page.evaluate(
            """() => Array.from(document.querySelectorAll('#presetBarPanel, .preset-card'))
            .filter(el => el.scrollWidth > el.clientWidth + 1)
            .map(el => ({id: el.id, preset: el.dataset.preset, sw: el.scrollWidth, cw: el.clientWidth}))"""
        )
        assert overflows == [], f"Preset card overflow at {vp}: {overflows}"
