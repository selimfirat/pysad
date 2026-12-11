import json
import queue
import signal
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import pytest

from pysad.live import server


def _args(port: int) -> object:
    import argparse

    return argparse.Namespace(
        source="synthetic",
        max_points=2,
        csv_target=None,
        csv_timestamp=None,
        csv_delimiter=",",
        csv_header=True,
        detector="loda",
        detector_seed=42,
        detector_kwargs={},
        calibrator="conformal",
        calibrator_window=300,
        calibrator_kwargs={},
        threshold=0.95,
        refresh_rate=0.01,
        host="127.0.0.1",
        port=port,
    )


def test_web_dashboard_serves_status_and_html() -> None:
    args = _args(0)
    httpd = server.ThreadingHTTPServer((args.host, args.port), server.SSEHandler)
    port = httpd.server_address[1]
    http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    http_thread.start()
    stream_thread = threading.Thread(target=server.stream_worker, args=(args,), daemon=True)
    stream_thread.start()

    try:
        for _ in range(100):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/status", timeout=1
                ) as response:
                    status = json.loads(response.read().decode())
                break
            except Exception:
                pass
        else:  # pragma: no cover - server failed to start
            raise AssertionError("web dashboard did not start")

        assert status["running"] is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as response:
            html = response.read().decode()
        assert "PySAD Live Anomaly Detection" in html
    finally:
        server.STATE.running = False
        httpd.shutdown()
        httpd.server_close()


def test_sse_events_endpoint_sends_metadata() -> None:
    args = _args(0)
    httpd = server.ThreadingHTTPServer((args.host, args.port), server.SSEHandler)
    port = httpd.server_address[1]
    http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    http_thread.start()
    stream_thread = threading.Thread(target=server.stream_worker, args=(args,), daemon=True)
    stream_thread.start()

    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1)
                break
            except Exception:
                pass
        else:  # pragma: no cover - server failed to start
            raise AssertionError("web dashboard did not start")

        # Wait for the background stream worker to attach detector and calibrator.
        for _ in range(100):
            if server.STATE.running:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - stream worker failed to start
            raise AssertionError("stream worker did not start")

        # The SSE handler writes the initial metadata before entering its loop.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=5) as response:
            assert response.status == 200
            found_metadata = False
            for line in response:
                line = line.decode().strip()
                if line.startswith("data: "):
                    payload = json.loads(line[len("data: ") :])
                    if "detector_name" in payload:
                        found_metadata = True
                        break
            assert found_metadata, "no SSE metadata received"
    finally:
        server.STATE.running = False
        httpd.shutdown()
        httpd.server_close()


def test_sse_events_receives_broadcast_data() -> None:
    """Test that the SSE /events endpoint writes broadcast data points to the client."""
    orig_running = server.STATE.running
    orig_clients = set(server.STATE.clients)
    orig_history = list(server.STATE.history)

    try:
        server.STATE.running = True
        server.STATE.history.clear()
        server.STATE.clients.clear()

        args = _args(0)
        httpd = server.ThreadingHTTPServer((args.host, args.port), server.SSEHandler)
        port = httpd.server_address[1]
        http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        http_thread.start()
        try:
            response = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=11)
            try:
                # Wait until the handler has registered its client queue.
                for _ in range(200):
                    if server.STATE.clients:
                        break
                    time.sleep(0.05)
                else:
                    raise AssertionError("no SSE client registered")

                # Broadcast while the handler is waiting on its queue. The handler
                # then writes the data point, covering the success path of the loop.
                server.broadcast({"step": 1, "score": 0.5, "calibrated_score": 0.5})

                deadline = time.time() + 10
                saw_broadcast = False
                for line in response:
                    line = line.decode().strip()
                    if line.startswith("data: "):
                        try:
                            payload = json.loads(line[len("data: ") :])
                        except json.JSONDecodeError:
                            continue
                        if "step" in payload:
                            saw_broadcast = True
                            break
                    if time.time() > deadline:
                        break
                assert saw_broadcast, "no SSE broadcast data received"
            finally:
                # Let the handler exit its queue wait before closing/shutting down.
                server.STATE.running = False
                response.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        server.STATE.running = orig_running
        server.STATE.clients.clear()
        server.STATE.clients.update(orig_clients)
        server.STATE.history.clear()
        server.STATE.history.extend(orig_history)


def test_web_dashboard_history_404_and_broadcast(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("f1,f2\n0.1,0.2\n0.3,0.4\n0.5,0.6\n", encoding="utf-8")
    args = _args(0)
    args.source = str(csv_path)
    args.detector = "half_space_trees"
    args.max_points = 3

    server.STATE.history.clear()
    server.STATE.max_history = 2
    try:
        server.stream_worker(args)
        assert len(server.STATE.history) == 2

        httpd = server.ThreadingHTTPServer((args.host, 0), server.SSEHandler)
        port = httpd.server_address[1]
        http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        http_thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/history", timeout=2) as resp:
                hist = json.loads(resp.read().decode())
            assert len(hist) == 2

            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/nonexistent", timeout=2)
            assert exc.value.code == 404
        finally:
            httpd.shutdown()
            httpd.server_close()

        q_ok: queue.Queue[dict[str, int]] = queue.Queue(maxsize=2)
        q_full: queue.Queue[dict[str, int]] = queue.Queue(maxsize=1)
        q_full.put_nowait({"step": 0})
        server.STATE.clients.update({q_ok, q_full})
        server.broadcast({"step": 1})
        assert q_ok.get_nowait() == {"step": 1}
        server.STATE.clients.discard(q_ok)
        server.STATE.clients.discard(q_full)
    finally:
        server.STATE.history.clear()
        server.STATE.max_history = 500


def test_sse_heartbeat_when_no_data() -> None:
    """Test SSE handler sends a heartbeat when no data is broadcast."""
    # Save original state
    orig_detector = server.STATE.detector
    orig_calibrator = server.STATE.calibrator
    orig_args = server.STATE.args
    orig_running = server.STATE.running
    orig_history = list(server.STATE.history)
    orig_clients = set(server.STATE.clients)

    try:
        # No detector or calibrator: the metadata block is skipped.
        server.STATE.detector = None
        server.STATE.calibrator = None
        server.STATE.args = None
        server.STATE.running = True
        server.STATE.history.clear()
        server.STATE.history.append({"step": 1})
        server.STATE.clients.clear()

        args = _args(0)
        httpd = server.ThreadingHTTPServer((args.host, args.port), server.SSEHandler)
        port = httpd.server_address[1]
        http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        http_thread.start()
        try:
            saw_heartbeat = False
            deadline = time.time() + 6
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=7) as response:
                for line in response:
                    line = line.decode().strip()
                    if line == ": heartbeat":
                        saw_heartbeat = True
                        break
                    if time.time() > deadline:
                        break
            assert saw_heartbeat, "no heartbeat received"
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        server.STATE.running = orig_running
        server.STATE.detector = orig_detector
        server.STATE.calibrator = orig_calibrator
        server.STATE.args = orig_args
        server.STATE.history.clear()
        server.STATE.history.extend(orig_history)
        server.STATE.clients.clear()
        server.STATE.clients.update(orig_clients)


def test_stream_worker_csv_target_and_timestamp(tmp_path) -> None:
    """Test stream_worker passes csv target and timestamp columns through."""
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("ts,f1,f2,target\n0.0,1.0,2.0,0\n1.0,3.0,4.0,1\n", encoding="utf-8")

    # Save original state
    orig_detector = server.STATE.detector
    orig_calibrator = server.STATE.calibrator
    orig_args = server.STATE.args
    orig_running = server.STATE.running
    orig_history = list(server.STATE.history)
    orig_step = server.STATE.step

    try:
        args = _args(0)
        args.source = str(csv_path)
        args.max_points = 2
        args.csv_target = "target"
        args.csv_timestamp = "ts"
        server.STATE.running = True
        server.STATE.history.clear()
        server.stream_worker(args)
        assert server.STATE.detector is not None
        assert server.STATE.calibrator is not None
    finally:
        server.STATE.detector = orig_detector
        server.STATE.calibrator = orig_calibrator
        server.STATE.args = orig_args
        server.STATE.running = orig_running
        server.STATE.history.clear()
        server.STATE.history.extend(orig_history)
        server.STATE.step = orig_step


def test_stream_worker_rate_control_sleeps(monkeypatch) -> None:
    """Test stream_worker sleeps when behind the target refresh rate."""
    slept = []

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(server.time, "sleep", fake_sleep)

    args = _args(0)
    args.max_points = 2
    args.refresh_rate = 5.0

    # Save original state
    orig_running = server.STATE.running
    orig_history = list(server.STATE.history)

    try:
        server.STATE.running = True
        server.STATE.history.clear()
        server.stream_worker(args)
        assert server.STATE.running is False
        assert len(slept) >= 1, "expected rate control sleep to be called"
    finally:
        server.STATE.running = orig_running
        server.STATE.history.clear()
        server.STATE.history.extend(orig_history)


def test_stream_worker_uses_provided_random_state() -> None:
    """Test stream_worker skips seeding when random_state is already in kwargs."""
    # Covers the false branch of line 675: random_state already provided.
    args = _args(0)
    args.detector_kwargs = {"random_state": 7}
    args.max_points = 2

    # Save original state
    orig_detector = server.STATE.detector
    orig_calibrator = server.STATE.calibrator
    orig_args = server.STATE.args
    orig_running = server.STATE.running
    orig_history = list(server.STATE.history)
    orig_step = server.STATE.step

    try:
        server.STATE.running = True
        server.STATE.history.clear()
        server.stream_worker(args)
        assert server.STATE.detector is not None
        assert server.STATE.detector.random_state == 7
        assert server.STATE.calibrator is not None
    finally:
        server.STATE.detector = orig_detector
        server.STATE.calibrator = orig_calibrator
        server.STATE.args = orig_args
        server.STATE.running = orig_running
        server.STATE.history.clear()
        server.STATE.history.extend(orig_history)
        server.STATE.step = orig_step


def test_run_server(monkeypatch) -> None:
    """Test run_server starts the stream and server, then shuts down."""
    args = _args(0)
    args.max_points = 2

    started = []
    captured_handler: dict = {}

    class FakeServer:
        def __init__(self, address, handler) -> None:
            started.append((address, handler))

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            # No-op stub for ThreadingHTTPServer.server_close in unit test.
            return

        def shutdown(self) -> None:
            # No-op stub for ThreadingHTTPServer.shutdown in unit test.
            return

    class FakeThread:
        def __init__(self, target=None, args=(), daemon=False) -> None:
            # No-op stub capturing Thread construction in unit test.
            return

        def start(self) -> None:
            # No-op stub avoiding background thread launch in unit test.
            return

    monkeypatch.setattr(server, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(
        server.signal,
        "signal",
        lambda signum, handler: captured_handler.setdefault(signum, handler),
    )
    monkeypatch.setattr(server.threading, "Thread", FakeThread)

    assert server.run_server(args) == 0
    assert len(started) == 1
    assert server.STATE.running is False

    # Invoke the installed signal handler to cover its body (lines 778-780).
    handler = captured_handler.get(signal.SIGINT)
    assert handler is not None
    handler(signal.SIGINT, None)
    assert server.STATE.running is False


def test_stream_worker_applies_detector_and_calibrator_kwargs() -> None:
    """Test stream_worker initializes detector and calibrator from dict kwargs."""
    args = _args(0)
    args.detector_kwargs = {"num_bins": 5}
    args.calibrator_kwargs = {"window_size": 10}
    args.max_points = 2

    orig_detector = server.STATE.detector
    orig_calibrator = server.STATE.calibrator
    orig_args = server.STATE.args
    orig_running = server.STATE.running
    orig_history = list(server.STATE.history)
    orig_step = server.STATE.step

    try:
        server.STATE.running = True
        server.STATE.history.clear()
        server.stream_worker(args)
        assert server.STATE.detector is not None
        assert server.STATE.detector.n_bins == 5
        assert server.STATE.detector.random_state == 42
        assert server.STATE.calibrator is not None
        assert server.STATE.calibrator.window_size == 10
        assert args.detector_kwargs == {"num_bins": 5}
        assert args.calibrator_kwargs == {"window_size": 10}
    finally:
        server.STATE.detector = orig_detector
        server.STATE.calibrator = orig_calibrator
        server.STATE.args = orig_args
        server.STATE.running = orig_running
        server.STATE.history.clear()
        server.STATE.history.extend(orig_history)
        server.STATE.step = orig_step


def test_cli_web_mode_passes_parsed_kwargs_to_stream_worker(monkeypatch) -> None:
    """Test pysad-live --web forwards parsed dict kwargs into server.stream_worker."""
    from pysad.live import cli

    orig_detector = server.STATE.detector
    orig_calibrator = server.STATE.calibrator
    orig_args = server.STATE.args
    orig_running = server.STATE.running
    orig_history = list(server.STATE.history)
    orig_step = server.STATE.step

    def fake_run_server(args: object) -> int:
        server.stream_worker(args)
        return 0

    monkeypatch.setattr(server, "run_server", fake_run_server)

    try:
        rc = cli.main(
            [
                "--web",
                "--max-points",
                "2",
                "--refresh-rate",
                "0",
                "--detector-kwargs",
                '{"num_bins": 5}',
                "--calibrator-kwargs",
                '{"window_size": 10}',
            ]
        )
        assert rc == 0
        assert server.STATE.detector is not None
        assert server.STATE.detector.n_bins == 5
        assert server.STATE.calibrator is not None
        assert server.STATE.calibrator.window_size == 10
    finally:
        server.STATE.detector = orig_detector
        server.STATE.calibrator = orig_calibrator
        server.STATE.args = orig_args
        server.STATE.running = orig_running
        server.STATE.history.clear()
        server.STATE.history.extend(orig_history)
        server.STATE.step = orig_step


def test_concurrent_events_and_status_respond() -> None:
    """Test /api/status responds while an /events SSE client stays connected."""
    args = _args(0)
    server.STATE.running = True
    server.STATE.detector = None
    server.STATE.calibrator = None
    server.STATE.args = None
    server.STATE.history.clear()
    server.STATE.clients.clear()

    response = None
    httpd = server.ThreadingHTTPServer((args.host, args.port), server.SSEHandler)
    port = httpd.server_address[1]
    http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    http_thread.start()

    try:
        response = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=5)
        for _ in range(200):
            if len(server.STATE.clients) > 0:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - client failed to register
            raise AssertionError("no SSE client registered")

        # ThreadingHTTPServer serves /api/status on its own thread, so it must not
        # block behind the SSE connection waiting on its client queue.
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/status", timeout=2
        ) as status_response:
            status = json.loads(status_response.read().decode())
        assert status["running"] is True
    finally:
        server.STATE.running = False
        if response is not None:
            response.close()
        httpd.shutdown()
        httpd.server_close()


def test_sse_handler_exits_on_client_disconnect() -> None:
    """Test an SSE client disconnect removes itself from STATE.clients."""
    args = _args(0)
    server.STATE.running = True
    server.STATE.history.clear()
    server.STATE.clients.clear()

    response = None
    httpd = server.ThreadingHTTPServer((args.host, args.port), server.SSEHandler)
    port = httpd.server_address[1]
    http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    http_thread.start()

    try:
        response = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=5)
        for _ in range(200):
            if len(server.STATE.clients) > 0:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - client failed to register
            raise AssertionError("no SSE client registered")

        assert len(server.STATE.clients) >= 1

        # Disconnect the client. BrokenPipeError or ConnectionResetError must exit
        # the handler loop cleanly and discard the client queue.
        response.close()
        response = None

        for _ in range(200):
            if len(server.STATE.clients) == 0:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - client failed to unregister
            raise AssertionError("SSE client was not removed on disconnect")

        assert len(server.STATE.clients) == 0
    finally:
        server.STATE.running = False
        if response is not None:
            response.close()
        httpd.shutdown()
        httpd.server_close()


def test_sse_client_queue_bounded_by_max_history() -> None:
    """Test SSE client queues are capped at max_history and broadcast stays non-blocking."""
    args = _args(0)
    server.STATE.running = True
    server.STATE.history.clear()
    server.STATE.clients.clear()
    server.STATE.max_history = 3

    response = None
    httpd = server.ThreadingHTTPServer((args.host, args.port), server.SSEHandler)
    port = httpd.server_address[1]
    http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    http_thread.start()

    try:
        response = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=5)
        for _ in range(200):
            if len(server.STATE.clients) > 0:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - client failed to register
            raise AssertionError("no SSE client registered")

        client_queue = next(iter(server.STATE.clients))
        assert client_queue.maxsize == server.STATE.max_history

        # Broadcast well beyond the queue capacity. put_nowait drops overflow so the
        # queue never grows beyond max_history and broadcast never blocks.
        large = {"step": 0, "features": [0.0] * 100}
        for _ in range(100):
            server.broadcast(large)

        assert client_queue.qsize() <= server.STATE.max_history
    finally:
        server.STATE.running = False
        if response is not None:
            response.close()
        httpd.shutdown()
        httpd.server_close()


def test_signal_handler_shutdown_does_not_deadlock(monkeypatch) -> None:
    """Test the SIGINT handler stops run_server without deadlocking on shutdown."""
    args = _args(0)
    args.max_points = 1
    args.refresh_rate = 0

    serve_started = threading.Event()
    shutdown_release = threading.Event()

    class FakeServer:
        def __init__(self, address: Any, handler: Any) -> None:
            pass

        def serve_forever(self) -> None:
            serve_started.set()
            shutdown_release.wait(timeout=10)

        def server_close(self) -> None:
            pass

        def shutdown(self) -> None:
            shutdown_release.set()

    captured: dict = {}

    def fake_signal(signum: int, handler: Any) -> None:
        captured[signum] = handler

    monkeypatch.setattr(server, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(server.signal, "signal", fake_signal)

    result: list = []

    def run() -> None:
        result.append(server.run_server(args))

    server_thread = threading.Thread(target=run, daemon=True)
    server_thread.start()

    assert serve_started.wait(timeout=10), "serve_forever did not start"

    handler = captured.get(signal.SIGINT)
    assert handler is not None, "SIGINT handler was not installed"
    handler(signal.SIGINT, None)

    server_thread.join(timeout=10)
    assert not server_thread.is_alive(), "run_server deadlocked on shutdown"
    assert server.STATE.running is False
    assert len(result) == 1
    assert result[0] == 0
