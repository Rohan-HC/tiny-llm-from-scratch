"""Tests for the Phase 11 computer-use agent loop (no Chrome/OCR/Ollama)."""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request

import pytest
from PIL import Image

from tiny_llm import computer_use as cu
from tiny_llm.computer_use import (
    DEFAULT_MAX_STEPS,
    DOM_ELEMENTS_JS,
    MAX_PROMPT_ELEMENTS,
    TASKS,
    BrowserSession,
    NoOpPolicy,
    OllamaClient,
    OllamaPolicy,
    RandomPolicy,
    RapidOCRBackend,
    build_app_pages,
    build_policy_prompt,
    build_tasks_payload,
    build_verdict,
    char_error_rate,
    clamp_point,
    compare_ocr_to_dom,
    evaluate_ocr_accuracy,
    main,
    map_screenshot_to_viewport,
    parse_action,
    polygon_to_bbox,
    run_computer_use_eval,
    run_task_episode,
    sort_ocr_boxes,
    start_app_server,
    stop_app_server,
    summarize_episodes,
)


# --- fakes -----------------------------------------------------------------


class FakeBrowser:
    """In-memory browser double implementing the BrowserSession interface."""

    def __init__(
        self,
        viewport=(200, 200),
        image_size=(100, 100),
        dom_by_path=None,
        verify_fn=None,
    ):
        self.viewport_size = tuple(viewport)
        self.image_size = tuple(image_size)
        self.dom_by_path = dict(dom_by_path or {})
        self.verify_fn = verify_fn or (lambda js: False)
        self.url = ""
        self.scroll_y = 0
        self.clicks = []
        self.typed = []
        self.scrolls = []
        self.gotos = []
        self.screenshots = 0
        self.dom_calls = 0
        self.on_click = None
        self.on_goto = None

    def goto(self, url):
        self.url = str(url)
        self.scroll_y = 0
        self.gotos.append(self.url)
        if self.on_goto is not None:
            self.on_goto()

    def screenshot_png(self):
        self.screenshots += 1
        buffer = io.BytesIO()
        Image.new("RGB", self.image_size, (255, 255, 255)).save(
            buffer, format="PNG"
        )
        return buffer.getvalue()

    def click(self, x, y):
        self.clicks.append((x, y))
        if self.on_click is not None:
            self.on_click(x, y)

    def type_text(self, text):
        self.typed.append(str(text))

    def scroll(self, dy):
        self.scrolls.append(float(dy))
        self.scroll_y += float(dy)

    def verify(self, js):
        return bool(self.verify_fn(js))

    def dom_elements(self):
        self.dom_calls += 1
        path = urllib.parse.urlparse(self.url).path or "/"
        return list(self.dom_by_path.get(path, []))

    def current_url(self):
        return self.url


class ScriptedPolicy:
    needs_observation = True

    def __init__(self, actions, latency_s=0.01):
        self.actions = [dict(a) for a in actions]
        self.observations = []
        self.latency_s = float(latency_s)

    def act(self, obs):
        self.observations.append(obs)
        if not self.actions:
            return {
                "action": "done",
                "latency_s": self.latency_s,
                "raw": '{"action":"done"}',
                "parse_ok": True,
                "error": None,
            }
        action = dict(self.actions.pop(0))
        action.setdefault("latency_s", self.latency_s)
        action.setdefault("raw", json.dumps(action))
        action.setdefault("parse_ok", action.get("action") != "invalid")
        action.setdefault("error", None)
        return action


def make_ocr(boxes_by_path, latency_s=0.05, scrolled_boxes=None):
    calls = []

    def ocr(image):
        calls.append(image.size)
        return list(boxes_by_path), float(latency_s)

    ocr.calls = calls
    ocr.scrolled_boxes = scrolled_boxes
    return ocr


def box(text, x, y, w=80, h=20, score=0.9):
    return {
        "text": text,
        "score": score,
        "bbox": [x - w / 2, y - h / 2, x + w / 2, y + h / 2],
        "x": float(x),
        "y": float(y),
    }


def dom(text, x, y, w=80, h=20, tag="button"):
    return {
        "text": text,
        "x": float(x),
        "y": float(y),
        "bbox": [x - w / 2, y - h / 2, x + w / 2, y + h / 2],
        "tag": tag,
    }


# --- action parsing --------------------------------------------------------


def test_parse_action_click_variants():
    parsed = parse_action('{"action": "click", "x": 120, "y": 340}')
    assert parsed["action"] == "click"
    assert parsed["x"] == 120.0 and parsed["y"] == 340.0
    assert parsed["parse_ok"] is True
    assert parsed["error"] is None

    fenced = parse_action(
        'Here you go:\n```json\n{"action":"click","x":"15","y":"25.5"}\n```\nDone.'
    )
    assert fenced["action"] == "click"
    assert fenced["x"] == 15.0 and fenced["y"] == 25.5

    think = parse_action(
        '<think>I should click Export Report at (250, 160).</think>\n'
        '{"action":"click","x":250,"y":160}'
    )
    assert think["action"] == "click"
    assert think["x"] == 250.0 and think["y"] == 160.0

    prefixed = parse_action('Action: {"action":"click","x":5,"y":6} thanks')
    assert prefixed["action"] == "click"
    assert prefixed["x"] == 5.0 and prefixed["y"] == 6.0


def test_parse_action_type_scroll_done():
    typed = parse_action('{"action":"type","text":"ada@example.com"}')
    assert typed == {
        "action": "type",
        "text": "ada@example.com",
        "parse_ok": True,
        "error": None,
    }

    scrolled = parse_action('{"action":"scroll","dy":500}')
    assert scrolled["action"] == "scroll"
    assert scrolled["dy"] == 500.0
    assert scrolled["parse_ok"] is True

    delta = parse_action('{"action":"scroll","delta":-300}')
    assert delta["action"] == "scroll"
    assert delta["dy"] == -300.0

    done = parse_action('{"action":"done"}')
    assert done == {"action": "done", "parse_ok": True, "error": None}

    upper = parse_action('{"action":"CLICK","x":1,"y":2}')
    assert upper["action"] == "click"


def test_parse_action_repairs_stray_quote_after_number():
    repaired = parse_action('{"action":"click","x":94","y":190}')
    assert repaired["action"] == "click"
    assert repaired["x"] == 94.0 and repaired["y"] == 190.0
    assert repaired["parse_ok"] is True

    repaired_scroll = parse_action('{"action":"scroll","dy":500"}')
    assert repaired_scroll["action"] == "scroll"
    assert repaired_scroll["dy"] == 500.0

    # A quote in a non-numeric field is not repaired.
    assert parse_action('{"action":"type","text":"hi"}')["action"] == "type"


def test_parse_action_invalid_cases():
    for raw in (
        "",
        "I cannot do that",
        '{"action":"fly","x":1,"y":2}',
        '{"action":"click","x":"abc","y":2}',
        '{"action":"click","x":1}',
        '{"action":"type"}',
        '{"action":"type","text":123}',
        '{"action":"scroll"}',
        '{"action":"scroll","dy":"fast"}',
        '{"action":"click","x":NaN,"y":2}',
        "[1, 2, 3]",
    ):
        parsed = parse_action(raw)
        assert parsed["action"] == "invalid", raw
        assert parsed["parse_ok"] is False
        assert parsed["error"]


# --- coordinate mapping ----------------------------------------------------


def test_coordinate_mapping_identity_scale_and_clamp():
    assert map_screenshot_to_viewport(100, 200, (800, 600), (800, 600)) == (100, 200)
    assert map_screenshot_to_viewport(100, 200, (1600, 1200), (800, 600)) == (50, 100)
    assert map_screenshot_to_viewport(100, 200, (400, 300), (800, 600)) == (200, 400)
    assert map_screenshot_to_viewport(-50, 9999, (800, 600), (800, 600)) == (0, 599)
    assert map_screenshot_to_viewport(100.6, 200.4, (800, 600), (800, 600)) == (101, 200)
    assert map_screenshot_to_viewport(0, 0, (0, 0), (800, 600)) == (0, 0)
    assert clamp_point(10, 20, 100, 50) == (10, 20)
    assert clamp_point(100, 50, 100, 50) == (99, 49)
    assert clamp_point(-1, -1, 100, 50) == (0, 0)
    assert clamp_point(5, 5, 1, 1) == (0, 0)


# --- app pages and tasks ---------------------------------------------------


def test_app_pages_cover_tasks_and_expected_labels():
    pages = build_app_pages()
    assert "/" in pages
    assert len(TASKS) == 8
    ids = [task["id"] for task in TASKS]
    assert len(set(ids)) == len(ids)
    for task in TASKS:
        assert task["start_path"] in pages, task["id"]
        for path in task.get("probe_paths") or [task["start_path"]]:
            assert path in pages, (task["id"], path)
        assert task["goal"]
        assert task["verify_js"]
        assert task["target_texts"]
        assert 1 <= int(task["max_steps"]) <= 8
    assert "Export Report" in pages["/buttons"]
    assert "Email address" in pages["/form"]
    assert "Subscribe" in pages["/form"]
    assert "Banana" in pages["/list"]
    assert "Settings" in pages["/"]
    assert "Dark mode" in pages["/toggle"]
    assert "Confirm Order" in pages["/scroll"]
    assert "Search products" in pages["/search"]
    assert "Download Invoice" in pages["/billing"]
    assert "window.__state" in pages["/"]
    assert "setStatus" in pages["/"]
    assert pages["/scroll"].index("Confirm Order") > pages["/scroll"].index(
        "Order summary"
    )
    # Every task's verify_js references state that the page script defines.
    assert "window.__state.clicked" in pages["/buttons"]
    assert "window.__state.selected" in pages["/list"]
    assert "window.__state.searched" in pages["/search"]
    assert "window.__state.submitted" in pages["/form"]
    assert "dark-mode" in pages["/toggle"]


def test_start_app_server_serves_pages_and_404():
    server, base_url = start_app_server()
    try:
        with urllib.request.urlopen(base_url + "/", timeout=10) as response:
            body = response.read().decode("utf-8")
            assert response.status == 200
            assert "Task Console" in body
        with urllib.request.urlopen(base_url + "/buttons", timeout=10) as response:
            assert "Export Report" in response.read().decode("utf-8")
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(base_url + "/missing", timeout=10)
        assert excinfo.value.code == 404
    finally:
        stop_app_server(server)


# --- OCR helpers -----------------------------------------------------------


def test_polygon_to_bbox_and_sort_ocr_boxes():
    bbox = polygon_to_bbox([[10, 20], [50, 22], [48, 40], [12, 38]])
    assert bbox == (10.0, 20.0, 50.0, 40.0)

    boxes = [
        box("second row right", 300, 100),
        box("first row right", 200, 20),
        box("first row left", 50, 22),
        box("second row left", 40, 98),
        box("   ", 10, 10),
    ]
    ordered = sort_ocr_boxes(boxes)
    assert [b["text"] for b in ordered] == [
        "first row left",
        "first row right",
        "second row left",
        "second row right",
    ]
    assert sort_ocr_boxes([]) == []


def test_char_error_rate_and_compare_ocr_to_dom():
    assert char_error_rate("Export Report", "export report") == 0.0
    assert char_error_rate("Export Report", "Export Report") == 0.0
    assert char_error_rate("Export Report", "Export") > 0.0
    assert char_error_rate("", "") == 0.0
    assert char_error_rate("abc", "") == 1.0

    dom_elements = [
        dom("Export Report", 100, 100, 120, 30),
        dom("Save Draft", 250, 100, 100, 30),
        dom("Missing", 400, 100, 80, 30),
    ]
    boxes = [
        box("Export Report", 100, 100),
        box("Save Draft", 250, 100),
    ]
    metrics = compare_ocr_to_dom(boxes, dom_elements)
    assert metrics["n"] == 3
    assert metrics["exact_match_rate"] == pytest.approx(2 / 3)
    assert metrics["mean_cer"] == pytest.approx(1 / 3)
    by_ref = {r["ref"]: r for r in metrics["records"]}
    assert by_ref["export report"]["exact"] is True
    assert by_ref["missing"]["hyp"] == ""
    assert by_ref["missing"]["cer"] == 1.0

    # A box whose center is outside every DOM element is ignored.
    outside = compare_ocr_to_dom([box("Ghost", 900, 900)], dom_elements)
    assert outside["exact_match_rate"] == 0.0
    assert outside["mean_cer"] == 1.0


# --- prompt and policies ---------------------------------------------------


def test_build_policy_prompt_contents():
    obs = {
        "goal": "Click the button labeled 'Export Report'.",
        "elements": [
            {"text": "Task Console", "x": 120.4, "y": 40.2},
            {"text": 'Say "hi"', "x": 200, "y": 100},
        ],
        "step": 2,
        "max_steps": 8,
        "viewport": (800, 600),
        "history": [
            {
                "action": "click",
                "executed": {"action": "click", "x": 10, "y": 20},
                "result": "clicked at (10, 20)",
            }
        ],
    }
    prompt = build_policy_prompt(obs)
    assert "Goal: Click the button labeled 'Export Report'." in prompt
    assert "Screen: 800x600 pixels. Step 2 of 8." in prompt
    assert '1. "Task Console" @ (120, 40)' in prompt
    assert '2. "Say \'hi\'" @ (200, 100)' in prompt
    assert "Recent actions:" in prompt
    assert "- click (10, 20) -> clicked at (10, 20)" in prompt
    assert '{"action":"click","x":<int>,"y":<int>}' in prompt
    assert '{"action":"type","text":"<text>"}' in prompt
    assert '{"action":"scroll","dy":500}' in prompt
    assert '{"action":"done"}' in prompt
    assert "Rules:" in prompt

    empty = build_policy_prompt(
        {"goal": "g", "elements": [], "step": 1, "max_steps": 8}
    )
    assert "(no elements detected)" in empty
    assert "Recent actions:" not in empty

    many = [
        {"text": f"item {i}", "x": i, "y": i} for i in range(MAX_PROMPT_ELEMENTS + 10)
    ]
    truncated = build_policy_prompt(
        {"goal": "g", "elements": many, "step": 1, "max_steps": 8}
    )
    assert f"{MAX_PROMPT_ELEMENTS}. " in truncated
    assert f"{MAX_PROMPT_ELEMENTS + 1}. " not in truncated


def test_ollama_client_and_policy_with_fake_transport():
    calls = []

    def transport(url, payload, timeout):
        calls.append((url, payload, timeout))
        return {
            "response": '{"action":"click","x":250,"y":160}',
            "eval_count": 14,
            "load_duration": 2_000_000_000,
        }

    client = OllamaClient(
        base_url="http://127.0.0.1:11434/",
        model="qwen3:1.7b",
        timeout=30.0,
        transport=transport,
    )
    policy = OllamaPolicy(client=client, num_predict=64, seed=7)
    out = policy.act(
        {
            "goal": "Click Export Report",
            "elements": [{"text": "Export Report", "x": 250, "y": 160}],
            "step": 1,
            "max_steps": 8,
            "viewport": (800, 600),
            "history": [],
        }
    )
    assert out["action"] == "click"
    assert out["x"] == 250.0 and out["y"] == 160.0
    assert out["parse_ok"] is True
    assert out["model"] == "qwen3:1.7b"
    assert out["eval_count"] == 14
    assert out["latency_s"] >= 0.0
    assert policy.calls == 1 and policy.errors == 0
    assert policy.max_load_duration_s == pytest.approx(2.0)
    assert policy.total_eval_count == 14
    url, payload, timeout = calls[0]
    assert url == "http://127.0.0.1:11434/api/generate"
    assert payload["model"] == "qwen3:1.7b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"]["temperature"] == 0.0
    assert payload["options"]["seed"] == 7
    assert payload["options"]["num_predict"] == 64
    assert timeout == 30.0

    warm = client.warmup(timeout=99.0)
    assert warm["text"] == '{"action":"click","x":250,"y":160}'
    assert calls[-1][2] == 99.0


def test_ollama_policy_handles_transport_errors():
    def failing_transport(url, payload, timeout):
        raise RuntimeError("connection refused")

    client = OllamaClient(transport=failing_transport)
    policy = OllamaPolicy(client=client)
    out = policy.act({"goal": "g", "elements": [], "step": 1, "max_steps": 8})
    assert out["action"] == "invalid"
    assert out["parse_ok"] is False
    assert "ollama error" in out["error"]
    assert policy.errors == 1


def test_noop_and_random_policies_are_deterministic():
    noop = NoOpPolicy()
    assert noop.needs_observation is False
    assert noop.act({})["action"] == "done"

    elements = [
        {"text": "A", "x": 10, "y": 20},
        {"text": "B", "x": 30, "y": 40},
        {"text": "C", "x": 50, "y": 60},
    ]
    obs = {"elements": elements, "goal": "g", "step": 1, "max_steps": 4}
    first = RandomPolicy(seed=123)
    second = RandomPolicy(seed=123)
    actions_a = [first.act(obs) for _ in range(10)]
    actions_b = [second.act(obs) for _ in range(10)]
    assert actions_a == actions_b
    for action in actions_a:
        assert action["action"] in ("click", "done")
        if action["action"] == "click":
            assert (action["x"], action["y"]) in {(10, 20), (30, 40), (50, 60)}
    assert RandomPolicy(seed=1, stop_prob=1.0).act(obs)["action"] == "done"
    assert RandomPolicy(seed=1).act({"elements": []})["action"] == "done"


# --- episode loop ----------------------------------------------------------


def test_run_task_episode_success_maps_coordinates_and_records_history():
    task = {
        "id": "t1",
        "goal": "Click target",
        "start_path": "/buttons",
        "max_steps": 5,
        "verify_js": "ok",
    }
    browser = FakeBrowser(viewport=(200, 200), image_size=(100, 100))
    browser.on_click = lambda x, y: setattr(browser, "clicked", (x, y))
    browser.verify_fn = lambda js: getattr(browser, "clicked", None) == (100, 120)
    policy = ScriptedPolicy(
        [{"action": "click", "x": 50, "y": 60}, {"action": "done"}]
    )
    ocr = make_ocr([box("Target", 50, 60)], latency_s=0.25)
    episode = run_task_episode(
        task, browser, policy, ocr_fn=ocr, base_url="http://app", max_steps=5
    )
    assert episode["success"] is True
    assert episode["steps_used"] == 1
    assert episode["stopped_reason"] == "verified"
    assert episode["task_id"] == "t1"
    assert browser.gotos == ["http://app/buttons"]
    assert browser.clicks == [(100, 120)]
    assert browser.screenshots == 1
    assert ocr.calls == [(100, 100)]
    step = episode["steps"][0]
    assert step["action"] == "click"
    assert step["executed"] == {"action": "click", "x": 100, "y": 120}
    assert step["ocr_latency_s"] == pytest.approx(0.25)
    assert step["llm_latency_s"] == pytest.approx(0.01)
    assert step["num_elements"] == 1
    assert step["verified"] is True
    assert step["parse_ok"] is True
    # The policy saw the OCR element with its center coordinates.
    obs = policy.observations[0]
    assert obs["goal"] == "Click target"
    assert obs["step"] == 1 and obs["max_steps"] == 5
    assert obs["viewport"] == (200, 200)
    assert obs["elements"][0]["text"] == "Target"
    assert obs["history"] == []


def test_run_task_episode_type_scroll_invalid_and_done_unverified():
    task = {
        "id": "t2",
        "goal": "Type and scroll",
        "start_path": "/form",
        "max_steps": 6,
        "verify_js": "never",
    }
    browser = FakeBrowser(viewport=(800, 600), image_size=(800, 600))
    browser.verify_fn = lambda js: False
    policy = ScriptedPolicy(
        [
            {"action": "click", "x": 100, "y": 100},
            {"action": "type", "text": "ada@example.com"},
            {"action": "scroll", "dy": 450.4},
            {"action": "invalid", "parse_ok": False, "error": "no JSON object found"},
            {"action": "done"},
        ]
    )
    ocr = make_ocr([box("Email address", 100, 100)], latency_s=0.1)
    episode = run_task_episode(task, browser, policy, ocr_fn=ocr, max_steps=6)
    assert episode["success"] is False
    assert episode["steps_used"] == 5
    assert episode["stopped_reason"] == "done_unverified"
    assert browser.clicks == [(100, 100)]
    assert browser.typed == ["ada@example.com"]
    assert browser.scrolls == [450.0]
    actions = [step["action"] for step in episode["steps"]]
    assert actions == ["click", "type", "scroll", "invalid", "done"]
    assert episode["steps"][3]["parse_ok"] is False
    assert episode["steps"][3]["executed"] == {"action": "invalid"}
    assert episode["steps"][3]["error"] == "no JSON object found"
    # History passed to the policy accumulates executed actions.
    history = policy.observations[4]["history"]
    assert [item["action"] for item in history] == [
        "click",
        "type",
        "scroll",
        "invalid",
    ]
    assert history[1]["executed"] == {"action": "type", "text": "ada@example.com"}


def test_run_task_episode_max_steps_and_dom_observation_mode():
    task = {
        "id": "t3",
        "goal": "Never verified",
        "start_path": "/list",
        "max_steps": 3,
        "verify_js": "never",
    }
    browser = FakeBrowser(dom_by_path={"/list": [dom("Banana", 40, 80)]})
    browser.verify_fn = lambda js: False
    policy = ScriptedPolicy([{"action": "click", "x": 40, "y": 80}] * 5)
    ocr = make_ocr([box("Banana", 40, 80)])
    episode = run_task_episode(
        task, browser, policy, ocr_fn=ocr, max_steps=3, observation_mode="dom"
    )
    assert episode["success"] is False
    assert episode["steps_used"] == 3
    assert episode["stopped_reason"] == "max_steps"
    assert browser.screenshots == 0
    assert ocr.calls == []
    assert browser.dom_calls == 3
    assert policy.observations[0]["elements"][0]["text"] == "Banana"
    assert browser.clicks == [(40, 80), (40, 80), (40, 80)]

    with pytest.raises(ValueError):
        run_task_episode(task, browser, policy, ocr_fn=ocr, observation_mode="bogus")


def test_run_task_episode_aborts_on_policy_error():
    class ErrorPolicy(ScriptedPolicy):
        abort_on_error = True

    task = {
        "id": "t5",
        "goal": "g",
        "start_path": "/",
        "max_steps": 5,
        "verify_js": "never",
    }
    browser = FakeBrowser()
    browser.verify_fn = lambda js: False
    policy = ErrorPolicy(
        [
            {
                "action": "invalid",
                "parse_ok": False,
                "error": "ollama error: RuntimeError: timed out",
            }
        ]
    )
    ocr = make_ocr([box("Home", 50, 50)])
    episode = run_task_episode(task, browser, policy, ocr_fn=ocr, max_steps=5)
    assert episode["success"] is False
    assert episode["steps_used"] == 1
    assert episode["stopped_reason"] == "policy_error"
    assert episode["policy_error"] == "ollama error: RuntimeError: timed out"
    assert browser.clicks == []


def test_run_task_episode_parse_failure_does_not_abort():
    class LenientErrorPolicy(ScriptedPolicy):
        abort_on_error = True

    task = {
        "id": "t6",
        "goal": "g",
        "start_path": "/",
        "max_steps": 5,
        "verify_js": "never",
    }
    browser = FakeBrowser()
    browser.verify_fn = lambda js: False
    policy = LenientErrorPolicy(
        [
            {
                "action": "invalid",
                "parse_ok": False,
                "error": "no JSON object found",
            },
            {"action": "done"},
        ]
    )
    ocr = make_ocr([box("Home", 50, 50)])
    episode = run_task_episode(task, browser, policy, ocr_fn=ocr, max_steps=5)
    assert episode["steps_used"] == 2
    assert episode["stopped_reason"] == "done_unverified"
    assert episode["steps"][0]["parse_ok"] is False
    assert episode["steps"][1]["action"] == "done"


def test_run_task_episode_noop_skips_observation():
    task = {
        "id": "t4",
        "goal": "g",
        "start_path": "/",
        "max_steps": 4,
        "verify_js": "never",
    }
    browser = FakeBrowser()
    browser.verify_fn = lambda js: False
    episode = run_task_episode(
        task, browser, NoOpPolicy(), ocr_fn=None, max_steps=4
    )
    assert episode["success"] is False
    assert episode["steps_used"] == 1
    assert episode["stopped_reason"] == "done_unverified"
    assert browser.screenshots == 0
    assert episode["steps"][0]["ocr_latency_s"] == 0.0


# --- OCR accuracy ----------------------------------------------------------


def test_evaluate_ocr_accuracy_with_fakes():
    dom_by_path = {
        "/buttons": [
            dom("Export Report", 100, 100, 120, 30),
            dom("Save Draft", 250, 100, 100, 30),
        ],
        "/scroll": [dom("Order summary: 2 items.", 100, 150, 300, 24, tag="p")],
        "/billing": [dom("Download Invoice", 100, 100, 150, 30)],
        "/": [dom("Billing", 400, 80, 80, 24, tag="a")],
    }
    browser = FakeBrowser(dom_by_path=dom_by_path)
    boxes_by_path = {
        "/buttons": [box("Export Report", 100, 100), box("Save Draft", 250, 100)],
        "/scroll": [box("Order summary: 2 items.", 100, 150, 300, 24)],
        "/billing": [box("Download Invoice", 100, 100, 150, 30)],
        "/": [box("Billing", 400, 80, 80, 24)],
    }
    scrolled_boxes = [box("Confirm Order", 100, 400, 140, 30)]

    def ocr(image):
        path = urllib.parse.urlparse(browser.url).path or "/"
        if path == "/scroll" and browser.scroll_y > 0:
            return list(scrolled_boxes), 0.2
        return list(boxes_by_path[path]), 0.1

    tasks = [
        {
            "id": "click_button",
            "start_path": "/buttons",
            "target_texts": ["Export Report"],
        },
        {
            "id": "scroll_click",
            "start_path": "/scroll",
            "target_texts": ["Confirm Order"],
            "target_below_fold": True,
        },
        {
            "id": "nav_then_click",
            "start_path": "/",
            "probe_paths": ["/", "/billing"],
            "target_texts": ["Billing", "Download Invoice"],
        },
    ]
    result = evaluate_ocr_accuracy(tasks, browser, ocr, base_url="http://app")
    assert result["available"] is True
    assert result["blocked"] is False
    assert result["num_tasks"] == 3
    assert result["num_screens"] == 5
    assert result["overall"]["n"] == 4
    assert result["overall"]["exact_match_rate"] == 1.0
    assert result["overall"]["mean_cer"] == 0.0
    assert result["overall"]["mean_ocr_latency_s"] == pytest.approx(0.12)
    assert result["target_detection"] == {"total": 4, "hits": 4, "rate": 1.0}
    by_id = {item["task_id"]: item for item in result["per_task"]}
    assert by_id["scroll_click"]["target_detected"] == {"Confirm Order": True}
    assert len(by_id["scroll_click"]["screens"]) == 2
    assert by_id["nav_then_click"]["target_detected"] == {
        "Billing": True,
        "Download Invoice": True,
    }
    assert browser.scrolls == [3000.0]


# --- summaries and payloads ------------------------------------------------


def test_summarize_episodes_and_verdict():
    empty = summarize_episodes([])
    assert empty["num_tasks"] == 0
    assert empty["success_rate"] == 0.0
    assert empty["mean_step_latency_s"] == 0.0

    episodes = [
        {
            "success": True,
            "steps_used": 1,
            "total_latency_s": 1.0,
            "steps": [
                {
                    "ocr_latency_s": 0.5,
                    "llm_latency_s": 0.2,
                    "step_latency_s": 0.9,
                    "parse_ok": True,
                }
            ],
        },
        {
            "success": False,
            "steps_used": 2,
            "total_latency_s": 2.0,
            "steps": [
                {
                    "ocr_latency_s": 0.5,
                    "llm_latency_s": 0.3,
                    "step_latency_s": 1.0,
                    "parse_ok": True,
                },
                {
                    "ocr_latency_s": 0.5,
                    "llm_latency_s": 0.0,
                    "step_latency_s": 1.1,
                    "parse_ok": False,
                },
            ],
        },
    ]
    summary = summarize_episodes(episodes)
    assert summary["num_tasks"] == 2
    assert summary["successes"] == 1
    assert summary["success_rate"] == 0.5
    assert summary["mean_steps"] == 1.5
    assert summary["total_steps"] == 3
    assert summary["mean_ocr_latency_s"] == pytest.approx(0.5)
    assert summary["mean_llm_latency_s"] == pytest.approx(0.25)
    assert summary["parse_failure_rate"] == pytest.approx(1 / 3)
    assert summary["mean_total_latency_s"] == pytest.approx(1.5)

    verdict = build_verdict(
        {
            "num_tasks": 8,
            "llm_model": "qwen3:1.7b",
            "llm_ocr_successes": 6,
            "llm_ocr_success_rate": 0.75,
            "llm_ocr_mean_steps": 2.0,
            "llm_ocr_mean_llm_latency_s": 0.4,
            "llm_ocr_mean_ocr_latency_s": 5.0,
            "dom_oracle_successes": 8,
            "dom_oracle_success_rate": 1.0,
            "noop_successes": 0,
            "noop_success_rate": 0.0,
            "random_successes": 1,
            "random_success_rate": 0.125,
            "ocr_text_exact_match_rate": 0.9,
            "ocr_text_mean_cer": 0.02,
            "ocr_target_detection_rate": 1.0,
        }
    )
    assert "6/8 tasks solved (75.0%)" in verdict
    assert "DOM-oracle baseline 8/8 (100.0%)" in verdict
    assert "no-op 0/8 (0.0%)" in verdict
    assert "random-click 1/8 (12.5%)" in verdict
    assert "OCR text exact match 90.0%" in verdict
    assert build_verdict({"blocked": True, "blocked_reason": "boom"}) == "Blocked: boom"


def test_build_tasks_payload():
    payload = build_tasks_payload(TASKS, {"seed": 7, "viewport": (800, 600)})
    assert payload["phase"] == 11
    assert payload["suite"] == "computer_use"
    assert payload["seed"] == 7
    assert payload["viewport"] == [800, 600]
    assert len(payload["tasks"]) == len(TASKS)
    assert "/buttons" in payload["app"]["routes"]
    first = payload["tasks"][0]
    assert first["id"] == "click_button"
    assert first["verify_js"] == "window.__state.clicked === 'Export Report'"
    assert first["target_texts"] == ["Export Report"]
    assert first["probe_paths"] == ["/buttons"]


# --- orchestration with fakes ----------------------------------------------


def _fake_ocr_for_browser(browser, boxes_by_path):
    def ocr(image):
        path = urllib.parse.urlparse(browser.url).path or "/"
        return list(boxes_by_path.get(path, [])), 0.05

    return ocr


def test_run_computer_use_eval_tiny_with_fakes(tmp_path):
    pages = build_app_pages()
    assert pages
    dom_by_path = {
        "/buttons": [dom("Export Report", 100, 100, 120, 30)],
        "/form": [
            dom("Email address", 100, 100, 200, 30, tag="input"),
            dom("Subscribe", 100, 160, 120, 30),
        ],
    }
    browser = FakeBrowser(
        viewport=(200, 200), image_size=(200, 200), dom_by_path=dom_by_path
    )
    state = {"clicked": None, "email": "", "submitted": False}
    browser.on_goto = lambda: state.update(
        {"clicked": None, "email": "", "submitted": False}
    )

    def on_click(x, y):
        if (x, y) == (100, 100):
            if browser.url.endswith("/buttons"):
                state["clicked"] = "Export Report"
            elif browser.url.endswith("/form"):
                state["focused"] = "email"

    browser.on_click = on_click

    def verify(js):
        if "clicked" in js:
            return state["clicked"] == "Export Report"
        return state["email"] == "ada@example.com" and state["submitted"]

    browser.verify_fn = verify

    def type_text(text):
        browser.typed.append(text)
        if browser.url.endswith("/form"):
            state["email"] = text

    browser.type_text = type_text

    def click(x, y):
        browser.clicks.append((x, y))
        on_click(x, y)
        if browser.url.endswith("/form") and (x, y) == (100, 160):
            state["submitted"] = True

    browser.click = click

    boxes_by_path = {
        "/buttons": [box("Export Report", 100, 100, 120, 30)],
        "/form": [
            box("Email address", 100, 100, 200, 30),
            box("Subscribe", 100, 160, 120, 30),
        ],
    }
    ocr = _fake_ocr_for_browser(browser, boxes_by_path)

    llm_policy = ScriptedPolicy(
        [
            {"action": "click", "x": 100, "y": 100},
            {"action": "click", "x": 100, "y": 100},
            {"action": "type", "text": "ada@example.com"},
            {"action": "click", "x": 100, "y": 160},
            {"action": "click", "x": 100, "y": 100},
            {"action": "click", "x": 100, "y": 100},
            {"action": "type", "text": "ada@example.com"},
            {"action": "click", "x": 100, "y": 160},
        ]
    )
    results_path = tmp_path / "results.json"
    tasks_path = tmp_path / "tasks.json"
    result = run_computer_use_eval(
        task_ids=["click_button", "fill_form"],
        browser=browser,
        ocr_fn=ocr,
        llm_policy=llm_policy,
        random_policy_factory=lambda task, seed: RandomPolicy(seed=seed, stop_prob=1.0),
        results_path=results_path,
        tasks_out_path=tasks_path,
        warmup=False,
    )
    assert results_path.exists()
    assert tasks_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["verdict"] == result["verdict"]
    assert loaded["summary"]["num_tasks"] == 2
    assert loaded["summary"]["llm_ocr_successes"] == 2
    assert loaded["summary"]["llm_ocr_success_rate"] == 1.0
    assert loaded["summary"]["llm_ocr_mean_steps"] == pytest.approx(2.0)
    assert loaded["summary"]["dom_oracle_successes"] == 2
    assert loaded["summary"]["dom_oracle_success_rate"] == 1.0
    assert loaded["summary"]["noop_successes"] == 0
    assert loaded["summary"]["random_successes"] == 0
    assert loaded["summary"]["ocr_text_exact_match_rate"] == 1.0
    assert loaded["summary"]["ocr_target_detection_rate"] == 1.0
    assert loaded["browser"]["available"] is True
    assert loaded["baselines"]["llm_ocr"]["available"] is True
    assert loaded["baselines"]["dom_oracle"]["available"] is True
    assert loaded["baselines"]["noop"]["available"] is True
    assert loaded["baselines"]["random"]["available"] is True
    assert len(loaded["tasks"]) == 2
    assert loaded["tasks"][0]["results"]["llm_ocr"]["success"] is True
    assert loaded["tasks"][0]["results"]["noop"]["success"] is False
    assert loaded["caveats"]
    tasks_loaded = json.loads(tasks_path.read_text(encoding="utf-8"))
    assert [t["id"] for t in tasks_loaded["tasks"]] == ["click_button", "fill_form"]


def test_run_computer_use_eval_reuses_existing_stages(tmp_path):
    dom_by_path = {"/buttons": [dom("Export Report", 100, 100, 120, 30)]}
    browser = FakeBrowser(
        viewport=(200, 200), image_size=(200, 200), dom_by_path=dom_by_path
    )
    state = {"clicked": None}
    browser.on_goto = lambda: state.update({"clicked": None})
    browser.on_click = lambda x, y: state.update({"clicked": "Export Report"})
    browser.verify_fn = lambda js: state["clicked"] == "Export Report"
    ocr = _fake_ocr_for_browser(
        browser, {"/buttons": [box("Export Report", 100, 100, 120, 30)]}
    )
    results_path = tmp_path / "results.json"
    tasks_path = tmp_path / "tasks.json"
    first = run_computer_use_eval(
        task_ids=["click_button"],
        browser=browser,
        ocr_fn=ocr,
        skip_llm=True,
        skip_dom_oracle=True,
        random_policy_factory=lambda task, seed: RandomPolicy(seed=seed, stop_prob=1.0),
        results_path=results_path,
        tasks_out_path=tasks_path,
    )
    assert first["ocr_accuracy"]["available"] is True
    assert first["baselines"]["noop"]["available"] is True
    assert first["baselines"]["random"]["available"] is True
    assert first["baselines"]["llm_ocr"]["skipped"] is True
    assert first["baselines"]["dom_oracle"]["skipped"] is True

    second = run_computer_use_eval(
        task_ids=["click_button"],
        browser=browser,
        ocr_fn=ocr,
        llm_policy=ScriptedPolicy(
            [
                {"action": "click", "x": 100, "y": 100},
                {"action": "click", "x": 100, "y": 100},
            ]
        ),
        skip_ocr_accuracy=True,
        skip_noop=True,
        skip_random=True,
        reuse_results_path=results_path,
        results_path=results_path,
        tasks_out_path=tasks_path,
        warmup=False,
    )
    assert second["ocr_accuracy"]["available"] is True
    assert second["baselines"]["noop"]["available"] is True
    assert second["baselines"]["random"]["available"] is True
    assert second["baselines"]["llm_ocr"]["available"] is True
    assert second["baselines"]["dom_oracle"]["available"] is True
    assert second["summary"]["llm_ocr_successes"] == 1
    assert second["summary"]["dom_oracle_successes"] == 1
    assert second["summary"]["noop_successes"] == 0
    assert second["summary"]["ocr_text_exact_match_rate"] == 1.0
    assert "partial" not in second
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["llm_ocr_successes"] == 1
    assert loaded["config"]["reuse_results_path"] == str(results_path)


def test_run_computer_use_eval_skip_all_and_browser_failure(tmp_path, monkeypatch):
    browser = FakeBrowser()
    results_path = tmp_path / "results.json"
    tasks_path = tmp_path / "tasks.json"
    result = run_computer_use_eval(
        task_ids=["click_button"],
        browser=browser,
        skip_llm=True,
        skip_dom_oracle=True,
        skip_random=True,
        skip_noop=True,
        skip_ocr_accuracy=True,
        results_path=results_path,
        tasks_out_path=tasks_path,
        write_files=True,
    )
    assert result["verdict"] == "No stages ran."
    assert result["baselines"]["llm_ocr"]["skipped"] is True
    assert result["baselines"]["dom_oracle"]["skipped"] is True
    assert result["baselines"]["noop"]["skipped"] is True
    assert result["baselines"]["random"]["skipped"] is True
    assert result["ocr_accuracy"]["skipped"] is True
    assert results_path.exists() and tasks_path.exists()

    class BrokenBrowser:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("chrome missing")

        def close(self):
            pass

    monkeypatch.setattr(cu, "BrowserSession", BrokenBrowser)
    failed = run_computer_use_eval(
        task_ids=["click_button"],
        results_path=tmp_path / "failed.json",
        tasks_out_path=tmp_path / "failed_tasks.json",
    )
    assert failed["browser"]["available"] is False
    assert failed["browser"]["blocked"] is True
    assert "chrome missing" in failed["browser"]["error"]
    assert failed["summary"]["blocked"] is True
    assert failed["verdict"].startswith("Blocked: browser launch failed")
    assert (tmp_path / "failed.json").exists()


def test_main_cli_with_fake_browser_and_ocr(tmp_path, monkeypatch):
    class FakeSession(FakeBrowser):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.started = False
            self.closed = False

        def start(self):
            self.started = True
            return self

        def close(self):
            self.closed = True

    monkeypatch.setattr(cu, "BrowserSession", FakeSession)
    monkeypatch.setattr(cu, "RapidOCRBackend", lambda **kwargs: make_ocr([]))
    results_path = tmp_path / "cli_results.json"
    tasks_path = tmp_path / "cli_tasks.json"
    code = main(
        [
            "--results",
            str(results_path),
            "--tasks-out",
            str(tasks_path),
            "--task-ids",
            "click_button",
            "--skip-llm",
            "--skip-dom-oracle",
            "--skip-random",
            "--skip-noop",
            "--skip-ocr-accuracy",
            "--viewport",
            "800x600",
            "--max-steps",
            "4",
        ]
    )
    assert code == 0
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["config"]["viewport"] == [800, 600]
    assert loaded["config"]["max_steps"] == 4
    assert loaded["verdict"] == "No stages ran."
    assert json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"][0]["id"] == "click_button"


def test_dom_elements_js_and_defaults():
    assert "getBoundingClientRect" in DOM_ELEMENTS_JS
    assert "placeholder" in DOM_ELEMENTS_JS
    assert DEFAULT_MAX_STEPS == 8
    assert BrowserSession(viewport=(640, 480)).viewport_size == (640, 480)
    assert RapidOCRBackend is not None
