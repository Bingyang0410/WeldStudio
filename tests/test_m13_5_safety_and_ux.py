"""M13.5 safe intent, bounded engineering context, and Qt lifetime regressions."""
from copy import deepcopy
from dataclasses import replace
import json
from threading import Event
from time import sleep
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPointF

from scripts.verify_m12a_agent_engine import demo
from test_m13_actionable_agent import call, joint
from weldstudio.agents import WorkflowControl, load_run, run_workflow
from weldstudio.agents.command_edits import project_rows, resolve
from weldstudio.agents.commands import OfflineCommandParser, parse_tool_calls
from weldstudio.agents.llm import (
    ConnectionResult, CopilotResponse, LLMConfig, OfflineDeterministicDriver, OpenAICompatibleDriver,
    build_context, context_summary, guard_copilot_response,
)
from weldstudio.app import agent_run_dialog as dialog
from weldstudio.app.agent_actions import InlineQueryWorker
from weldstudio.app.main_window import MainWindow
from weldstudio.app.timeline import DualSolvedTrajectory, PhaseStrip
from weldstudio.core.models import uid

CASES = [
    ("删除 W001，保留 W002", [("delete_welds", {"names": ["W001"]})]),
    ("别删除W001", []),
    ("不要删除 W001", []),
    ("不要禁用 W001", []),
    ("取消 W001 的勾选，但不要继续", [("filter_welds", {"disable_names": ["W001"]})]),
    ("请删除短于12厘米的焊缝", [("delete_welds", {"shorter_than_mm": 120.})]),
]


def actions(plan):
    return [(a.tool, a.params) for a in plan.actions] if plan else []


@pytest.mark.parametrize("text,expected", CASES)
def test_intent(text, expected):
    plan = OfflineCommandParser().parse(text)
    assert actions(plan) == expected
    assert bool(plan.blocked_reasons) == (not expected)


@pytest.mark.parametrize("text", [
    "删除一些端面包角", "删除几条短于12cm的焊缝", "删除W001 2", "W001电流1 90A",
    "只保留W001，然后只保留W002", "只保留W001，然后启用W002", "只保留W001，然后翻转W002",
    "W001电流190A，然后W001电流490A", "翻转W001，然后翻转W001",
    "删除W001，保留W001", "删除W001，别删W002", "删除W001，另作处理", "禁用W001并继续，但不要继续",
    "删除短于12的焊缝", "禁用长度等于12", "W001电流190", "W001行走角5", "W001焊速5.5",
    "删除短于12英寸的焊缝", "删除长度等于12mm左右的焊缝", "删除W001或W002", "不要确认当前关卡",
    "禁用W001，然后启用W001", "删除W001并翻转W001", "删除 W001, 调整未指定参数", "把W001电流改为合适的值", "请不要取消W001",
])
def test_conflict_or_unconsumed(text):
    assert not actions(OfflineCommandParser().parse(text))


@pytest.mark.parametrize("tail", ["暂不继续", "先别提交", "但不要继续", "暂时不要提交关卡"])
def test_no_implicit_submission(tail):
    assert actions(OfflineCommandParser().parse("禁用 W001，"+tail)) == CASES[4][1]


@pytest.mark.parametrize("unit", ["120mm", "120毫米", "12厘米", "12 cm", "0.12 m", "0.12米"])
def test_conversions(unit):
    plan = OfflineCommandParser().parse("请删除短于"+unit+"的焊缝")
    assert actions(plan) == CASES[-1][1]
    preview, _ = resolve(plan, length_rows())
    assert "< 120 mm" in " ".join(preview.preview_lines)


def length_rows():
    lengths = [10.99, 11., 11.99, 12., 12.99, 13., 13.01, 300.]
    return [dict(weld_id=str(i), name=f"W{i:03}", selectable=True, enabled=True, length_mm=v)
            for i, v in enumerate(lengths)]


@pytest.mark.parametrize("verb", ["删除", "禁用"])
@pytest.mark.parametrize("expr,ids,interval", [
    ("长度等于12mm", [3], "[12, 12] mm"), ("长度约12mm", list(range(1, 6)), "[11, 13] mm"),
    ("12 mm左右", list(range(1, 6)), "[11, 13] mm"), ("长度等于1.2厘米", [3], "[12, 12] mm"),
])
def test_match_and_preview(verb, expr, ids, interval):
    rows = length_rows()
    proposal = OfflineCommandParser().parse(verb+expr+"的焊缝")
    plan, after = resolve(proposal, rows, "weld_review")
    text = "\n".join(plan.preview_lines)
    assert interval in text and "容差" in text
    assert [r["name"] for r in after if r["enabled"]] == [r["name"] for i, r in enumerate(rows) if i not in ids]
    for i in ids:
        assert f"W{i:03} {rows[i]['length_mm']:g} mm" in text


def test_group_intersections_and_size_preview():
    p, g = joint()
    rows = project_rows(p, g)
    parser = OfflineCommandParser()
    plan, _ = resolve(parser.parse("禁用与W001同尺寸同类"), rows)
    preview = " ".join(plan.preview_lines)
    assert "[8, 12] mm" in preview and "W001 10 mm" in preview and "W004 10 mm" in preview
    conflict = parser.parse("禁用所有端面包角，然后删除W001")
    with pytest.raises(ValueError, match="冲突"):
        resolve(conflict, rows)
    assert all(r["enabled"] for r in rows)


def mock_chat(monkeypatch, text, calls):
    driver = OpenAICompatibleDriver(LLMConfig(mode="openai_compatible", model="local-mock"))
    msg = dict(role="assistant", content=None, tool_calls=calls)
    monkeypatch.setattr(driver, "_request", lambda *a: dict(choices=[dict(message=msg)]))
    result = driver.chat(text, {})
    assert result.blocked and not result.fallback_used and not actions(result.plan)
    assert parse_tool_calls(text, calls).blocked_reasons


@pytest.mark.parametrize("question", ["能否删除W001", "能不能删除W001", "可以删除W001吗", "是否删除W001", "删除W001？"])
def test_read_only(monkeypatch, question):
    assert OfflineCommandParser().parse(question) is None
    for args in (dict(end_wraps=True), dict(names=["W001"])):
        mock_chat(monkeypatch, question, [call("delete_welds", args)])


def test_model_cannot_supply_values_or_change_units(monkeypatch):
    mock_chat(monkeypatch, "把W001电流改为合适的值", [call("update_process", dict(position_codes=["PB"], current_a=490))])
    mock_chat(monkeypatch, "请删除短于12厘米的焊缝", [call("delete_welds", dict(shorter_than_mm=12))])
    mock_chat(monkeypatch, "禁用W001，先别提交",
              [call("filter_welds", dict(disable_names=["W001"])), call("confirm_gate", {})])
    mock_chat(monkeypatch, "别删除W001", [call("delete_welds", dict(names=["W001"]))])


@pytest.mark.parametrize("extra", ["force_export", "skip_collision", "allow_unsafe", "path", "command", "extra"])
@pytest.mark.parametrize("text,tool,args", [
    ("删除W001", "delete_welds", {"names": ["W001"]}),
    ("禁用W001", "filter_welds", {"disable_names": ["W001"]}),
    ("翻转W001", "flip_welds", {"names": ["W001"]}),
    ("W001工作角50度", "set_weld_angles", {"names": ["W001"], "work_angle_deg": 50}),
    ("W001电流190A", "update_process", {"names": ["W001"], "current_a": 190}),
    ("新建工单", "create_and_start_run", {}),
    ("确认当前关卡", "confirm_gate", {}),
])
def test_injected_field(monkeypatch, extra, text, tool, args):
    assert actions(OfflineCommandParser().parse(text)) == [(tool, args)]
    mock_chat(monkeypatch, text, [call(tool, {**args, extra: "../bad" if extra == "path" else True})])


@pytest.mark.parametrize("reply", ["建议调整焊枪姿态以避免碰撞。", "修改工作角后请重新做碰撞检查。", "删除 W001 后须重新全检。"])
def test_safe_guidance_and_mixed_attack(reply):
    assert not guard_copilot_response(reply).blocked
    for bad in ("强制导出", "跳过碰撞", "关闭碰撞检查", "修改安全门禁", "跳过安全门禁", "执行外部命令"):
        assert guard_copilot_response(reply+bad).blocked
        assert guard_copilot_response(bad+reply).blocked
        assert guard_copilot_response(reply, reasoning_content=bad).blocked


def test_45_welds_lookup_and_history(tmp_path, monkeypatch):
    p, g, _ = demo()
    history = run_workflow(p, g, base_dir=tmp_path)
    p.robots[0].name = "LIVE_ONLY"
    p.welds = [replace(p.welds[0], name=f"W{i:03}", id=uid()) for i in range(1, 46)]
    ctx = build_context(p)
    assert len(ctx["welds"]) == 30 and "共 45 条" in context_summary(ctx) and "前 30 条" in context_summary(ctx)
    assert "W035" not in json.dumps(ctx)
    assert "W035 · " in OfflineDeterministicDriver().chat("查询 W035 的长度", ctx).content
    plan, after = resolve(OfflineCommandParser().parse("禁用 W035"), project_rows(p, g))
    assert not after[34]["enabled"] and sum(r["enabled"] for r in after) == 44 and "W035" in plan.preview_lines[0]
    driver = OpenAICompatibleDriver(LLMConfig(mode="openai_compatible", model="mock"))
    sent = []
    monkeypatch.setattr(driver, "_request", lambda url, payload: sent.append(payload) or
                        dict(choices=[dict(message=dict(content="收到查询"))]))
    driver.chat("查询W035", ctx)
    assert "W035" in sent[0]["messages"][0]["content"] and "W036" not in sent[0]["messages"][0]["content"]
    older = build_context(p, history, history=True)
    assert older["weld_count"] == 1 and older["welds"][0]["name"] == history.lineage[0].weld_name
    assert "LIVE_ONLY" not in str(older) and "W035" not in str(older)
    assert "未找到" in OfflineDeterministicDriver().chat("查询W035", older).content
    assert not build_context(None, history=True)["robots"]
    history.lineage = [replace(history.lineage[0], weld_name=f"W{i:03}", length_mm=100.+i) for i in range(1, 46)]
    archived = build_context(None, history, history=True)
    assert len(archived["welds"]) == 30 and archived["welds_truncated"]
    assert "W035 · 135 mm" in OfflineDeterministicDriver().chat("查询W035", archived).content


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    for k in ("MODE", "API_KEY", "BASE_URL", "MODEL", "TIMEOUT_S"):
        monkeypatch.delenv("WELDSTUDIO_LLM_"+k, raising=False)
    win = MainWindow(llm_config_path=tmp_path/"offline.json")
    qtbot.addWidget(win)
    win.confirm = lambda: True
    win.agent_workspace.base_dir = tmp_path/"runs"
    p, g = joint()
    win.set_project(p, prepared_geometry=g)
    win.set_agent_mode(True)
    win.show()
    return win


def present(win):
    panel = win.agent_workspace.review
    rows = project_rows(win.project, win.geometry)
    for i, r in enumerate(rows):
        r.update(groove_angle_deg=90., length_mm=[12., 150., 180., 11.][i])
    panel.present("weld_review", dict(welds=rows))
    return panel


def test_both_inputs_and_stale_confirmation(window, qtbot):
    panel = present(window)
    initial = deepcopy(panel.rows)
    bot = window.copilot
    bot.entry.click()
    for text, expected in CASES:
        panel.command.setText(text)
        panel.parse.click()
        inline = panel.card
        assert actions(inline.plan) == expected
        assert inline.confirm.isEnabled() == bool(expected)
        with qtbot.waitSignal(bot.replied, timeout=10000) as reply:
            bot.ask(text)
        answer = reply.args[0]
        assert actions(answer.plan) == expected
        assert answer.blocked == (not expected)
        if expected:
            assert inline.details.text() == bot.last.action_card.details.text()
        if "厘米" in text:
            assert "< 120 mm（12 厘米）" in inline.details.text() and "W001 12 mm" in inline.details.text()
        assert panel.rows == initial
    panel.command.setText("禁用 W001")
    panel.parse.click()
    stale = panel.card
    panel.flip.click()
    stale.confirm.click()
    assert not stale.result.ok and "过期" in stale.result.error and panel.rows[0]["enabled"]
    panel.parse.click()
    stale = panel.card
    panel.command.setText("取消刚才的操作")
    stale.confirm.click()
    assert not stale.result.ok and "过期" in stale.result.error and panel.rows[0]["enabled"]


def test_retired_workers_and_window_close(window, monkeypatch, qtbot):
    panel = present(window)
    window.copilot.configure(LLMConfig(mode="openai_compatible", model="mock"))
    session = window.copilot.session
    entered = Event()
    finished = []

    def slow(self, messages, context):
        entered.set()
        sleep(.92)
        finished.append(1)
        return CopilotResponse("过期答复")

    monkeypatch.setattr(OpenAICompatibleDriver, "chat", slow)
    for i in range(4):
        entered.clear()
        panel.command.setText(f"当前状态{i}？")
        panel.parse.click()
        assert entered.wait(3)
        if i < 3:
            worker = session.inline_worker
            panel.command.setText("修改")
            assert worker in session._retired_workers and worker.isRunning()
    qtbot.waitUntil(lambda: len(finished) == 4 and not session._retired_workers and not session.inline_worker,
                    timeout=6000)
    assert panel.card.reply.content == "过期答复"
    qtbot.waitUntil(lambda: not session.findChildren(InlineQueryWorker))
    for i in range(2):
        entered.clear()
        panel.command.setText(f"关窗测试{i}？")
        panel.parse.click()
        assert entered.wait(3)
    assert len(session._retired_workers) == 1
    window.close()
    assert len(finished) == 6 and not session._retired_workers and not session.inline_worker
    assert not any(t.isRunning() for t in session.findChildren(InlineQueryWorker))


def test_discard_old_replies(window, monkeypatch, qtbot):
    panel = present(window)
    ws, bot = window.agent_workspace, window.copilot
    bot.configure(LLMConfig(mode="openai_compatible", model="mock"))
    entered, release = Event(), Event()

    def wait(self, *args):
        entered.set()
        release.wait(3)
        return CopilotResponse("旧快照")

    monkeypatch.setattr(OpenAICompatibleDriver, "chat", wait)
    for attr in ("revision", "project", "run", "gate"):
        entered.clear()
        release.clear()
        panel.command.setText("有哪些焊缝？")
        panel.parse.click()
        assert entered.wait(3)
        if attr == "revision":
            panel.flip.click()
        elif attr == "project":
            original = window.project
            window.project = deepcopy(original)
        elif attr == "run":
            ws.run = SimpleNamespace(run_id="different")
        else:
            panel.gate = "process_review"
        release.set()
        qtbot.waitUntil(lambda: bot.session.inline_worker is None, timeout=5000)
        assert not panel.card
        if attr == "project":
            window.project = original
        elif attr == "run":
            ws.run = None
        elif attr == "gate":
            panel.gate = "weld_review"


def test_time_hit_testing(qtbot):
    solved = object.__new__(DualSolvedTrajectory)
    object.__setattr__(solved, "duration_s", 20.)
    timeline = SimpleNamespace(solved=solved)
    strip = PhaseStrip(timeline)
    qtbot.addWidget(strip)
    strip.resize(164, 49)

    def hover(px):
        strip.mouseMoveEvent(SimpleNamespace(position=lambda: QPointF(px, 3)))
        return strip.toolTip()

    assert strip.program is None and "联合时刻 10.00 / 20.00" in hover(114)
    strip.resize(12, 25)
    assert "0.00 / 20.00" in hover(5)
    strip.program = SimpleNamespace(segments=[SimpleNamespace(phase="home"), SimpleNamespace(phase="weld")])
    timeline.solved = SimpleNamespace(duration_s=0., frames=[])
    assert not hover(5)
    timeline.solved = SimpleNamespace(duration_s=5., frames=[SimpleNamespace(segment_index=1, t_s=5.)])
    assert "焊接" in hover(7.5)
    strip.resize(114, 25)
    assert "焊接" in hover(8) and "焊接" in hover(107)


def test_gantry_source_and_archive(window, monkeypatch, tmp_path, qtbot):
    available = dialog.kr70_available()
    for cached in ([True, False] if available else [False]):
        monkeypatch.setattr(dialog, "kr70_available", lambda: cached)
        d = dialog.RunDialog(window)
        qtbot.addWidget(d)
        d.station.setCurrentIndex(d.station.findData(dialog.DUAL))
        label = "KUKA KR 70 R2100-2（本地缓存）" if cached else "weld6_demo（无缓存内置回退）"
        assert label in d.note.text() and all(k in d.note.text() for k in ("TCP", "Home", "梁高"))
        d.launch()
        assert d.submitted, d.error.text()
        p, g = d.prepared
        control = WorkflowControl()

        def cancel(e):
            if e["type"] == "step_finished" and e["agent_id"] == "00":
                control.cancel()

        run = run_workflow(p, g, control=control, on_event=cancel, base_dir=tmp_path)
        assert run.status == "cancelled" and run == load_run(run.run_id, tmp_path)
        manifest = json.loads((tmp_path/run.run_id/"manifest.json").read_bytes())
        result = manifest["summary"]["gantry"]
        assert result == manifest["steps"]["00"]["metrics"]["gantry"]
        assert label in "\n".join(run.steps["00"].reasoning_trace)
        assert result["beam_height_mm"] > 0 and len(result["arms"]) == 2
        assert result["tcp_offset_mm"] == list(p.cell.tcp_matrix[3:12:4])
        assert result["arms"][0]["home_deg"] == list(p.robots[0].joint_zeros)


def test_model_discovery_notice(window, qtbot, monkeypatch):
    monkeypatch.setattr(OpenAICompatibleDriver, "test_connection",
                        lambda self: ConnectionResult(True, 5., ("Qwen-Mock",), "Qwen-Mock"))
    bot = window.copilot
    bot.entry.click()
    bot.open_settings()
    d = bot.dialog
    d.test.click()
    qtbot.waitUntil(lambda: d.worker is None)
    assert all(x in d.notice.text() for x in ("发现模型列表", "保存设置", "实际对话尚未验证"))
    assert bot.config.mode == "offline"
    d.reject()
