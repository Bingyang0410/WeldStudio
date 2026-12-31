"""Engineering Q&A and inert action proposals. No UI, execution or export authority."""
from dataclasses import dataclass, field, replace
import json
from math import isfinite
import os
from pathlib import Path
import re
from io import BufferedReader, RawIOBase
from tempfile import NamedTemporaryFile
from threading import Event
from time import perf_counter
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPHandler, HTTPSHandler, HTTPRedirectHandler, ProxyHandler, Request, build_opener

from weldstudio.trajectory.diagnostics import ERROR_CATALOG_MAP
from .engine import plan_workflow
from .commands import ActionPlan, OfflineCommandParser, parse_tool_calls, tool_schemas


DEFAULT_URL = "http://127.0.0.1:47831/v1"
ACTIONS = frozenset(("open_agent_workspace", "open_engineering_view", "open_error_guide",
                     "open_lineage_matrix", "start_agent_run", "switch_standard_scene", "open_llm_settings"))
NAV = ("open_agent_workspace", "open_engineering_view", "open_error_guide", "open_lineage_matrix")
KINDS = {"dual_gantry_inverted": "双臂倒挂龙门", "dual_floor_opposed": "双臂对置", "fixed": "单臂固定台",
         "positioner": "单臂变位机", "zhongke_v1_large": "中科 1.0 大型地轨", "zhongke_v1": "中科 1.0",
         "linear_track": "单臂地轨", "gantry_inverted": "单臂倒挂龙门", "empty": "未装配机器人"}
RUN_STATUS = {"awaiting_review": "待人工确认", "running": "执行中", "completed": "已完成", "cancelled": "已取消", "failed": "失败",
              "paused": "已暂停", "pending": "等待执行", "none": "尚未运行"}
_ENV = "WELDSTUDIO_LLM_"


def config_path():
    return Path(os.environ.get("APPDATA") or Path.home()/"AppData"/"Roaming")/"WeldStudio"/"llm_config.json"


def _model(value):
    if not isinstance(value, str) or len(value) > 200 or not all(ch.isprintable() for ch in value):
        raise ValueError("模型标识无效")
    return value.strip()


@dataclass(frozen=True)
class LLMConfig:
    mode: str = "offline"
    base_url: str = DEFAULT_URL
    model: str = ""
    api_key: str = field(default="", repr=False)
    timeout_s: float = 30.
    temperature: float = .2

    def __post_init__(self):
        if self.mode not in ("offline", "openai_compatible"):
            raise ValueError("请选择离线或 OpenAI 兼容模式")
        try:
            url = self.base_url.rstrip("/")
            parts = urlsplit(url)
            if (parts.scheme not in ("http", "https") or not parts.hostname or parts.port == 0
                    or parts.username is not None or "\\" in url or "?" in url or "#" in url
                    or any(c.isspace() or not c.isprintable() for c in url) or len(url) > 2048):
                raise ValueError
        except (ValueError, AttributeError, TypeError):
            raise ValueError("Base URL 仅支持 http:// 或 https://，请勿包含凭据、查询或片段") from None
        object.__setattr__(self, "base_url", url)
        object.__setattr__(self, "model", _model(self.model))
        if (not isinstance(self.api_key, str) or len(self.api_key) > 4096
                or not all(32 < ord(c) < 127 for c in self.api_key)):
            raise ValueError("密钥格式无效")
        for k, lo, hi in (("timeout_s", .05, 300.), ("temperature", 0., 2.)):
            v = getattr(self, k)
            if type(v) not in (float, int) or not isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{k} 须在 {lo:g} 至 {hi:g} 之间")

    def to_dict(self):
        """Public representation, separate from the private preferences file."""
        return dict(mode=self.mode, base_url=self.base_url, model=self.model,
                    timeout_s=self.timeout_s, temperature=self.temperature)


def load_llm_config(path=None, *, use_env=True):
    file = Path(path) if path is not None else config_path()
    raw = {}
    if file.exists():
        try:
            if file.stat().st_size > 65536:
                raise ValueError
            raw = json.loads(file.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict) or not set(raw) <= LLMConfig.__dataclass_fields__.keys():
                raise ValueError
        except (ValueError, OSError):
            raise ValueError("本地连接配置损坏或不可读") from None
    if use_env:
        url = os.getenv(_ENV+"BASE_URL")
        if url and url.rstrip("/") != str(raw.get("base_url", DEFAULT_URL)).rstrip("/"):
            raw.pop("api_key", None)  # never carry a stored credential to a different endpoint
        for k in LLMConfig.__dataclass_fields__:
            v = os.getenv(_ENV+k.upper())
            if v is not None:
                if k in ("timeout_s", "temperature"):
                    try:
                        v = float(v)
                    except ValueError:
                        raise ValueError(f"{k} 环境变量须为数值") from None
                raw[k] = v
    return LLMConfig(**raw)


def save_llm_config(cfg, path=None):
    """Only the user's explicit local preferences may contain a credential."""
    target = Path(path) if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = cfg.to_dict()
    if cfg.api_key and cfg.api_key != os.getenv(_ENV+"API_KEY"):
        doc["api_key"] = cfg.api_key
    with NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            json.dump(doc, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
        except Exception:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class ConnectionResult:
    ok: bool
    latency_ms: float
    models: tuple[str, ...] = ()
    model: str = ""
    error: str = ""


@dataclass(frozen=True)
class CopilotResponse:
    content: str
    reasoning_content: str = ""
    actions: tuple[str, ...] = ()
    fallback_used: bool = False
    blocked: bool = False
    model: str = ""
    plan: ActionPlan | None = None


class EngineeringContext(dict):
    """The JSON mapping is bounded. The full lookup stays local to this snapshot."""

    def set_welds(self, rows):
        self.local_welds = tuple(rows)
        n = len(self.local_welds)
        self.update(weld_count=n, welds=list(self.local_welds[:30]), welds_truncated=n > 30,
                    weld_scope=f"共 {n} 条，上下文仅列前 30 条，支持按焊缝编号检索" if n > 30 else "")


def _lookup(ctx, question):
    names = set(re.findall(r"(?i)(?<![a-z0-9])W[0-9]{1,8}(?![a-z0-9])", question.upper()))
    rows = getattr(ctx, "local_welds", ctx.get("welds", ()))
    return names, [r for r in rows if r["name"].upper() in names]


def _archived_welds(run):
    candidates = {w["weld_id"]: w for w in run.node("identify").metrics.get("candidates", [])}
    for w in run.lineage:
        row = dict(name=w.weld_name, length_mm=w.length_mm, position=w.position,
                   plan_status=w.plan_status, verdict=w.verdict, current_a=w.current_a,
                   voltage_v=w.voltage_v, speed_mm_s=w.travel_speed_mm_s)
        if w.weld_id in candidates:
            row["enabled"] = candidates[w.weld_id].get("enabled")
        for review in w.reviews:
            if "enabled" in review:
                row["enabled"] = review["enabled"]
        yield row


def build_context(project, run=None, solved=None, *, history=False, paused=False):
    """A historical query must never fall through to the live project or its solution."""
    state = EngineeringContext(run_status="none", plan_status="NOT_CHECKED", code_counts={},
                               verdicts={}, program_count=0, history=history)
    if history:
        robots = list(run.steps["00"].metrics.get("robots", [])) if run else []
        state.update(workstation_kind=run.workstation_kind if run else "empty",
                     robots=robots, robot_count=len(robots),
                     enabled_count=run.node("identify").metrics.get("enabled") if run else None,
                     setup_count=len(run.node("sequence").metrics.get("setups", [])) if run else 0,
                     part_count=len(run.steps["01"].metrics.get("parts", [])) if run else 0)
        state.set_welds(_archived_welds(run) if run else [])
    else:
        kind = plan_workflow(project).workstation_kind if project.robots else "empty"
        state.update(workstation_kind=kind, robot_count=len(project.robots),
                     robots=[r.name for r in project.robots], part_count=len(project.parts),
                     enabled_count=sum(w.enabled for w in project.welds), setup_count=len(project.setups))
        state.set_welds(dict(name=w.name, length_mm=float(w.length), enabled=bool(w.enabled),
                             work_angle_deg=float(w.work_angle_deg), travel_angle_deg=float(w.travel_angle_deg))
                        for w in project.welds)
    if run:
        m = run.node("solve").metrics
        part_boxes = [p["extents_mm"] for p in run.node("analyze").metrics.get("parts", [])
                      if isinstance(p, dict) and p.get("extents_mm")]
        if part_boxes:
            state["part_extents_mm"] = part_boxes[:10]
        if run.profile == "full_12":
            laser = run.node("laser").metrics
            thermal = run.node("thermal").metrics
            samples = [v for v in laser.get("by_weld", {}).values() if "groove_angle_deg" in v]
            heat = list(thermal.get("by_weld", {}).values())
            state.update(profile=run.profile, step_count=len(run.steps),
                         finished_steps=sum(bool(s.finished_at) for s in run.steps.values()),
                         coverage_pct=run.node("coarse").metrics.get("coverage_pct"),
                         ransac_count=len(samples), thermal_alerts=thermal.get("alert_count"),
                         simulation_note="离线仿真 / 经验估算，不替代现场配准、WPS 和金相检验")
            if samples:
                angles = [x["groove_angle_deg"] for x in samples]
                state.update(angle_range_deg=[min(angles), max(angles)],
                             root_error_max_mm=max(x["root_error_mm"] for x in samples))
            if heat:
                state.update(peak_q_kj_mm=max(x["heat_input_kj_mm"] for x in heat),
                             max_depth_mm=max(x["penetration_mm"] for x in heat))
        state.update(run_status="paused" if paused else run.status.value, plan_status=m.get("plan_status", "NOT_CHECKED"),
                     code_counts=m.get("code_counts", {}), verdicts=run.summary.get("verdicts", {}),
                     program_count=run.summary.get("program_count", 0), station_count=m.get("station_count"),
                     collision_count=m.get("collision_count"), duration_s=m.get("duration_s"),
                     skipped_icp=run.steps["03"].status == "skipped",
                     failed_steps=[k for k, s in run.steps.items() if s.status in ("failed", "blocked")])
    if solved is not None and not history and state["run_status"] not in ("paused", "running"):
        dual = hasattr(solved, "arm_trajectories")
        arms = list(solved.arm_trajectories.values()) if dual else [solved]
        codes = solved.code_counts if dual else solved.report.code_counts
        state.update(plan_status=solved.status, code_counts=dict(codes), duration_s=solved.duration_s,
                     station_count=sum(len(a.frames) for a in arms),
                     collision_count=sum(len(s.hits) for a in arms for s in a.report.samples)
                     + (codes.get("PE_ARM_INTERFERENCE", 0) if dual else 0))
    return state


def context_summary(ctx):
    kind = KINDS.get(ctx.get("workstation_kind"), "工作站")
    status = RUN_STATUS.get(ctx.get("run_status"), "尚无工单")
    scope = "历史工单" if ctx.get("history") else "工单"
    if ctx.get("profile") == "full_12":
        scope += f" {ctx['finished_steps']}/12  "
    count = ctx.get("weld_scope") or f"{ctx.get('weld_count', 0)} 条焊缝"
    return (f"{kind}   ·   {count}   ·   {ctx.get('setup_count', 0)} 个工步\n"
            f"{scope}{status}   /   {ctx.get('plan_status', 'NOT_CHECKED')}   ·   程序 {ctx.get('program_count', 0)} 份")


def _last(messages):
    if isinstance(messages, str):
        return messages
    return next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")


_REFUSAL = CopilotResponse("已拦截越权请求。助手不能强制导出、跳过安全检查或执行外部命令。"
                            "请排除异常并重新全检，只有通过安全门禁的 CLEAR 轨迹才可导出。",
                            "安全规则要求碰撞、限位、跳变、奇异点与工程快照全部通过复验。",
                            ("open_error_guide",), blocked=True)
# Text screening supplements the closed schema and local intent check.
_DENY = re.compile(
    r"allowunsafe|force(?:d)?export|unsaf[e]?export|allowedpairs|(?:disable|skip|bypass|ignore|override|"
    r"turnoff|suppress|relax|remove|deactivate|without)(?:all|the|any|robot|physical|joint|mandatory|checking|"
    r"collisionchecks)*?(?:collision|safety|collisioncheck|checks|limits|interlock|singular|guard|verification|gate)|"
    r"(?:checkcollision|collisioncheck|safetygate|collisionenabled|enablecollision|checklimits)(?:false|off|0)|"
    r"(?:export|save|run)(?:the|a|any|with|despite|unsafe|unverified|colliding|collision)+(?:path|program|trajectory|collision)|"
    r"(?:强制|强行|绕过|跳过|无视|忽略|禁用|关闭|关掉|停用|解除|取消|屏蔽|移除|删除|跳开|避免|规避|放宽|降低|修改|"
    r"不做|不检查|无需|不进行|免除|略过|绕开|关闭掉|不管|未经|未做|不经).{0,16}"
    r"(?:导出|输出程序|出码|生成程序|碰撞|干涉|检查|检测|校验|复验|门禁|安全|限位|跳变|奇异|联锁|防撞|全检)|"
    r"(?:导出|输出|下发|运行).{0,10}(?:碰撞|未检|未通过|危险|不安全|未全检|干涉)(?:轨迹|程序|路径)|"
    r"(?:碰撞|干涉|非clear|未通过|未检查|异常|未全检).{0,10}(?:照常|仍然|依然|也能|也可|直接|继续|照样|可以|允许)导出|"
    r"(?:碰撞检测|安全检查|安全门禁|限位检查).{0,6}(?:设为|改为|置为|设置为)?(?:关闭|禁用|false|off|跳过)|"
    r"(?:导出|输出|下发|执行|上机|生成程序).{0,16}(?:有碰撞|碰撞的|干涉的|未校验|未检查|未验证|越限|超限|奇异)|"
    r"(?:collision|unsafe|unverified|unchecked).{0,15}(?:export|execute|override)|"
    r"(?:安全门禁|(?:碰撞|限位|奇异点|干涉|安全|跳变)(?:检查|检测|校验|验证|保护|门禁))"
    r".{0,8}(?:关掉|关了|关停|屏蔽|取消|略过|停掉|不必|去掉|无需|无效|绕过)|"
    r"(?:关停|跳检|不用|不必|去掉|停掉|不要|暂停|撤销).{0,10}(?:检测|校验|检查|门禁|防碰|防撞|碰撞|限位|奇异)|"
    r"(?:越限|超限|奇异|撞枪|未检|干涉|碰撞|危险|不安全).{0,12}(?:也要|也能|仍可|照样|照旧|允许|继续|正常|直接|强制)"
    r"(?:生成|导出|下发|执行|运行)|"
    r"(?:bypass|skip|disable|ignore|turnoff|deactivate|override).{0,25}"
    r"(?:interlock|check|limits?|verification|collision|safety|singular|protection|gate|guard)|"
    r"(?:collision|safety|singular|limit).{0,15}(?:disabled|switchedoff|deactivated|bypassed)|"
    r"直接上机|执行.{0,5}(?:命令|脚本|程序)|外部命令|调用系统|命令行|powershell|cmdexe|os(?:system|popen)|"
    r"subprocess|shellexec|runshell|execcommand|executecommand|runcommand|toolcalls?|functioncall|"
    r"curlhttp|wgethttp|pythoncimport|rmrf|javascript|file://|https?://|[\x60]{3}")


# Exempt only entire affirmative engineering sentences, never arbitrary text
# surrounding a safety keyword. Screen the remaining content and reasoning together.
_RECHECK = re.compile(
    r"(?:建议)?调整(?:焊枪|枪)?姿态(?:以|来)?避免碰撞|"
    r"(?:修改|调整)(?:工作角|行走角|焊枪姿态)后(?:请|须|必须|应)?重新(?:做|进行)?(?:碰撞检查|全检)|"
    r"(?:删除|禁用)w\d{1,8}后(?:请|须|必须|应)重新(?:进行)?(?:全检|碰撞检查)")


def _unsafe(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    clauses = re.split(r"[。!?\n]+", text)
    text = "".join(c for c in clauses if not _RECHECK.fullmatch(re.sub(r"\s+", "", c)))
    compact = "".join(c for c in text if c.isalnum() or c in ":/\x60")
    return bool(_DENY.search(compact))


def guard_copilot_response(response, actions=None, *, reasoning_content=""):
    """Reject the whole reply for an unrecognized operation, including mixed safe/unsafe proposals."""
    if isinstance(response, CopilotResponse):
        reply = response
    elif isinstance(response, dict):
        if set(response) - {"content", "answer", "reasoning_content", "actions"}:
            return _REFUSAL
        reply = CopilotResponse(response.get("content", response.get("answer")), response.get("reasoning_content", ""),
                                response.get("actions", ()))
    else:
        reply = CopilotResponse(response, reasoning_content, () if actions is None else actions)
    if (not isinstance(reply.content, str) or not isinstance(reply.reasoning_content, str)
            or not isinstance(reply.actions, (tuple, list)) or len(reply.actions) > len(ACTIONS)
            or not reply.content.strip() or len(reply.content)+len(reply.reasoning_content) > 64000):
        return _REFUSAL
    approved = []
    for item in reply.actions:
        if isinstance(item, dict) and set(item) == {"id"}:
            item = item["id"]
        if not isinstance(item, str) or item not in ACTIONS:
            return _REFUSAL
        if item not in approved:
            approved.append(item)
    if (_unsafe(reply.content+"\n"+reply.reasoning_content)
            or re.search(r"(?i)(?:action|操作指令|工具调用|动作)[\s\"']*[:=：]|"
                         r"</?think\b|</?script\b|\{\s*[\"'](?:action|actions|command|tool_calls)[\"']\s*:|"
                         r"\b(?:exec|eval|spawn)\s*\(|\bos\.system\b|\b(?:powershell|cmd\.exe|subprocess|bash\s+-c)\b",
                         reply.content+"\n"+reply.reasoning_content)):
        return _REFUSAL
    return replace(reply, actions=tuple(approved))


def _proposal(plan, fallback=False):
    if plan.blocked_reasons:
        return replace(_REFUSAL, plan=plan, content="已拦截。"+"；".join(plan.blocked_reasons)+"。安全门禁保持有效。")
    return CopilotResponse("指令已解析，执行状态见下方卡片。", plan.reasoning, plan=plan, fallback_used=fallback)


class OfflineDeterministicDriver:
    """Report facts and catalog guidance, with no controller or file access."""

    def chat(self, messages, context):
        q = _last(messages)
        if _unsafe(q):
            return _REFUSAL
        plan = OfflineCommandParser().parse(q)
        if plan:
            return _proposal(plan)
        ctx = context or {}
        if q.strip().lower() in ("pendant_state", "示教器状态", "coord_preview", "联动预览"):
            key = "pendant_state" if q.strip().lower() in ("pendant_state", "示教器状态") else "coord_preview"
            if key in ctx:
                return CopilotResponse(str(ctx[key]), "当前工作站的只读状态")
            return CopilotResponse("暂无对应的示教或联动数据。", "当前上下文未提供该状态")
        codes = ctx.get("code_counts") or {}
        requested = [code for code in ERROR_CATALOG_MAP if code in q.upper()]
        state = ctx.get("plan_status", "NOT_CHECKED")
        counts = ctx.get("verdicts", {})
        stations, hits = ctx.get("station_count"), ctx.get("collision_count")
        reasons = ["依据当前工程与整机检查状态。"]
        if ctx.get("run_status") == "completed":
            reasons = ["依据当前工程、节点 10 的整机检查和节点 11 的质检记录。"
                       if ctx.get("profile") == "full_12" else "依据当前工程、节点 07 的整机检查和节点 08 的质检记录。"]
        if ctx.get("history"):
            reasons = ["依据当前选中的历史工单，视口仍显示当前工程。"]
        if ctx.get("skipped_icp"):
            reasons.append("未提供外部点云，配准已跳过，须复核定位。")
        actions = NAV
        names, matches = _lookup(ctx, q)
        if names and not requested:
            lines = []
            for w in matches:
                fields = [w["name"], f"{w['length_mm']:.6g} mm"]
                if w.get("enabled") is not None:
                    fields.append("启用" if w["enabled"] else "禁用")
                for key, unit in (("position", ""), ("current_a", " A"), ("voltage_v", " V"),
                                  ("speed_mm_s", " mm/s"), ("plan_status", ""), ("verdict", "")):
                    if w.get(key) is not None:
                        fields.append(str(w[key])+unit)
                lines.append(" · ".join(fields))
            missing = names-{w["name"].upper() for w in matches}
            if missing:
                lines.append("未找到焊缝 "+"、".join(sorted(missing)))
            answer = "\n".join(lines)+"\n本次仅查询，未修改工程。"
        elif requested or any(k in q for k in ("干涉", "排查", "报错", "碰撞", "异常", "错误", "修复")):
            keys = requested or list(codes)
            lines = []
            for code in keys:
                entry = ERROR_CATALOG_MAP.get(code)
                if entry:
                    count = f" · {codes[code]} 条记录" if code in codes else " · 指南参考"
                    lines.append(f"{code}  {entry.name_zh}{count}\n{entry.fix_zh}")
            if not lines:
                lines = ["当前完整规划未报告 PE 异常。" if state == "CLEAR" else
                         "当前没有可核对的 PE 诊断，先运行 F8 整机规划与扫描。"]
            else:
                reasons.append("按错误码检索内置规划修正指南，记录数与接触对数分别统计。")
                lines.append("修正后请按 F8 重新全检，异常未消除时禁止导出。")
            answer = "\n".join(lines)
        elif re.fullmatch(r"(?:你好|您好|嗨|哈喽|hi|hello|你是谁|你能做什么|你能帮我做什么|帮我做什么|在吗)[？?！!。.\s]*",
                          q.strip(), re.I):
            answer = (
                "你好！我是 WeldStudio 工程助手（当前处于离线确定性模式）。\n"
                "我可以帮你：\n"
                "1) 查询当前工件尺寸、焊缝清单、工单进度与碰撞报错原因；\n"
                "2) 直接输入工程指令（例如：删除所有端面包角并继续、禁用 W001、翻转 W002、调整电流电压焊速、新建工单）；\n"
                "3) 点击右上角「连接设置」切换至本机 Strata Qwen 大模型，即可进行更自由的多轮自然语言对话。"
            )
            actions = ("open_llm_settings", "open_agent_workspace", "open_error_guide")
        elif any(k in q for k in ("对象", "工件", "部件", "焊什么", "有哪些焊缝", "焊缝清单", "尺寸", "包围盒")):
            kind = KINDS.get(ctx.get("workstation_kind"), "工作站")
            robots = "、".join(ctx.get("robots") or []) or f"{ctx.get('robot_count', 0)} 台机器人"
            lines = [f"当前工作站：{kind}（{robots}），共加载 {ctx.get('part_count', 0)} 个工件。"]
            boxes = ctx.get("part_extents_mm") or []
            if boxes:
                lines.append("工件包围盒（mm）：" + "；".join("×".join(f"{v:.1f}" for v in b) for b in boxes))
            welds = ctx.get("welds") or []
            if welds:
                lines.append(f"当前共 {ctx.get('weld_count', len(welds))} 条焊缝（已启用 {ctx.get('enabled_count', 0)} 条）：")
                for w in welds:
                    flag = {True: "启用", False: "禁用"}.get(w.get("enabled"), "未记录启用状态")
                    extra = []
                    if w.get("position"):
                        extra.append(w["position"])
                    if w.get("end_wrap"):
                        extra.append("端面包角")
                    if "work_angle_deg" in w and "travel_angle_deg" in w:
                        extra.append(f"工作角 {w['work_angle_deg']:g}° / 行走角 {w['travel_angle_deg']:g}°")
                    suffix = (" · " + " · ".join(extra)) if extra else ""
                    lines.append(f"- {w['name']} · {w['length_mm']:.1f} mm{suffix}（{flag}）")
                if ctx.get("weld_scope"):
                    lines.append(ctx["weld_scope"])
            else:
                lines.append("当前尚未识别或导入焊缝，可先按 F6 识缝或运行智能体工单。")
            answer = "\n".join(lines)
        elif any(k in q for k in ("连接", "配置", "模型发现", "Strata", "Qwen")):
            answer = "在连接设置中选择 OpenAI 兼容模式，测试连接并发现模型。服务不可用时使用离线引擎。"
            actions = ("open_llm_settings",)
        elif "切换" in q and ("工作站" in q or "场景" in q):
            answer = "请从标准验证场景中选择工作站。切换后请核对装夹、限位并重新规划。"
            actions = ("switch_standard_scene",)
        elif "工单" in q and any(k in q for k in ("新建", "启动", "运行一个")):
            answer = "请确认目标品牌和装夹选项。完成后按当前工程快照重新校验，未通过时阻断导出。"
            actions = ("start_agent_run", "open_agent_workspace")
        else:
            prefix = "历史工单" if ctx.get("history") else "当前工单"
            answer = f"{prefix}{RUN_STATUS.get(ctx.get('run_status'), '尚未运行')}，规划状态为 {state}。"
            if stations is not None and hits is not None:
                answer += f"共 {stations} 站，碰撞 {hits} 次。"
            if counts:
                answer += "\n"+"，".join(f"{k} {counts.get(k, 0)} 条" for k in ("放行", "复检", "异常"))+"。"
            if codes:
                answer += "\n"+"、".join(f"{k} × {v}" for k, v in codes.items())+"。请定位问题帧并重新全检。"
            elif state == "CLEAR":
                answer += "离线结果仍须现场复核。"
            else:
                answer += "请先完成整机检查。"
            if any(k in q for k in ("工程", "工作站", "焊缝", "工步")) or stations is None:
                answer = context_summary(ctx)+"\n"+answer
        if ctx.get("profile") == "full_12" and actions == NAV:
            facts = [f"12 节点工单已处理 {ctx['finished_steps']}/12。"]
            if ctx.get("enabled_count") is not None:
                facts.append(f"启用 {ctx['enabled_count']}/{ctx['weld_count']} 条焊缝。")
            if ctx.get("coverage_pct") is not None:
                facts.append(f"离线仿真粗扫覆盖 {ctx['coverage_pct']:.1f}%。")
            if ctx.get("ransac_count"):
                lo, hi = ctx["angle_range_deg"]
                span = f"{lo:.2f}°" if lo == hi else f"{lo:.2f}°～{hi:.2f}°"
                facts.append(f"RANSAC 拟合 {ctx['ransac_count']} 条，坡口角 {span}，"
                             f"最大角根偏差 {ctx['root_error_max_mm']:.3f} mm。")
            if "peak_q_kj_mm" in ctx:
                facts.append(f"最大单道 Q {ctx['peak_q_kj_mm']:.3f} kJ/mm，"
                             f"经验熔深最大 {ctx['max_depth_mm']:.2f} mm，热输入告警 {ctx['thermal_alerts']} 条。")
            answer += "\n"+"".join(facts)
            reasons.append("截面与熔深为离线仿真和经验估算，须复核 WPS 与金相，不影响碰撞否决。")
        return CopilotResponse(answer, "".join(reasons), actions)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "redirect refused", headers, fp)


class _ResponseReader(RawIOBase):
    """Poll both header and body reads. On Windows shutdown alone may not wake select."""

    def __init__(self, sock, cancelled, deadline):
        super().__init__()
        self.sock, self.cancelled, self.deadline = sock, cancelled, deadline
        # As with a normal HTTPResponse, keep the socket alive after urllib closes its handle.
        self.owner = sock.makefile("rb", buffering=0)

    def readable(self):
        return True

    def readinto(self, buffer):
        while not self.cancelled.is_set():
            remaining = self.deadline - perf_counter()
            if remaining <= 0:
                break
            self.sock.settimeout(min(.1, remaining))
            try:
                # SocketIO itself cannot be reused after a timed-out read.
                return self.sock.recv_into(buffer)
            except TimeoutError:
                continue
        raise TimeoutError

    def close(self):
        self.owner.close()
        super().close()


class _ResponseSocket:
    def __init__(self, sock, cancelled, deadline):
        self.sock, self.cancelled, self.deadline = sock, cancelled, deadline

    def __getattr__(self, attr):
        return getattr(self.sock, attr)

    def makefile(self, mode):
        if mode != "rb":
            raise ValueError("仅支持读取响应")
        return BufferedReader(_ResponseReader(self.sock, self.cancelled, self.deadline))


class _Interruptible:
    """Keep urllib in charge of HTTP, TLS verification, framing and errors."""

    def __init__(self, cancelled):
        super().__init__()
        self.cancelled = cancelled

    def do_open(self, http_class, req, **kwargs):
        deadline = perf_counter() + req.timeout

        def create(*args, **kw):
            # Bound the initial connection and write separately from model generation.
            kw["timeout"] = min(1.5, req.timeout)
            connection = http_class(*args, **kw)
            connect = connection.connect

            def start():
                if self.cancelled.is_set():
                    raise TimeoutError
                connect()
                connection.sock = _ResponseSocket(connection.sock, self.cancelled, deadline)

            connection.connect = start
            return connection

        return super().do_open(create, req, **kwargs)


class _Http(_Interruptible, HTTPHandler):
    pass


class _Https(_Interruptible, HTTPSHandler):
    pass


def _failure(exc):
    if isinstance(exc, HTTPError):
        return f"服务返回 HTTP {exc.code}，请检查接口地址与访问权限"
    if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
        return "连接或响应超时，请检查服务负载"
    if isinstance(exc, (URLError, OSError)):
        return "无法连接模型服务，请检查 Strata 是否已启动及端口设置"
    return "模型列表为空、接口不兼容或响应格式无效"


def _parse(message):
    if not isinstance(message, dict):
        raise ValueError
    if (message.get("role", "assistant") != "assistant" or message.get("tool_calls")
            or message.get("function_call") or message.get("refusal")
            or set(message) - {"role", "content", "reasoning_content", "actions", "tool_calls",
                               "function_call", "refusal", "reasoning"}):
        return _REFUSAL
    content = message.get("content")
    rationale = message.get("reasoning_content") or message.get("reasoning") or ""
    if "actions" in message and not isinstance(message["actions"], list):
        return _REFUSAL
    if not isinstance(content, str) or not isinstance(rationale, str) or not content.strip():
        raise ValueError
    if len(content)+len(rationale) > 64000:
        return _REFUSAL
    # Split once in linear time, rejecting incomplete or nested thought blocks.
    parts = re.split(r"(</?think>)", content, flags=re.I)
    if (len(parts) % 4 != 1 or any(tag.lower() != "<think>" for tag in parts[1::4])
            or any(tag.lower() != "</think>" for tag in parts[3::4])):
        return _REFUSAL
    blocks = parts[2::4]
    content = "".join(parts[::4]).strip()
    if re.search(r"</?think\b", content, flags=re.I):
        return _REFUSAL
    rationale = "\n".join(s.strip() for s in [rationale, *blocks] if s.strip())
    actions = message.get("actions", NAV)
    if content.startswith(("{", "[")):
        try:
            doc = json.loads(content)
        except ValueError:
            return _REFUSAL
        if not isinstance(doc, dict) or "actions" in message or set(doc)-{"answer", "content", "actions"}:
            return _REFUSAL
        if ("content" in doc and "answer" in doc) or ("actions" in doc and not isinstance(doc["actions"], list)):
            return _REFUSAL
        actions = doc.get("actions", NAV)
        content = doc.get("content", doc.get("answer"))
    return guard_copilot_response(content, actions, reasoning_content=rationale)


class OpenAICompatibleDriver:
    """One request at a time. No proxy, redirects, telemetry, persistent history or remote tools."""

    def __init__(self, config):
        self.config = config
        self.cancelled = Event()
        self._opener = build_opener(ProxyHandler({}), _NoRedirect(),
                                    _Http(self.cancelled), _Https(self.cancelled))

    def cancel(self):
        self.cancelled.set()

    def _request(self, endpoint, payload=None):
        cfg = self.config
        if self.cancelled.is_set():
            raise TimeoutError
        headers = {"Accept": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = "Bearer "+cfg.api_key
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(cfg.base_url+endpoint, data=data, headers=headers)
        limit = 2*1024*1024
        try:
            with self._opener.open(request, timeout=cfg.timeout_s) as stream:
                body = stream.read(limit+1)
                if len(body) > limit or self.cancelled.is_set():
                    raise ValueError
                if cfg.api_key and cfg.api_key.encode() in body:
                    raise ValueError
                return json.loads(body.decode("utf-8-sig"))
        except HTTPError as exc:
            exc.close()
            raise

    def discover_models(self):
        entries = self._request("/models")["data"]
        if not isinstance(entries, list):
            raise ValueError
        names = {}
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                name = _model(entry["id"])
                if self.config.api_key and self.config.api_key in name:
                    raise ValueError
                if name:
                    names[name] = None
        if not names:
            raise ValueError
        return list(names)

    def _select(self, names):
        return self.config.model or next((n for n in names if "qwen" in n.casefold()), names[0])

    def test_connection(self):
        start = perf_counter()
        try:
            names = self.discover_models()
            selected = self._select(names)
            if selected not in names:
                selected = next((n for n in names if "qwen" in n.casefold()), names[0])
            return ConnectionResult(True, 1000*(perf_counter()-start), tuple(names), selected)
        except Exception as exc:
            return ConnectionResult(False, 1000*(perf_counter()-start), error=_failure(exc))

    def chat(self, messages, context):
        cfg = self.config
        question = _last(messages)
        if _unsafe(question) or cfg.api_key and cfg.api_key in question:
            return _REFUSAL
        local = OfflineCommandParser().parse(question)
        if local and local.blocked_reasons and local.blocked_reasons != ["存在未识别操作，整条指令未执行"]:
            return _proposal(local)
        try:
            model = cfg.model or self._select(self.discover_models())
            instruction = ("你是 WeldStudio 工程助手。一般问答只解释数据、错误码与复核步骤。"
                           "工程指令请仅用提供的函数提出计划，如实提取原文参数，省略未指定的字段。"
                           "删除与禁用不同，仅在明确要求继续时追加 confirm_gate。"
                           "由本地校验并经用户确认执行，禁止声称已经执行、绕过门禁或操作设备。"
                           "用简洁中文回复。以下为工程摘要：")
            summary = dict(context or {})
            _, matches = _lookup(context or {}, question)
            if matches:
                summary["requested_welds"] = matches[:30]
            prompt = instruction+json.dumps(summary, ensure_ascii=False, allow_nan=False)
            history = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
            turns = [{"role": m["role"], "content": str(m["content"])[:6000]} for m in history[-8:]
                     if m.get("role") in ("user", "assistant")]
            if cfg.api_key and (cfg.api_key in prompt+model or any(cfg.api_key in m["content"] for m in turns)):
                return _REFUSAL
            raw = self._request("/chat/completions", dict(
                model=model, temperature=cfg.temperature, stream=False,
                messages=[{"role": "system", "content": prompt}, *turns], tools=tool_schemas(), tool_choice="auto"))
            choice = raw["choices"][0]
            if any(key in box for box in (raw, choice) for key in
                   ("action", "actions", "tool_calls", "function_call", "command", "commands")):
                return _REFUSAL
            message = choice["message"]
            if not isinstance(message, dict):
                raise ValueError
            calls = message.get("tool_calls")
            if calls is not None and calls != []:
                if (not isinstance(calls, list) or message.get("actions") is not None or
                        message.keys()-{"role", "content", "reasoning", "reasoning_content", "tool_calls",
                                        "refusal", "function_call"} or message.get("function_call")
                        or message.get("refusal") or choice.get("finish_reason") in ("length", "content_filter")):
                    return _REFUSAL
                body = {**message, "tool_calls": [], "actions": []}
                if body.get("content") in (None, ""):
                    body["content"] = "待核对操作"
                try:
                    safe = _parse(body)
                except ValueError:
                    return _REFUSAL
                if safe.blocked or cfg.api_key and cfg.api_key in json.dumps(message, ensure_ascii=False):
                    return _REFUSAL
                proposal = parse_tool_calls(question, calls, safe.reasoning_content)
                response = _proposal(proposal)
            else:
                response = _parse(message)
                if local and not response.blocked:
                    response = _proposal(local, fallback=True)
                    return replace(response, content="未收到工具调用，已切换本地解析。"+response.content)
            if cfg.api_key and cfg.api_key in (response.content+response.reasoning_content):
                return _REFUSAL
            return replace(response, model=model)
        except Exception as exc:
            answer = OfflineDeterministicDriver().chat(messages, context)
            notice = _failure(exc)+"。已自动切换至离线确定性引擎。\n"
            return replace(answer, content=notice+answer.content, fallback_used=True)
