"""Closed command vocabulary. Parsing and previewing never perform I/O or edit a project."""
from decimal import Decimal
import json
from pathlib import PureWindowsPath
import re
import unicodedata
from uuid import uuid4

from .models import AgentAction, ActionPlan, ActionResult
from .review import ANGLES, LIMITS


__all__ = ["AgentAction", "ActionPlan", "ActionResult", "OfflineCommandParser", "tool_schemas",
           "parse_tool_calls", "validate_action", "blocked", "check_instruction"]

POSITIONS = {"PB": "PB/2F", "PF": "PF/3F", "PC": "PC/2G", "PD": "PD/4F"}
SCENES = ("current", "zhongke_v1", "zhongke_v1_large", "boom_stick_cell", "dual_gantry_inverted")
BRANDS = ("kuka_krl", "fanuc_ls", "abb_rapid", "yaskawa_inform")
PROCESS = {"speed_mm_s" if k == "travel_speed_mm_s" else k: bounds for k, bounds in LIMITS.items()}
NAMES = dict(type="array", items=dict(type="string", minLength=1, maxLength=80),
             minItems=1, maxItems=500, uniqueItems=True)
CODES = dict(NAMES, items=dict(type="string", enum=[*POSITIONS, *POSITIONS.values()]))
LENGTH = dict(type="number", minimum=0., maximum=1_000_000.)
INTEGER = dict(type="integer", minimum=0, maximum=128)


def _fields(ranges):
    return {k: dict(type="number", minimum=lo, maximum=hi) for k, (lo, hi) in ranges.items()}


# Nine families. The three run controls are separate parameterless OpenAI functions.
TOOLS = {
    "filter_welds": ("modify", "筛选启用范围，保留工程条目", dict(
        disable_end_wraps=dict(type="boolean"), min_length_mm=LENGTH, max_length_mm=LENGTH,
        approx_length_mm=LENGTH, exact_length_mm=LENGTH,
        keep_names=NAMES, disable_names=NAMES, enable_names=NAMES, position_codes=CODES,
        same_size_as=dict(type="string", minLength=1, maxLength=80))),
    "delete_welds": ("destructive", "彻底删除焊缝并清理工步和程序引用", dict(
        names=NAMES, end_wraps=dict(type="boolean"), shorter_than_mm=LENGTH, longer_than_mm=LENGTH,
        approx_length_mm=LENGTH, exact_length_mm=LENGTH)),
    "flip_welds": ("modify", "翻转焊缝方向", dict(names=NAMES)),
    "set_weld_angles": ("modify", "调整工作角与行走角", dict(names=NAMES, **_fields(ANGLES))),
    "update_process": ("modify", "逐缝调整工艺参数，各道应用新值", dict(
        names=NAMES, position_codes=CODES, **_fields(PROCESS))),
    "create_and_start_run": ("modify", "新建并启动工单", dict(
        workstation=dict(type="string", enum=list(SCENES)), cad_path=dict(type="string", maxLength=500),
        target_brand=dict(type="string", enum=list(BRANDS)), profile=dict(type="string", enum=["full_12", "core_8"]),
        execution_mode=dict(type="string", enum=["gates", "auto", "step"]),
        title=dict(type="string", minLength=1, maxLength=100), review_process=dict(type="boolean"))),
    "confirm_gate": ("modify", "提交当前关卡，继续后续工序", dict(
        gate=dict(type="string", enum=["weld_review", "process_review"]))),
    "step_next": ("safe", "推进一个节点或并发波次", {}),
    "switch_to_continuous": ("modify", "切为连续运行", {}),
    "cancel_run": ("destructive", "安全停止工单并撤销未提交预览", {}),
    "optimize_weld_angles": ("modify", "调用 F9 姿态避碰寻优并复验全程", dict(names=dict(NAMES, maxItems=1))),
    "weave": ("modify", "配置单条焊缝的摆焊工艺参数", dict(names=dict(NAMES, maxItems=1), pass_index=dict(INTEGER, minimum=1, maximum=32),
        enabled=dict(type="boolean"), width_mm=dict(type="number", minimum=.1, maximum=20), frequency_hz=dict(type="number", minimum=.1, maximum=10),
        dwell_s=dict(type="number", minimum=0, maximum=2), pattern=dict(type="string", enum=["zigzag", "sinusoid", "circular", "straight"]))),
    "sense": ("modify", "规划或执行焊缝寻位传感闭环", dict(names=dict(NAMES, maxItems=1),
        mode=dict(type="string", enum=["contact", "laser", "both"]), action=dict(type="string", enum=["on", "off", "plan", "import", "apply"]),
        path=dict(type="string", maxLength=500))),
    "jog": ("modify", "示教器点动，需用户显式确认", dict(robot=dict(type="string", minLength=1, maxLength=80),
        axis=dict(type="string", minLength=1, maxLength=20), delta=dict(type="number", minimum=-1000, maximum=1000),
        frame=dict(type="string", enum=["joint", "world", "base", "tool"]))),
    "record": ("modify", "记录示教 Home 或过渡点", dict(robot=dict(type="string", minLength=1, maxLength=80),
        kind=dict(type="string", enum=["home", "point"]), name=dict(type="string", minLength=1, maxLength=80))),
    "coord": ("modify", "配置焊中变位机连续协调运动", dict(names=dict(NAMES, maxItems=1), axis=dict(type="string", minLength=1, maxLength=80),
        start_deg=dict(type="number", minimum=-3600, maximum=3600), end_deg=dict(type="number", minimum=-3600, maximum=3600),
        speed_ratio=dict(type="number", minimum=.1, maximum=1), smooth=dict(type="string", enum=["linear", "scurve"]))),
}
RISK = ("safe", "modify", "destructive")
SOLO = {"step_next", "switch_to_continuous", "cancel_run", "create_and_start_run", "optimize_weld_angles"}


def tool_schemas():
    result = []
    for name, (_, summary, fields) in TOOLS.items():
        required = ["names"] if name in ("flip_welds", "set_weld_angles", "optimize_weld_angles", "weave", "sense", "coord") else []
        required = {"weave": ["names", "pass_index", "enabled"], "sense": ["names", "action"],
                    "jog": ["robot", "axis", "delta", "frame"], "record": ["kind"],
                    "coord": ["names", "axis", "start_deg", "end_deg"]}.get(name, required)
        result.append(dict(type="function", function=dict(name=name, description=summary, parameters=dict(
            type="object", properties=fields, required=required, additionalProperties=False))))
    return result


def check_instruction(value):
    from .llm import _unsafe
    if not isinstance(value, str) or not value.strip() or len(value) > 6000:
        raise ValueError("指令为空或过长")
    text = unicodedata.normalize("NFKC", value)
    if (_unsafe(text) or ".." in text or re.search(
            r"(?i)://|%[a-f0-9]{2}|[{}<>|&\x60]|(?:执行|运行|调用)(?:系统|外部|未知|工具)|"
            r"(?:删除|清空|移除|删掉|移除).{0,30}(?:系统|文件|目录|磁盘|注册表|[a-z]:|[/\\](?![23][FG]))|"
            r"强行|强制|未经确认|免确认|任意命令|不经确认|不做全检|跳过复核|不检查|"
            r"\b(?:cmd|bash|eval|exec|shell|python|powershell|del|format|unlink|shutdown)\b|"
            r"\b[a-z][a-z0-9_]*_[a-z0-9_]+\s*\(|\.(?:exe|com|ps1|bat|cmd|sh|dll|py|ini|sys|lnk)\b", text)
            or any(unicodedata.category(c) == "Cf" for c in text)):
        raise ValueError("含越权、路径或绕过安全检查的内容，整条指令已拒绝")
    return text.strip()


def cad_path(value):
    path = PureWindowsPath(value)
    parts = path.parts[1:] if path.anchor else path.parts
    if (not parts or path.suffix.lower() not in {".stp", ".step", ".igs", ".iges", ".stl"}
            or path.drive and not re.fullmatch("[A-Za-z]:", path.drive)
            or path.anchor and not path.is_absolute() or path.is_reserved()
            or any(re.search(r'[:*?"<>|]', s) or s.endswith((" ", ".")) for s in parts)
            or path.is_absolute() and parts[0].casefold() in ("windows", "program files", "programdata", "system32")):
        raise ValueError("只接受本机 CAD 路径，禁止系统路径、网络路径和越界访问")
    return value


def _clean(value, schema):
    kind = schema["type"]
    if kind == "array":
        if type(value) is not list or not 1 <= len(value) <= schema["maxItems"]:
            raise ValueError("焊缝名称或焊位清单无效")
        items = [_clean(v, schema["items"]) for v in value]
        if len({v.casefold() for v in items}) != len(items):
            raise ValueError("清单含重复条目")
        return items
    if kind == "number":
        if type(value) not in (int, float) or not schema["minimum"] <= value <= schema["maximum"]:
            raise ValueError(f"数值超出范围 {schema['minimum']:g} 至 {schema['maximum']:g}")
        return float(value)
    if kind == "integer":
        if type(value) is not int or not schema["minimum"] <= value <= schema["maximum"]:
            raise ValueError("整数参数超出范围")
        return value
    if kind == "boolean":
        if type(value) is not bool:
            raise ValueError("开关须为布尔值")
        return value
    if (not isinstance(value, str) or value.strip() != value or not value.isprintable()
            or len(value) > schema.get("maxLength", 80) or "enum" in schema and value not in schema["enum"]):
        raise ValueError("名称、选项或参数类型无效")
    check_instruction(value)
    return value


def validate_action(tool, params):
    if not isinstance(tool, str) or tool not in TOOLS or not isinstance(params, dict):
        raise ValueError("未授权的工程工具或参数格式")
    risk, label, fields = TOOLS[tool]
    if not params.keys() <= fields.keys():
        raise ValueError("工具参数包含未授权字段")
    p = {k: _clean(v, fields[k]) for k, v in params.items()}
    if "position_codes" in p:
        p["position_codes"] = [POSITIONS.get(x, x) for x in p["position_codes"]]
        if len(set(p["position_codes"])) != len(p["position_codes"]):
            raise ValueError("焊位清单含重复条目")
    if tool == "filter_welds":
        one = set(p)-{"min_length_mm", "max_length_mm"}
        if len(one)+bool(set(p)-one) != 1 or p.get("disable_end_wraps", True) is False:
            raise ValueError("每次筛选须指定一个明确条件或长度区间")
        if p.get("min_length_mm", 0) > p.get("max_length_mm", 1e6):
            raise ValueError("长度区间上下限颠倒")
    if any(p.get(k, 1) <= 0 for k in ("approx_length_mm", "exact_length_mm")):
        raise ValueError("目标焊缝尺寸须大于 0")
    if tool == "delete_welds" and (len(p) != 1 or p.get("end_wraps", True) is False):
        raise ValueError("删除必须限定具体名称或一个明确条件")
    if tool in ("flip_welds", "set_weld_angles", "optimize_weld_angles") and "names" not in p:
        raise ValueError("请指定焊缝名称")
    if tool == "set_weld_angles" and not p.keys() & ANGLES.keys():
        raise ValueError("请指定工作角或行走角")
    if tool == "update_process" and (not p.keys() & PROCESS.keys() or
                                     len(p.keys() & {"names", "position_codes"}) != 1):
        raise ValueError("请指定焊缝名称或焊位，以及需要调整的参数")
    if tool == "create_and_start_run":
        if "cad_path" in p:
            cad_path(p["cad_path"])
        if p.get("review_process") and p.get("execution_mode", "gates") != "gates":
            raise ValueError("工艺复核需使用关键关卡模式")
    if tool == "weave":
        if (not {"names", "enabled", "pass_index"} <= p.keys() or not 1 <= p["pass_index"] <= 32
                or not p["enabled"] and len(p) != 3):
            raise ValueError("摆焊指令需要焊缝名称和参数")
    if tool == "sense" and ("names" not in p or "action" not in p):
        raise ValueError("寻位指令需要焊缝名称和模式或动作")
    if tool == "sense":
        if (p.get("action") == "import") != ("path" in p):
            raise ValueError("仅测量导入操作需要文件路径")
        if "path" in p:
            path = PureWindowsPath(p["path"])
            if path.suffix.lower() not in {".xyz", ".ply", ".pcd", ".csv"}:
                raise ValueError("请指定测量文件")
            cad_path(str(path.with_suffix(".stp")))
    if tool == "jog" and p.get("frame", "joint") == "joint" and not re.fullmatch(r"J[1-9][0-9]*", p.get("axis", ""), re.I):
        raise ValueError("关节点动轴应为 J1、J2 等")
    if tool == "jog":
        if not {"axis", "robot", "delta", "frame"} <= p.keys() or not p["delta"]:
            raise ValueError("点动参数不完整")
        if p["frame"] != "joint" and (p["axis"] != "TCP" or abs(p["delta"]) > 20):
            raise ValueError("TCP 点动增量应在 20 mm 内")
    if tool == "record" and ("kind" not in p or ("robot" if p["kind"] == "home" else "name") not in p):
        raise ValueError("记录指令需要 home 或 point")
    if tool == "coord" and not {"names", "axis", "start_deg", "end_deg"} <= p.keys():
        raise ValueError("协调指令缺少焊缝、外轴或起止角")
    return AgentAction(tool, p, risk, label)


def blocked(text, reason, source="offline_parser"):
    return ActionPlan(uuid4().hex, text, source, "本地白名单校验未通过", [], "destructive", [], [str(reason)])


def make_plan(text, pairs, source="offline_parser", reasoning="按中文指令中的操作、焊缝编号及物理量解析"):
    check_instruction(text)
    actions = [validate_action(name, params) for name, params in pairs]
    if len(actions) > 1 and any(a.tool in ("weave", "sense", "jog", "record", "coord") for a in actions):
        raise ValueError("请逐条确认高阶工程指令")
    if not 1 <= len(actions) <= 12:
        raise ValueError("动作数量无效")
    if len(actions) > 1 and (any(a.tool in SOLO for a in actions) or
                             any(a.tool == "confirm_gate" for a in actions[:-1])):
        raise ValueError("控制、建单、寻优需单独执行，关卡确认只能作为最后一步")
    risk = max((a.risk for a in actions), key=RISK.index)
    lines = [a.summary+"  "+str(a.params) if a.params else a.summary for a in actions]
    return ActionPlan(uuid4().hex, text, source, reasoning, actions, risk, lines)


def _unique(entries):
    result = dict(entries)
    if len(result) != len(entries):
        raise ValueError("重复参数")
    return result


def parse_tool_calls(text, calls, reasoning=""):
    """Malformed or unsafe tool proposals never fall back to a partial command."""
    try:
        if not isinstance(calls, list) or not 1 <= len(calls) <= 12:
            raise ValueError
        pairs = []
        for item in calls:
            if (not isinstance(item, dict) or item.keys()-{"id", "type", "function", "index"}
                    or item.get("type") != "function" or not isinstance(item.get("function"), dict)
                    or item["function"].keys() != {"name", "arguments"}
                    or not isinstance(item.get("id", ""), str) or type(item.get("index", 0)) is not int):
                raise ValueError
            f = item["function"]
            raw = f["arguments"]
            if not isinstance(raw, str) or len(raw) > 32000:
                raise ValueError
            pairs.append((f["name"], json.loads(raw, object_pairs_hook=_unique)))
        plan = make_plan(text, pairs, "strata_llm", reasoning or "Strata 工具提案，经本机逐项校验")
        local = OfflineCommandParser().parse(text)
        if not local or local.blocked_reasons:
            raise ValueError("当前输入未明确授权此操作")
        if [(a.tool, a.params) for a in plan.actions] != [(a.tool, a.params) for a in local.actions]:
            raise ValueError("模型提案与指令的动作或范围不一致")
        return plan
    except (ValueError, TypeError, RecursionError, OverflowError):
        return blocked(text, "已拒绝未授权、参数非法或与原始指令不符的工具提案", "strata_llm")


_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_NAME = r"(?i:W[0-9]{1,8})"
_NAMES = _NAME+r"(?:(?:和|及|、|与|,| +)"+_NAME+r")*"
_POSITION = {"立焊": "PF", "平角焊": "PB", "平焊": "PB", "横焊": "PC", "仰焊": "PD"}
_FIELD = {"工作角": ("work_angle_deg", "度|°"), "行走角": ("travel_angle_deg", "度|°"),
          "电流": ("current_a", "安培|安|A"), "电压": ("voltage_v", "伏特|伏|V"),
          "焊速": ("speed_mm_s", "mm/s|毫米/秒"), "速度": ("speed_mm_s", "mm/s|毫米/秒")}


def _names(text):
    return [k.upper() for k in re.findall(_NAME, text)]


def _parameters(s):
    fields = {}
    while s:
        keyword = next((k for k in _FIELD if s.startswith(k)), None)
        if not keyword:
            raise ValueError("有无法识别的参数或附加指令")
        key, unit = _FIELD[keyword]
        pattern = keyword+r"(?:调整到|调整为|设为|调到|改为|改成|设置为|设成|调为|=|:|到)?("+_NUMBER+r")(?:"+unit+r")"
        m = re.match(pattern, s, re.I)
        if not m or key in fields:
            raise ValueError(f"请明确{keyword}数值及单位（{unit.split('|')[-1]}），并核对重复字段")
        fields[key] = float(m[1])
        s = s[m.end():].lstrip("、,和及")
    return fields


def _create(text):
    p = {}
    text = text.replace("，", ",")
    title = re.search(r'(?:工单名(?:称)?|命名)(?:为|叫|:)?\s*["「“]?([^,。；;”」"]+)[」”"]?', text)
    if title:
        p["title"] = title[1].strip()
        text = text[:title.start()]+text[title.end():]
    cad = re.search(r'(?:导入|加载|打开|CAD[: ]+)\s*["“]?([^,;；"”]+?)["”]?(?=[,;；]|$)', text, re.I)
    if cad:
        p["cad_path"] = cad[1].strip()
        text = text[:cad.start()]+text[cad.end():]
    elif re.search(r"导入|加载|[A-Za-z]:[\\/]|[.](?:step|stp|igs|iges|stl)\b", text, re.I):
        raise ValueError("请用“导入 文件路径，”指定一个本地 CAD 工件")
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()
    for expr, value in [(r"(?:中科(?:1\.0)?)?大型地轨", "zhongke_v1_large"),
                        (r"中科(?:1\.0)?(?:标准)?", "zhongke_v1"), ("动臂斗杆(?:多导轨)?", "boom_stick_cell"),
                        ("双臂倒挂龙门", "dual_gantry_inverted")]:
        if re.search(expr, s):
            p["workstation"] = value
            s = re.sub(expr, "", s, count=1)
            break
    for expr, key in [("kuka(?:krl)?", "kuka_krl"), ("fanuc(?:ls)?", "fanuc_ls"),
                      ("abb(?:rapid)?", "abb_rapid"), ("yaskawa(?:inform)?|安川", "yaskawa_inform")]:
        if re.search(expr, s):
            p["target_brand"] = key
            s = re.sub(expr, "", s, count=1)
            break
    for word, key in [("全自动|自动运行|自动托管", "auto"), ("单步(?:确认|运行)?", "step"),
                      ("(?:关键关卡)?人工确认|识缝后(?:停下来|暂停)?确认", "gates")]:
        if re.search(word, s):
            p["execution_mode"] = key
            s = re.sub(word, "", s, count=1)
            break
    if re.search(r"工艺(?:参数)?(?:推荐)?后(?:也)?(?:暂停)?确认", s):
        p["review_process"] = True
        s = re.sub(r"工艺(?:参数)?(?:推荐)?后(?:也)?(?:暂停)?确认", "", s)
    m = re.search(r"(12|8)(?:个)?节点", s)
    if m:
        p["profile"] = "full_12" if m[1] == "12" else "core_8"
        s = s[:m.start()]+s[m.end():]
    if re.sub(r"请|帮我|新建|创建|启动|工单|当前|沿用|工件|工作站|标准|焊接|一键|完整|核心|站|用|并|控制|模式|一个|[,;；、]", "", s.replace(
            "导出", "" if "target_brand" in p else "导出")):
        raise ValueError("新建工单含未知选项，请核对工作站、品牌和文件路径")
    return [("create_and_start_run", p)]


def _edit(s):
    s = re.sub(r"的(?=焊缝|工作角|行走角|电流|电压|焊速|速度|方向)", "", _phrase(s))
    m = re.fullmatch(r"(?:删除|彻底删除|删掉|移除|禁用|取消勾选|取消掉|取消|剔除|去掉|排除|只保留|仅保留|启用)(.+)", s)
    if m:
        target = re.sub(r"^(?:所有|全部)", "", m[1]).removesuffix("焊缝")
        target = target.removeprefix("焊缝")
        delete = s.startswith(("删", "彻底", "移除"))
        tool = "delete_welds" if delete else "filter_welds"
        keep = "保留" in s
        if re.fullmatch(_NAMES, target):
            key = "names" if delete else "keep_names" if keep else "enable_names" if s.startswith("启用") else "disable_names"
            return tool, {key: _names(target)}
        if target == "端面包角" and not keep and not s.startswith("启用"):
            return tool, {"end_wraps" if delete else "disable_end_wraps": True}
        if not keep and not s.startswith("启用"):
            condition = _length_condition(target, delete)
            if condition:
                return tool, condition
        if keep and target.upper() in (*POSITIONS, *POSITIONS.values(), *_POSITION):
            return tool, {"position_codes": [_POSITION.get(target, target.upper())]}
        m = re.fullmatch(r"(?:与|和)?("+_NAME+r")同尺寸(?:同类)?", target)
        if m and not (delete or keep or s.startswith("启用")):
            return tool, {"same_size_as": m[1].upper()}
        raise ValueError("请明确指定焊缝名称或筛选条件，不支持无范围清空")
    m = re.fullmatch(r"(?:翻转(?:焊缝)?("+_NAMES+r")(?:方向)?|("+_NAMES+r")(?:翻转方向|方向翻转|翻转|反向))", s)
    if m:
        return "flip_welds", dict(names=_names(s))
    m = re.fullmatch(r"("+_NAME+r")(?:做|进行|执行)?(?:姿态|枪姿)?(?:避碰)?寻优", s)
    if m:
        return "optimize_weld_angles", dict(names=_names(s))
    m = re.fullmatch(r"("+_NAMES+r"|立焊|平角焊|平焊|横焊|仰焊|P[BFCD](?:/[23][FG]|/4F)?)(?:缝|焊缝)?(.+)", s, re.I)
    if m:
        fields = _parameters(m[2])
        if m[1].upper().startswith("W"):
            fields["names"] = _names(m[1])
        else:
            fields["position_codes"] = [_POSITION.get(m[1], m[1].upper())]
        return ("set_weld_angles" if fields.keys() & ANGLES.keys() else "update_process"), fields
    raise ValueError("存在未识别操作，整条指令未执行")


_UNITS = {"mm": 1, "毫米": 1, "cm": 10, "厘米": 10, "m": 1000, "米": 1000}
_UNIT = "|".join(_UNITS)
_QUANTITY = re.compile(r"("+_NUMBER+r")("+_UNIT+r")", re.I)


def _millimetres(value, unit):
    return float(Decimal(value)*_UNITS[unit.lower()])


def length_label(text, value):
    """Only display a source unit if its conversion matches this validated threshold."""
    raw = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    for number, unit in _QUANTITY.findall(raw):
        if _UNITS[unit.lower()] != 1 and _millimetres(number, unit) == value:
            return f"{value:g} mm（{number} {unit}）"
    return f"{value:g} mm"


def _length_condition(target, delete):
    m = re.fullmatch(r"(?:长度|尺寸)?(小于|短于|低于|大于|长于|超过)("
                     + _NUMBER + r")("+_UNIT+r")?", target, re.I)
    if m:
        if not m[3]:
            raise ValueError("请注明长度单位（mm、cm 或 m）")
        less = m[1] in ("小于", "短于", "低于")
        field = ("shorter_than_mm" if less else "longer_than_mm") if delete else (
            "min_length_mm" if less else "max_length_mm")
        return {field: _millimetres(m[2], m[3])}
    m = re.fullmatch(r"(长度|尺寸)?(严格等于|等于|=|大约|约等于|约为|约|大概|为|是)?("
                     + _NUMBER + r")("+_UNIT+r")?(左右)?", target, re.I)
    if not m:
        return None
    if not m[4]:
        raise ValueError("请注明长度单位（mm、cm 或 m）")
    exact = m[2] in ("严格等于", "等于", "=")
    if exact and m[5]:
        raise ValueError("等于与左右含义冲突，请选择精确或近似匹配")
    # Existing unqualified size commands retain their disclosed approximate match.
    return {"exact_length_mm" if exact else "approx_length_mm": _millimetres(m[3], m[4])}


def _phrase(s):
    """Recognize object-first phrasing only if the whole clause is accounted for."""
    s = re.sub(r"^(?:请|帮我|将|把|对|再|然后)+", "", s)
    m = re.fullmatch(r"取消(?:焊缝)?("+_NAMES+r")(?:的)?勾选", s)
    if m:
        return "禁用"+m[1]
    m = re.fullmatch(r"(?:还有几个(?=尺寸|长度))?(.+?)焊缝"
                     r"(?:,?但(?:他们|它们)?(?:实际上)?不是焊缝,?)?"
                     r"(?:要|请)?(删掉|删除|移除|禁用|取消掉|取消勾选|取消|剔除)(?:这些)?", s)
    if m:
        return m[2]+m[1].removesuffix("的")
    return s


def _check_scopes(pairs):
    """Never let a later clause silently override a scope, direction or setpoint."""
    keep = [p for tool, p in pairs if tool == "filter_welds" and p.keys() & {"keep_names", "position_codes"}]
    if keep and sum(tool == "filter_welds" for tool, _ in pairs) > 1:
        raise ValueError("保留范围与其他筛选条件重复，请指定一份保留清单")
    edits = {}
    for tool, params in pairs:
        if keep and params is not keep[0]:
            if "keep_names" not in keep[0] or "names" not in params:
                raise ValueError("无法核对保留范围，请按编号分别指定")
            if tool != "delete_welds" and not set(params["names"]) <= set(keep[0]["keep_names"]):
                raise ValueError("目标不在保留清单内，请核对编号")
        for key in ("names", "disable_names", "enable_names", "keep_names", "position_codes"):
            for name in params.get(key, ()):
                previous = edits.setdefault(POSITIONS.get(name, name), set())
                fields = params.keys() & (ANGLES.keys() | PROCESS.keys())
                intents = fields or {tool if key == "names" else key}
                if previous and (previous & intents or
                                 (previous | intents) & {"delete_welds", "disable_names"}):
                    raise ValueError(f"{name} 的操作重复或相互冲突，请重新说明")
                previous.update(intents)


def _clauses(s):
    # A trailing hold applies to the gate, never to the preceding edit.
    hold = re.search(r"[,;、]?(?:但|但是)?(?:暂时|暂|先)?(?:不要|别|不)(?:继续(?:规划|运行|工单)?|提交(?:关卡)?)$", s)
    if hold:
        s = s[:hold.start()]
    if re.search(r"别|不要|勿|禁止|不许|不准|暂不|先不|不想|不应|无需", s):
        raise ValueError("检测到否定或冲突的指令，未执行，请明确需要的操作")
    end = re.search(r"(?:[,;、]|并且|并|然后|再)*(?:请)?(?:确认(?:当前)?(?:焊缝|工艺|关卡)?(?:并)?继续(?:规划|运行|工单)?|"
                    r"继续(?:规划|运行|工单)?|确认(?:当前)?关卡)$", s)
    if end:
        if hold:
            raise ValueError("继续与暂停要求冲突，请重新说明")
        s = s[:end.start()].rstrip(",;、")
    preserve = re.fullmatch(r"(.+?)[,;、](?:但)?保留(?:焊缝)?("+_NAMES+r")", s)
    if preserve:
        tool, p = _edit(preserve[1])
        if (tool != "delete_welds" or "names" not in p
                or set(p["names"]).intersection(_names(preserve[2]))):
            raise ValueError("删除与保留范围不明确，请按编号分别指定")
        pairs = [(tool, p)]
    else:
        fields = re.split(r"[,;、]?(?:然后|并且|并|再)|;|[,、](?=(?:把|将|删除|禁用|取消|去掉|翻转|只保留|对))",
                          s) if s else []
        pairs = [_edit(f) for f in fields]
    _check_scopes(pairs)
    if end:
        pairs.append(("confirm_gate", {}))
    return pairs


def _question(s):
    return ("?" in s or re.match(r"^(?:请|我想|帮我)?(?:如何|怎样|怎么|为什么|请问|查看|排查|分析|解释|介绍|查询|"
                                 r"汇总|是不是|有没有|能否|能不能|是否|可否|可以|应不应该|要不要|该不该)", s)
            or re.search(r"吗$|呢$|有什么影响|会怎样|会怎么样|有什么后果|什么意思", s))


def _m15_action(text):
    """Parse compact M15 command forms before the general Chinese editor parser."""
    s = unicodedata.normalize("NFKC", text).strip().strip("。.!！")
    m = re.fullmatch(r"(?i)weave\s+(W\d+)\s+(?:pass\s*)?(\d+)\s+(on|off)(?:\s+([0-9.]+))?(?:\s+([0-9.]+))?(?:\s+([0-9.]+))?(?:\s+(zigzag|sinusoid|circular|straight))?", s)
    if m:
        p = {"names": [m[1].upper()], "pass_index": int(m[2]), "enabled": m[3].lower() == "on"}
        if m[4] is not None: p["width_mm"] = float(m[4])
        if m[5] is not None: p["frequency_hz"] = float(m[5])
        if m[6] is not None: p["dwell_s"] = float(m[6])
        if m[7] is not None: p["pattern"] = m[7].lower()
        return [("weave", p)]
    m = re.fullmatch(r"(?i)sense\s+(W\d+)\s+(contact|laser|both|on|off|plan|import|apply)(?:\s+(.+))?", s)
    if m:
        action = m[2].lower(); p = {"names": [m[1].upper()]}
        if action in ("contact", "laser", "both"): p["mode"] = action; p["action"] = "plan"
        else: p["action"] = action; p["mode"] = "contact"
        if m[3]: p["path"] = m[3].strip().strip('"')
        return [("sense", p)]
    m = re.fullmatch(r"(?i)jog\s+(\S+)\s+(J\d+|tcp)\s+([+-]?[0-9.]+)(?:\s+(world|base|tool|joint))?", s)
    if m:
        return [("jog", {"robot": m[1], "axis": m[2].upper(), "delta": float(m[3]), "frame": (m[4] or ("tool" if m[2].lower() == "tcp" else "joint")).lower()})]
    m = re.fullmatch(r"(?i)record\s+(home|point)\s+(\S+)(?:\s+(\S+))?", s)
    if m:
        if m[3]:
            raise ValueError("记录指令多余参数")
        p = {"kind": m[1].lower(), "robot" if m[1].lower() == "home" else "name": m[2]}
        return [("record", p)]
    m = re.fullmatch(r"(?i)coord\s+(W\d+)\s+(\S+)\s+([+-]?[0-9.]+)(?:\s*(?:to|至)\s*|\s+)([+-]?[0-9.]+)(?:\s+(scurve|linear))?(?:\s+([0-9.]+))?", s)
    if m:
        return [("coord", {"names": [m[1].upper()], "axis": m[2], "start_deg": float(m[3]),
                            "end_deg": float(m[4]), "smooth": (m[5] or "linear").lower(), "speed_ratio": float(m[6] or 1.)})]
    return None


class OfflineCommandParser:
    """Return None for questions. A command must parse fully before any proposal."""

    def parse(self, instruction):
        try:
            text = check_instruction(instruction).strip("。! ")
            s = re.sub(r"\s+", "", text)
            if _question(s):
                return None
            compact = _m15_action(text)
            if compact is not None:
                return make_plan(instruction, compact)
            if re.search(r"\bPE_[A-Z_]+\b", text) and not re.search("删除|禁用|翻转|继续|启动|新建", text):
                return None
            if re.search(r"新建|创建|启动.{0,12}工单", text):
                # Preserve legal full-width colons in local CAD paths.
                return make_plan(instruction, _create(instruction.strip().strip("。!！ ")))
            for pattern, name in [(r"(?:执行)?下一步", "step_next"), (r"切(?:为|换到|换为)连续运行", "switch_to_continuous"),
                                  (r"(?:停止|取消|终止)(?:当前)?工单", "cancel_run")]:
                if re.fullmatch("(?:请)?"+pattern, s):
                    return make_plan(instruction, [(name, {})])
            if not re.search(r"删除|清空|删掉|移除|禁用|取消|去掉|排除|剔除|保留|启用|翻转|反向|寻优|"
                             r"确认|继续|下一步|连续运行|停止工单|(?:工作角|行走角|电流|电压|焊速|速度).{0,6}"
                             r"(?:[-+0-9]|调|改|设)|(?<!pe_)[a-z]+_[a-z_]+", s, re.I):
                return None
            if re.search(r"\d\s+\d", text):
                raise ValueError("编号或数值中含空格，请明确分隔目标及参数")
            return make_plan(instruction, _clauses(s))
        except (ValueError, TypeError, OverflowError) as exc:
            return blocked(instruction, str(exc))
