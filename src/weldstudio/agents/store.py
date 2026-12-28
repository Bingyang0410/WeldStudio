"""One-directory publication. Callers using a custom root pass it to both list_runs and load_run."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .models import ArtifactRef, WorkflowRun


DEFAULT_BASE = Path("outputs/agent_runs")
_RUN = re.compile(r"RUN-[0-9]{8}-[0-9]{6}-[a-zA-Z0-9]{1,64}")
_NAME = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,160}")


def encode(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode("utf-8")


def _check(path):
    if ".." in path.parts or path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError("拒绝越界路径、符号链接或目录联接")
    return path


def _root(base_dir):
    path = Path(DEFAULT_BASE if base_dir is None else base_dir)
    for p in (*path.parents, path):
        _check(p)
    return path.resolve()


def _child(parent, name):
    if (not _NAME.fullmatch(name) or name.endswith(".") or ".." in name
            or Path(name).is_reserved()):
        raise ValueError("非法归档文件名")
    path = _check(parent/name)
    if path.resolve().parent != parent.resolve():
        raise ValueError("归档路径越界")
    return path


def _run_dir(base, directory):
    path = _check(Path(directory))
    if not _RUN.fullmatch(path.name):
        raise ValueError("无效工单编号")
    dest = _child(base, path.name)
    if path.anchor and not path.is_absolute():
        raise ValueError("工单路径缺少完整盘符或根目录")
    if len(path.parts) != 1 and (path.absolute().parent != base or path.resolve() != dest):
        raise ValueError("工单路径越界")
    return dest


def list_runs(base_dir=None):
    """Newest run names first. In-progress work is not exposed."""
    base = _root(base_dir)
    if not base.exists():
        return []
    return sorted((_run_dir(base, p) for p in base.iterdir()
                   if _RUN.fullmatch(p.name) and p.is_dir()), reverse=True)


def run_title(run_dir, base_dir=None):
    """Read a display label only. Always use load_run for verified details."""
    folder = _run_dir(_root(base_dir), run_dir)
    raw = json.loads(_child(folder, "manifest.json").read_text(encoding="utf-8"))
    return raw.get("title", "")


def step_path(step):
    return f"steps/{step.code}_{step.agent_id}.json"


def _file(folder, relative, group):
    prefix = group+"/"
    if not relative.startswith(prefix):
        raise ValueError("归档引用路径越界")
    return _child(_child(folder, group), relative[len(prefix):])


def load_run(run_dir, base_dir=None):
    folder = _run_dir(_root(base_dir), run_dir)
    raw = json.loads(_child(folder, "manifest.json").read_text(encoding="utf-8"))
    run = WorkflowRun.from_dict(raw)
    if (run.run_id != folder.name or run.step_order != run.plan.step_order
            or run.step_order != tuple(run.steps) or run.workstation_kind != run.plan.workstation_kind
            or run.target_brand != run.plan.target_brand):
        raise ValueError("工单目录或计划与清单不一致")
    if run.summary.get("gantry") != run.steps["00"].metrics.get("gantry"):
        raise ValueError("双臂配置与总控节点记录不一致")
    if _child(folder, "lineage.json").read_bytes() != encode(raw["lineage"]):
        raise ValueError("血缘数据与清单不一致")
    specs = {s.id: s for s in run.plan.steps}
    if len(specs) != len(run.plan.steps) or set(specs) != set(run.steps):
        raise ValueError("工单节点清单不完整")
    seen, prior = set(), set()
    for key, step in run.steps.items():
        spec = specs[key]
        if step.code != spec.code or not set(spec.deps) <= prior:
            raise ValueError("工单节点或依赖顺序错误")
        prior.add(key)
        deps = [run.steps[k] for k in spec.deps]
        valid = {step_path(s) for s in deps} | {a.path for s in deps for a in s.outputs}
        if not set(step.inputs) <= (valid if deps else {"project"}):
            raise ValueError("工单输入越界或未登记")
        path = _file(folder, step_path(step), "steps")
        if step.agent_id != key or path.read_bytes() != encode(raw["steps"][key]):
            raise ValueError("节点数据与清单不一致")
        for ref in step.outputs:
            path = _file(folder, ref.path, "artifacts")
            if (path in seen or path.stat().st_size != ref.size_bytes
                    or sha256(path.read_bytes()).hexdigest() != ref.sha256):
                raise ValueError("工单产出重复、大小或 SHA-256 不一致")
            seen.add(path)
    if seen != set(_child(folder, "artifacts").iterdir()):
        raise ValueError("存在未登记的工单产出")
    valid_steps = {s.code: step_path(s) for s in run.steps.values()}
    programs = {a.path for s in run.steps.values() for a in s.outputs if a.kind == "program"}
    for row in run.lineage:
        if (any(valid_steps.get(k) != v for k, v in row.step_refs.items())
                or not set(row.exported_files) <= programs):
            raise ValueError("血缘引用越界或文件未登记")
    return run


class Archive:
    def __init__(self, folder):
        self.folder = folder
        (folder/"steps").mkdir()
        (folder/"artifacts").mkdir()

    def artifact(self, name, data, kind, label):
        path = _child(self.folder/"artifacts", name)
        with path.open("xb") as stream:
            stream.write(data)
        return ArtifactRef(label, "artifacts/"+name, kind, len(data), sha256(data).hexdigest())

    def step(self, result):
        _file(self.folder, step_path(result), "steps").write_bytes(encode(result.to_dict()))

    def finish(self, run):
        gantry = run.steps["00"].metrics.get("gantry")
        if gantry:
            run.summary["gantry"] = gantry
        doc = run.to_dict()
        (self.folder/"lineage.json").write_bytes(encode(doc["lineage"]))
        (self.folder/"manifest.json").write_bytes(encode(doc))


@contextmanager
def archive_run(run, base_dir=None):
    """Publish programs, reports and their verified manifest together or none of them."""
    base = _root(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    target = _run_dir(base, run.run_id)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=".work-", dir=base) as tmp:
        staged = Path(tmp)/run.run_id
        staged.mkdir()
        archive = Archive(staged)
        yield archive
        archive.finish(run)
        load_run(staged, base_dir=tmp)
        staged.rename(target)
