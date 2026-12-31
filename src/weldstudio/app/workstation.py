"""Main-thread glue for a cell, program, background scan and inspected station."""
from bisect import bisect_left
from copy import deepcopy
from dataclasses import replace

from PySide6.QtCore import QObject, Qt, QTimer, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHeaderView, QTableWidgetItem

from weldstudio.collision.scene import build_dual_home_world, check_world
from weldstudio.core.models import (
    DUAL_PE_CODES, PE_COLLISION, PE_IK_NO_CONVERGE, PE_IK_UNREACHABLE, PE_JOINT_FLIP,
    PE_JOINT_LIMIT, PE_JOINT_WRAP, PE_NOT_CHECKED, PE_SADDLE_GAP, PE_SINGULARITY, WeldError, uid,
)
from weldstudio.core.project_io import validate_project
from weldstudio.robot import load_robot
from weldstudio.robot.dual_arm import STRATEGY_SPATIAL, DualAssignmentResult, assign_dual_welds
from weldstudio.trajectory.diagnostics import (
    ERROR_CATALOG_MAP, diagnose_plan, diagnose_station, fully_clear, summarize_plan_errors,
)
from weldstudio.trajectory.dual_plan import DualPlaybackFrame, DualSolvedTrajectory
from weldstudio.trajectory.program import home_axes, make_program
from .robot_view import RobotView
from weldstudio.trajectory.positioner_opt import workpiece_positioner
from .scan_worker import AngleScan, DualScan, HealScan, ScanJobs, PositionerScan
from .timeline import PHASE


def describe(event):
    d = event.detail if isinstance(event.detail, dict) else {}
    code = event.code
    if code == PE_SADDLE_GAP:
        return f"双滑鞍间距不足：实测 {d['gap_mm']:.2f} mm / 最小要求 {d['min_gap_mm']:.2f} mm"
    if code == PE_COLLISION or code in DUAL_PE_CODES:
        point = d.get("point_mm")
        where = "   @   "+", ".join(f"{x:.1f}" for x in point)+" mm" if point else ""
        return "  /  ".join(d.get("names", ()))+where
    if code == PE_JOINT_LIMIT:
        if not {"joint", "q", "limit"} <= d.keys():
            return "关节或外轴超限，请检查软硬限位"
        unit = d.get("unit", "" if "/" in d["joint"] else "°")
        return (f"关节超限：{d['joint']} = {d['q']:.1f}{unit}    "
                f"允许范围 [{d['limit'][0]:g}{unit}, {d['limit'][1]:g}{unit}]")
    if code == PE_IK_UNREACHABLE:
        if "distance_mm" in d and "reach_mm" in d:
            over = max(0., float(d["distance_mm"]) - float(d["reach_mm"]))
            return f"超出臂展：目标距肩 {d['distance_mm']:.1f} mm > 臂展 {d['reach_mm']:.1f} mm（超距 {over:.1f} mm）"
        if d.get("reason") == "outside_envelope" and d.get("nearest_distance_mm") is not None:
            return f"超出参考臂展至少 {d['nearest_distance_mm']:.2f} mm，请重算站位"
        return "逆解搜索未找到可行位姿，请检查姿态、关节限位与站位"
    if code == PE_IK_NO_CONVERGE:
        parts = []
        pos = d.get("residual_mm", d.get("pos_err_mm"))
        angle = d.get("orientation_error_rad", d.get("rot_err_rad"))
        if pos is not None:
            parts.append(f"位置残差 {pos:.2f} mm")
        if angle is not None:
            parts.append(f"姿态残差 {angle*57.2958:.2f}°")
        suffix = "（" + " / ".join(parts) + "）" if parts else ""
        return f"逆解未收敛{suffix}，建议核对枪姿及关节限位"
    if code == PE_JOINT_FLIP:
        joint = d.get("joint", "关节")
        delta = f" 突变 {d['delta_deg']:+.1f}°" if "delta_deg" in d else ""
        return f"关节翻折：{joint}{delta}（建议微调行走角或拆分焊缝）"
    if code == PE_JOINT_WRAP:
        joint = d.get("joint", "手腕关节")
        total = f" 累计 {d['wrap_total']:+.1f}°" if "wrap_total" in d else ""
        return f"关节多圈缠绕：{joint}{total}（建议调整起始姿态或焊缝顺序）"
    if code == PE_SINGULARITY:
        region = {"wrist": "腕部", "shoulder": "肩部", "elbow": "肘部"}.get(d.get("type"), "机械臂")
        return f"接近奇异点：{region}接近奇异位形（建议微调工作角/行走角 5°~15°）"
    if code == PE_NOT_CHECKED:
        reason = {"cancelled": "扫描已取消", "unknown_start_pose": "起点位姿未知",
                  "missing_link_geometry": "连杆几何缺失"}.get(d.get("reason"), d.get("reason", "未完成校验"))
        return f"未完成检查：{reason}（请重新按 F8 跑完校验）"
    entry = ERROR_CATALOG_MAP.get(code)
    return f"{entry.name_zh} · {entry.cause_zh}" if entry else str(code)


class Workstation(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.jobs = ScanJobs(self)
        self.jobs.progress.connect(self.progress)
        self.jobs.heal_progress.connect(self.heal_progress)
        self.jobs.finished.connect(self.finished)
        self.panel = window.timeline_panel
        self.timeline = self.panel.timeline
        self.timeline.posed.connect(self.pose)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(180)
        self.timer.timeout.connect(lambda: window.guard(self.start))
        self.kin = self.view = self.solved = None
        self.dual_solved: DualSolvedTrajectory | None = None
        self.kins, self.robot_order = {}, []
        self.dual_strategy = STRATEGY_SPATIAL
        self.dual_assignment: DualAssignmentResult | None = None
        self.home_hits = ()
        self.busy = False
        self.healing = self.positioning = False
        self.positioner_result = None
        self.diagnosis = self.last_heal = None
        self.rows = []
        self.last_optimization = None

    @property
    def program(self):
        if self.kin:
            return next((p for p in self.w.project.programs if p.robot_id == self.kin.model.id), None)

    @property
    def is_dual(self):
        return len(self.kins) == 2

    def assign_dual(self, strategy=None):
        if not self.is_dual:
            self.dual_assignment = None
            return None
        result = assign_dual_welds(self.w.display_project(), self.kins, geometry=self.w.geometry,
                                   strategy=self.dual_strategy if strategy is None else strategy)
        self.dual_strategy = result.strategy
        self.dual_assignment = result
        if self.view:
            self.view.dual_assignment = result
        return result

    def install(self, kin):
        arms = list(kin) if isinstance(kin, (list, tuple)) else ([kin] if kin else [])
        self.kins = {k.model.id: k for k in arms}
        self.robot_order = list(self.kins)
        self.home_hits = ()
        kin = arms[0] if arms else None
        self.kin, self.view = kin, None
        self.dual_strategy = STRATEGY_SPATIAL
        self.dual_assignment = None
        self.w.dual_menu.menuAction().setVisible(self.is_dual)
        self.last_optimization = None
        self.axes, self.limits = home_axes(self.w.project), {}
        self.panel.setVisible(bool(kin))
        self.w.diagnostic_bar.setVisible(bool(kin))
        self.w.diagnostic_bar.positioner_button.setVisible(
            not self.is_dual and workpiece_positioner(self.w.project) is not None)
        for button in self.w.diagnostic_bar.buttons.values():
            button.setVisible(not self.is_dual)
        for step in self.w.steps:
            step.setVisible(not kin)
        self.w.actions_by_key["add_arm"].setEnabled(not kin)
        for key in ("generate", "generate_one", "scan", "show_robot", "optimize"):
            self.w.actions_by_key[key].setEnabled(bool(kin) and (key in ("show_robot", "scan") or not self.is_dual))
        self.w.actions_by_key["check"].setVisible(not kin)
        self.w.actions_by_key["create"].setEnabled(not kin)
        self.w.pick_mode.setVisible(not kin)
        self.w.create_button.setVisible(not kin)
        self.w.align_face_button.setVisible(not kin)
        self.w.tabs.setTabText(1, "整机诊断" if kin else "碰撞诊断")
        self.w.gap.setVisible(not kin)
        self.w.gap_label.setVisible(not kin)
        self.w.resizeDocks([self.w.bottom], [380 if self.is_dual else 360 if kin else 212], Qt.Vertical)
        table = self.w.table
        table.setRowCount(0)
        table.setColumnCount(6)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        if kin:
            for warning in kin.warnings:
                self.w.log(f"{kin.model.name}    ·    {warning}")
            units = "关节位置 (° / mm)" if any(j.kind == "prismatic" for j in kin.active) else f"关节角   J1 → J{kin.dof}  (°)"
            table.setHorizontalHeaderLabels(["错误码 / 状态", "阶段 / 段序", "站位", "时间", units, "冲突对象与详情"])
            widths = (204, 134, 76, 86, 372)
            if self.is_dual:
                table.setHorizontalHeaderLabels(["错误码 / 状态", "联合时刻", "Arm-1 阶段", "Arm-2 阶段", "对象", "诊断详情 / 接触点 XYZ"])
                widths = (238, 116, 142, 142, 118)
            for i, width in enumerate(widths):
                header.setSectionResizeMode(i, QHeaderView.Interactive)
                table.setColumnWidth(i, width)
            self.rebuild()
        else:
            table.setHorizontalHeaderLabels(["焊缝", "状态", "采样点", "路径位置", "TCP 坐标  (mm)", "干涉对象 / 位置"])

    def rebuild(self):
        project = self.w.display_project()
        arms = list(self.kins.values()) if self.is_dual else self.kin
        self.view = RobotView(self.w.viewport, project, arms, self.w.geometry)
        if self.is_dual:
            self.view.dual_assignment = self.dual_assignment
            self.refresh_dual_home()
        # Geometry was built at the corrected pose. Read visibility and program
        # edits from the nominal project when updating actors.
        self.view.project = self.w.project

    def refresh_dual_home(self):
        world = build_dual_home_world(self.w.display_project(), self.kins, self.w.geometry, self.axes)
        self.home_hits = tuple(check_world(world))
        self.view.home_hits = self.home_hits
        self.view.update_home(self.axes)
        self.w.summary.setText(self.home_summary)

    @property
    def home_summary(self):
        state = f"COLLISION · {len(self.home_hits)} 对干涉" if self.home_hits else "CLEAR · 0 对干涉"
        pose = "Home" if self.axes == home_axes(self.w.project) else "外轴预览"
        return f"双臂 {pose} 静态碰撞检查    /    {state}"

    def clear(self):
        self.timer.stop()
        self.jobs.invalidate()
        self.busy = False
        self.healing = self.positioning = False
        if self.positioner_result:
            self.w.properties.hide_positioner_summary()
        self.positioner_result = None
        self.diagnosis = self.last_heal = None
        self.w.diagnostic_bar.reset()
        self.w.actions_by_key["cancel_scan"].setEnabled(False)
        previous_dual = self.dual_solved
        self.solved = self.dual_solved = None
        if previous_dual and self.is_dual:
            # May be inside a weld checkbox signal. Keep its QTreeWidgetItem alive.
            root = self.w.program_root
            root.setText(0, "轨迹程序   ·   待复验")
            for i in range(root.childCount()):
                root.child(i).takeChildren()
                root.child(i).setText(0, f"Arm-{i+1}")
        self.rows.clear()
        self.w.table.setRowCount(0)
        if self.w.hecz_preview.part:
            self.w.hecz_preview.clear_demo()
            self.panel.load(None, None, preview=True)
        else:
            self.panel.load(None if self.is_dual else self.program, None)
        if self.view:
            self.view.set_path(None)
            self.view.update_home(self.axes)
        self.w.summary.setStyleSheet("")
        self.w.summary.setText("待规划" if self.kin else "待检测")

    def _require_single(self):
        if self.is_dual:
            raise WeldError("ERR_PROGRAM", "此操作仅用于单臂，请按 F8 执行双臂联合规划")

    def generate(self, welds=None):
        self._require_single()
        if self.w.hecz_preview.part:
            self.w.select("cell", None)
        project = self.w.project
        old = self.program
        home = old.home_joints if old else (self.kin.model.joint_zeros or (0.,)*self.kin.dof)
        new = make_program(project, self.kin.model, project.welds if welds is None else welds, home_joints=home)
        if old:
            project.programs[project.programs.index(old)] = new
        else:
            project.programs.append(new)
        self.clear()
        self.w.modified()
        self.w.refresh_tree()
        self.w.log(f"已生成 {len(new.segments)} 段轨迹。点击整机规划与扫描进行验证。")

    def has_coordination(self, welds):
        ids = {w.id for w in welds}
        return any(seg.positioner_motion and seg.weld_id in ids
                   for pg in self.w.project.programs for seg in pg.segments)

    def sync_process(self, welds, *, passes_changed=False, previous_speed=None):
        """Rebuild only affected runs. Keep order, selected seams, Home and park."""
        project = self.w.project
        affected = {w.id for w in welds}
        seams = {w.id: w for w in project.welds}
        settings = {s.name: s for s in project.settings if s.kind == "weld_process"}
        changed = False
        for program in list(project.programs):
            segments = [s for s in program.segments if s.phase == "weld"]
            if not any(s.weld_id in affected for s in segments):
                continue
            ordered = [seams[s.weld_id] for s in segments if s.pass_index in (None, 0)]
            changed = True
            if passes_changed:
                # Avoid silently changing non-standard programs or stale geometry.
                park = program.segments[-1].phase == "park"
                prefix = 1
                while (prefix < len(program.segments) and program.segments[prefix].phase == "transition"
                       and program.segments[prefix].joint_mode == "explicit"):
                    prefix += 1
                phases = ["home"]+[s.phase for s in program.segments[prefix:]]
                expected = ["home"]+["transition", "approach", "weld", "retract"]*len(segments)
                if phases != expected+(["park"] if park else []) or any(w.needs_recompute for w in ordered):
                    project.programs.remove(program)
                    self.w.log("道次已变更，旧程序失效，请重新生成轨迹。")
                    continue
                rebuilt = list(program.segments[:prefix])
                for i, segment in enumerate(segments):
                    group = program.segments[prefix+4*i:prefix+4*i+4]
                    if segment.weld_id not in affected:
                        rebuilt.extend(group)
                        continue
                    if segment.pass_index not in (None, 0):
                        continue
                    weld = seams[segment.weld_id]
                    process = settings[weld.settings["weld_process"]]
                    for j, spec in enumerate(process.passes or (None,)):
                        for source in group:
                            step = replace(source, pass_index=j if spec else None,
                                           id=uid() if j else source.id)
                            if step.phase == "weld":
                                step.process = process.name
                                step.speed_mm_s = spec.speed_mm_s if spec and spec.speed_mm_s else process.speed_mm_s
                            rebuilt.append(step)
                if park:
                    rebuilt.append(program.segments[-1])
                program.segments = rebuilt
            else:
                for seg in segments:
                    if seg.weld_id in affected:
                        process = settings[seams[seg.weld_id].settings["weld_process"]]
                        spec = process.passes[seg.pass_index] if seg.pass_index is not None else None
                        seg.process = process.name
                        if not seg.positioner_motion:
                            seg.speed_mm_s = spec.speed_mm_s if spec and spec.speed_mm_s else process.speed_mm_s
                        elif previous_speed and not (spec and spec.speed_mm_s):
                            seg.speed_mm_s = process.speed_mm_s * (seg.speed_mm_s / previous_speed)
        if self.is_dual:
            self.w.refresh_dual_assignment()
            return
        if changed:
            self.w.refresh_tree()
            if passes_changed:
                self.clear()
                self.last_optimization = None
                if not self.w.correction:
                    self.w.operation_note.clear()
                self.w.summary.setText("道次已更新，请按 F8 重新规划")
            else:
                self.edited()

    def edited(self, rebuild=False):
        self.clear()
        if self.w.hecz_preview.part:
            self.w.summary.setText("组件预览 · 返回工作站后请重新扫描")
            return
        if rebuild:
            self.rebuild()
        if self.is_dual:
            if not rebuild:
                self.refresh_dual_home()
            self.w.summary.setText(self.home_summary)
        elif self.program:
            self.w.summary.setText("参数已更改，准备重算")
            self.timer.start()

    def axis_changed(self, uid, i, value):
        q = list(self.axes[uid])
        q[i] = value
        self.axes[uid] = tuple(q)
        if self.program and any(uid in s.positioner_targets for s in self.program.segments):
            for segment in self.program.segments:
                segment.positioner_targets.pop(uid, None)
            self.w.modified()
            self.w.log("已切换为手动变位角，清除该轴的分缝目标，准备复验。")
        self.edited()
        if self.is_dual and self.w.selected[0] == "robot":
            self.w.properties.show_object(self.w.selected)

    def limit_changed(self, joint, value):
        self.limits[joint.name] = (value, joint.upper)
        self.edited()

    def target_weld(self):
        active = self.w.active()
        ids = self.diagnosis.affected_weld_ids if self.diagnosis else ()
        if active and (not ids or active.id in ids):
            return active
        return next((w for w in self.w.project.welds if w.id in ids), None)

    def target_part(self):
        weld = self.target_weld()
        if weld and (weld.part_id or weld.part_ids):
            uid = weld.part_id or weld.part_ids[0]
            return next((p for p in self.w.project.parts if p.id == uid), None)
        if self.w.selected[0] == "part":
            return self.w.selected[1]
        if len(self.w.project.parts) == 1:
            return self.w.project.parts[0]

    def _enabled_program(self):
        program = self.program
        disabled = {w.id for w in self.w.project.welds if not w.enabled}
        # Setup invalidation can leave just a configured Home, even after
        # the last setup has been deleted. It is never a runnable weld program.
        if program and len(program.segments) == 1 and program.segments[0].phase == "home":
            return None
        if self.w.project.active_setup_id and program:
            active = {w.id for w in self.w.project.welds if w.enabled}
            if not active or {s.weld_id for s in program.segments if s.phase == "weld"} != active:
                return None
        if program and not any(s.weld_id in disabled for s in program.segments):
            return program

    def start_positioner(self):
        w = self.w
        if self.busy:
            w.log("请等待当前扫描结束或先取消扫描。")
            return
        if not workpiece_positioner(w.project):
            w.log("无可用工件变位机。请配置单轴转台或双轴变位机，并用夹具装夹工件。")
            return
        if not self.kin or self.is_dual:
            w.log("船形焊寻优需要一台机器人和一台工件变位机。")
            return
        if w.correction is not None:
            w.log("请先核对并清除当前传感纠偏，再优化装夹角度。")
            return
        if w.hecz_preview.part:
            w.select("cell", None)
        self.timer.stop()
        self.timeline.pause()
        self.busy = self.positioning = True
        w.actions_by_key["cancel_scan"].setEnabled(True)
        w.summary.setText("变位机寻优中…")
        w.summary.setStyleSheet("")
        w.diagnostic_bar.message("寻优中", "后台搜索分缝变位角", "按单缝和完整转场分别复验，可取消。")
        w.log("开始变位机船形焊寻优    ·    单缝、转场及返回 Home 均需整机复验")
        return self.jobs.start(w.project, None, self.axes, self.limits, boat=True)

    def finish_positioner(self, scan):
        w = self.w
        if self.jobs.cancelling or scan.result.cancelled:
            self._keep_original("已取消", "变位机寻优已取消，未应用候选。")
            return
        if scan.source != (w.project, self.axes, self.limits, w.correction, w.correction_weld_ids):
            self.clear()
            self._keep_original("未应用", "工程或限位已变化，请重新寻优。")
            return
        result = scan.result
        for item in result.weld_results:
            if item.rejected:
                w.log(f"{item.weld_name}    ·    拒收 {len(item.rejected)} 次    ·    {item.rejected[0]}")
            w.log(item.summary_zh)
        if not result.verified_clear or not result.solved.matches_source(w.project, self.kin.model):
            self._keep_original("未应用", result.message)
            return
        self.clear()
        if self.program:
            w.project.programs[w.project.programs.index(self.program)] = result.program
        else:
            w.project.programs.append(result.program)
        self.axes = home_axes(w.project)
        self.positioner_result = result
        w.modified()
        w.select("welds_root", None)
        self.show_result(result.solved)
        w.log(f"船形焊寻优完成    ·    {result.attempts} 次整机规划    ·    {result.message}")
        w.tabs.setCurrentIndex(0)

    def start_heal(self):
        self._require_single()
        if self.busy or not self.kin:
            raise WeldError("ERR_PROGRAM", "请等待扫描完成并确认当前工作站")
        if self.w.hecz_preview.part:
            self.w.select("cell", None)
        # A failed attempt must not even install a generated program.
        program = self._enabled_program() or make_program(self.w.project, self.kin.model, self.w.project.welds)
        self.timer.stop()
        self.timeline.pause()
        self.last_heal = None
        self.busy = self.healing = True
        self.w.tabs.setCurrentIndex(1)
        self.w.actions_by_key["cancel_scan"].setEnabled(True)
        self.w.summary.setStyleSheet("")
        version = self.jobs.start(self.w.project, program, self.axes, self.limits, heal=True,
                                  correction=self.w.correction, targets=self.w.correction_weld_ids)
        self.w.log("启动自动自愈 · 副本试算，只有全轨迹复验 CLEAR 才会应用")
        self.heal_progress(version, "载入工作站副本", 0, 3)
        return version

    @Slot(int, str, int, int)
    def heal_progress(self, version, label, step, total):
        if version != self.jobs.current_version or not self.healing or self.jobs.cancelling:
            return
        stage = f"自愈 {step}/{total}" if step else "自愈预检"
        self.w.summary.setText(stage+" · "+label)
        self.w.statusBar().showMessage(stage+" · "+label)
        self.w.diagnostic_bar.message(stage, label, "正在工程副本上试算。可随时取消扫描，原工程保持不变。")

    def start(self, *, optimize_id=None, resolve_conflicts=True, weave_strategy="native"):
        if self.is_dual:
            if optimize_id:
                self._require_single()
            if self.w.hecz_preview.part:
                self.w.select("cell", None)
            if not self.assign_dual().assignments:
                raise WeldError("ERR_PROGRAM", "请先启用至少一条可分配的焊缝")
            self.clear()
            if self.w.selected[0] in ("welds_root", "weld_group"):
                self.w.properties.show_object(self.w.selected)
            self.busy = True
            self.w.actions_by_key["cancel_scan"].setEnabled(True)
            self.w.summary.setText("双臂联合规划中…")
            self.w.log("后台双臂独立求解与联合时空检查    ·    "+self.dual_assignment.summary_zh)
            return self.jobs.start(self.w.display_project(), None, self.axes, self.limits,
                                   dual_strategy=self.dual_strategy, resolve_conflicts=resolve_conflicts)
        if not self.kin:
            return
        if self.w.hecz_preview.part:
            self.w.select("cell", None)
        if optimize_id and not any(w.id == optimize_id and w.enabled for w in self.w.project.welds):
            raise WeldError("ERR_PROGRAM", "请先启用所选焊缝")
        if not self._enabled_program():
            self.generate()
        self.pending_program = deepcopy(self.program)
        self.prior_conflicts = len(self.solved.report.conflicts) if self.solved else None
        self.clear()
        self.busy = True
        self.w.actions_by_key["cancel_scan"].setEnabled(True)
        self.w.summary.setText("整机扫描中…")
        for pos in self.w.project.positioners:
            if pos.carries_robot == self.kin.model.id and pos.kind == "linear_track":
                value = self.axes[pos.id]
                mode = ("按焊缝自动分区" if value == tuple(a.home for a in pos.axes)
                        else f"固定站位 {value[0]:.1f} mm")
                layout = "行走地轨" if pos.id in ("zhongke_floor_rail", "boom_rail_track") else "倒挂龙门"
                self.w.log(layout+" · "+mode)
        version = self.jobs.start(self.w.project, self.program, self.axes, self.limits,
                                  correction=self.w.correction, targets=self.w.correction_weld_ids,
                                  optimize_id=optimize_id, weave_strategy=weave_strategy)
        if optimize_id:
            self.last_optimization = None
            self.w.summary.setText("正在寻优并复核全轨迹…")
        self.w.log(f"任务 {version}    /    正在后台规划与检查碰撞")
        return version

    def cancel(self):
        if self.busy:
            self.jobs.cancel()
            self.w.summary.setText("正在取消…")
            if self.healing:
                self.w.diagnostic_bar.message("取消中", "正在停止自愈", "保留当前工程与原始诊断。")

    @Slot(int, int, int)
    def progress(self, version, current, total):
        if version == self.jobs.current_version:
            if self.positioning:
                stage = "整套转场与回零复验" if current >= total-1 else f"焊缝 {current+1} / {total-1}"
                self.w.summary.setText("变位机寻优    ·    "+stage)
                return
            text = (f"双臂规划与复验    {current} / {total}" if self.is_dual
                    else f"整机扫描中    {current} / {total} 段")
            self.w.summary.setText(text)

    @Slot(int, object)
    def finished(self, version, result):
        if version != self.jobs.current_version or not self.busy:
            return
        self.busy = False
        self.w.actions_by_key["cancel_scan"].setEnabled(False)
        if self.positioning:
            self.positioning = False
            if isinstance(result, PositionerScan):
                self.finish_positioner(result)
            else:
                self._keep_original("寻优失败", str(result))
            return
        if self.healing:
            self.healing = False
            self.finish_heal(result)
            return
        if isinstance(result, Exception):
            self.w.summary.setText("规划失败")
            self.w.log(str(result))
            return
        if isinstance(result, DualScan):
            if self.jobs.cancelling or result.solved.cancelled:
                self.w.summary.setText("已取消 · PE_NOT_CHECKED")
                self.w.log("双臂扫描已取消，未采纳未完成的轨迹。")
                self.w.diagnostic_bar.message("未完成", "双臂扫描已取消", "请按 F8 重新复验。", "warning")
            elif (result.solved.strategy != self.dual_strategy
                  or not result.solved.matches_source(self.w.display_project())):
                self.w.summary.setText("工程已变化，请重新扫描")
            else:
                self.show_dual_result(result.solved)
            return
        if self.program != self.pending_program:
            self.w.summary.setText("程序已变化，请重新扫描")
            return
        if isinstance(result, AngleScan):
            if self.jobs.cancelling or result.angles.cancelled or (result.solved and result.solved.cancelled):
                self.w.summary.setText("已取消 · PE_NOT_CHECKED")
                self.w.log("寻优取消，保留原角度")
                return
            self.last_optimization = result.angles
            if not result.solved or result.solved.status != "CLEAR":
                counts = result.solved.report.code_counts if result.solved else result.angles.code_counts
                self.w.summary.setText("寻优未通过 · 保留原角度")
                self.w.log(f"寻优用时 {result.elapsed:.2f} s，未通过全程复核，保留原参数。{counts}")
                return
            weld = next(w for w in self.w.project.welds if w.id == result.weld_id)
            candidate = deepcopy(self.w.project)
            updated = next(w for w in candidate.welds if w.id == result.weld_id)
            updated.work_angle_deg, updated.travel_angle_deg = result.angles.work_angle_deg, result.angles.travel_angle_deg
            if (not result.solved.matches_source(candidate, self.kin.model)
                    or result.solved.correction != self.w.correction
                    or result.solved.correction_weld_ids != self.w.correction_weld_ids):
                self.w.summary.setText("已丢弃过期寻优结果")
                return
            before = f"{weld.work_angle_deg:g}° / {weld.travel_angle_deg:g}°"
            weld.work_angle_deg = result.angles.work_angle_deg
            weld.travel_angle_deg = result.angles.travel_angle_deg
            self.w.modified()
            self.w.properties.show_object(self.w.selected)
            contrast = f"干涉站 {self.prior_conflicts} → 0    ·    " if self.prior_conflicts is not None else ""
            note = (f"寻优完成    ·    {contrast}{weld.name}  {before} → {weld.work_angle_deg:g}° / {weld.travel_angle_deg:g}°"
                    f"    ·    {result.angles.evaluations} 组    ·    {result.elapsed:.2f} s")
            self.w.operation_note.setText(note)
            self.w.log("姿态寻优通过    "+note)
            result = result.solved
        if self.jobs.cancelling and not result.cancelled:
            # The user cancelled between the final station and queued GUI delivery.
            self.w.summary.setText("已取消 · PE_NOT_CHECKED")
            self.w.log("已丢弃尚未显示的扫描结果")
            return
        if (not result.matches_source(self.w.project, self.kin.model) or result.correction != self.w.correction
                or result.correction_weld_ids != self.w.correction_weld_ids):
            self.w.summary.setText("工程已变化，请重新扫描")
            self.w.log("已丢弃与当前工程不符的扫描结果")
            return
        if result.program != self.program:
            # A legacy unindexed program may have been expanded on the worker.
            index = self.w.project.programs.index(self.program)
            self.w.project.programs[index] = result.program
            self.w.modified()
            self.w.refresh_tree()
        if self.w.hecz_preview.part:
            self.w.select("cell", None)
        self.show_result(result)

    def _keep_original(self, label, reason):
        self.w.summary.setText(label+" · 保留原工程")
        self.w.diagnostic_bar.message(label, reason, "检查上述原因，手动调整后按 F8 重新规划。", "warning",
                                      actions=self.w.diagnostic_bar.available(self.diagnosis))
        self.w.log(reason)

    def finish_heal(self, scan):
        if isinstance(scan, Exception):
            self._keep_original("自愈失败", str(scan))
            return
        if not isinstance(scan, HealScan):
            self._keep_original("未采纳", "未收到完整自愈结果")
            return
        result = scan.result
        for step in result.attempts:
            self.w.log(f"自愈 {step.step} · {step.summary_zh} · 干涉站 {step.before_conflicts} → "
                       f"{step.after_conflicts} · 异常站 {step.before_issues} → {step.after_issues} · "
                       f"{step.status} · {step.elapsed_s:.2f} s")
        if self.jobs.cancelling or result.cancelled:
            self._keep_original("已取消", "已取消自愈，未应用试算结果。")
            return
        current = (self.w.project, self.axes, self.limits, self.w.correction, self.w.correction_weld_ids)
        if scan.source != current:
            self.clear()
            self._keep_original("已丢弃", "工程、外轴、限位或纠偏已变化，请重新扫描。")
            return
        self.last_heal = result
        if not result.healed:
            if result.solved and self.program == result.solved.program:
                self.show_result(result.solved)
            self._keep_original("自愈未通过", result.summary_zh)
            return
        candidate, solved = result.candidate_project, result.solved
        if (not candidate or not fully_clear(solved) or solved.program not in candidate.programs
                or not solved.matches_source(candidate, candidate.robots[0])
                or solved.correction != self.w.correction or solved.correction_weld_ids != self.w.correction_weld_ids):
            self._keep_original("未采纳", "候选工程与完整复核结果不一致。")
            return
        if candidate != self.w.project:
            try:
                validate_project(candidate)
            except WeldError as exc:
                self._keep_original("未采纳", str(exc))
                return
            # Geometry and the robot chain are unchanged. Keep session-only limits,
            # axis targets, correction and path while installing the verified poses.
            target = self.target_weld()
            first_id = next(s.weld_id for s in solved.program.segments if s.phase == "weld")
            selected = next(w for w in candidate.welds if w.id == (target.id if target else first_id))
            self.clear()
            self.w.clear_pick()
            self.w.project = candidate
            self.kin = replace(self.kin, model=candidate.robots[0])
            self.kins[self.kin.model.id] = self.kin
            self.last_optimization = None
            if self.w.correction is None:
                self.w.operation_note.clear()
            self.w.reports.clear()
            self.rebuild()
            self.w.modified(True)
            self.w.select("weld", selected, reset=True)
        if solved.carrier and any(a.action == "gantry_stationing" for a in result.attempts):
            uid = solved.carrier.pos.id
            self.axes[uid] = home_axes(self.w.project)[uid]
            self.w.properties.show_object(self.w.selected)
        self.last_heal = result
        self.show_result(solved, healed=result.changed)
        self.w.log(result.summary_zh)

    def show_dual_result(self, result):
        if result.cancelled or not result.matches_source(self.w.display_project()):
            raise WeldError("ERR_PROGRAM", "双臂规划已取消或工程已变更")
        self.dual_solved = result
        self.dual_strategy = result.strategy
        self.dual_assignment = self.view.dual_assignment = result.assignment
        self.w.refresh_tree()
        if self.w.selected[0] in ("welds_root", "weld_group", "weld"):
            self.w.properties.show_object(self.w.selected)
        self.view.set_path(result)
        self.panel.load(None, result)
        self.fill_dual_table()
        self.w.diagnostic_bar.present_dual(result, result.conflicts[0] if result.conflicts else None)
        msg = (f"{result.status}    /    联合采样 {len(result.sample_times_s)} 帧    ·    "
               f"冲突 {len(result.conflicts)} 处    ·    总节拍 {result.duration_s:.2f} s")
        self.w.summary.setText(msg)
        self.w.summary.setStyleSheet("color:#087453;font-weight:600" if result.status == "CLEAR" else "color:#bf3240")
        for line in result.resolution_log:
            self.w.log(line)
        self.w.log(msg)
        wait = sum(b.wait_end_s-b.wait_start_s for b in result.sync_barriers)
        clearance = "未确认" if result.min_clearance_mm is None else f"{result.min_clearance_mm:.2f} mm"
        metric = "提效" if result.status == "CLEAR" else "未通过 · 试算倍率"
        self.w.log(f"单臂参考 {result.single_arm_reference_s:.2f} s    ·    {metric} {result.speedup_ratio:.2f}×"
                   f"    ·    同步等待 {len(result.sync_barriers)} 次 / {wait:.2f} s    ·    采样净距下界 {clearance}")
        if result.observed_min_saddle_gap_mm is not None:
            self.w.log(f"滑鞍最小中心距 {result.observed_min_saddle_gap_mm:.2f} mm，要求 ≥ {result.min_saddle_gap_mm:g} mm")
        self.w.tabs.setCurrentIndex(1)
        self.w.stage(4)

    def fill_dual_table(self):
        s = self.dual_solved
        rows = [(c.t_s, c, "双臂", None, describe(c)) for c in s.conflicts]
        for slot, arm in enumerate(s.arm_trajectories.values(), 1):
            for i, frame in enumerate(arm.frames):
                issues = diagnose_station(self.w.project, frame, arm.kin, i)
                for event, issue in zip(frame.diagnostics, issues):
                    rows.append((frame.t_s, event, f"Arm-{slot}", issue, describe(event)))
        for wid in s.assignment.unassigned_weld_ids:
            weld = next(w for w in self.w.project.welds if w.id == wid)
            rows.append((0., None, "未分配", None, f"{weld.name} 双臂均不可达，未扫描"))
        if not rows:
            rows = [(f.t_s, None, f"Arm-{slot}", None, f"第 {f.segment_index+1} 段通过联合复验")
                    for slot, arm in enumerate(s.arm_trajectories.values(), 1)
                    for i, f in enumerate(arm.frames)
                    if i == 0 or f.segment_index != arm.frames[i-1].segment_index]
        self.rows = sorted(rows, key=lambda r: r[0])
        table = self.w.table
        table.setUpdatesEnabled(False)
        try:
            table.setRowCount(len(rows))
            for row, (t, event, target, issue, detail) in enumerate(self.rows):
                phases = []
                for arm in s.arm_trajectories.values():
                    idx = bisect_left(arm.frames, t, key=lambda f: f.t_s)
                    phases.append(PHASE[arm.frames[min(idx, len(arm.frames)-1)].phase])
                code = event.code if event else PE_NOT_CHECKED if target == "未分配" else s.status
                for col, value in enumerate((code, f"{t:.3f} s", *phases, target, detail)):
                    item = QTableWidgetItem("  "+value)
                    item.setToolTip(value)
                    if col == 0:
                        item.setForeground(QColor("#007950" if code == "CLEAR" else "#cb2442"))
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    table.setItem(row, col, item)
        finally:
            table.setUpdatesEnabled(True)

    def show_result(self, result, *, healed=False):
        if isinstance(result, DualSolvedTrajectory):
            return self.show_dual_result(result)
        self.solved = result
        report = result.report
        self.diagnosis = diagnose_plan(self.w.project, result, self.kin, self.w.geometry)
        self.w.diagnostic_bar.present(self.diagnosis, healed=healed)
        self.fill_table()
        if not result.cancelled:
            self.view.set_path(result)
            self.panel.load(self.program, result)
            if self.axes != home_axes(self.w.project):
                # Inspect the requested table angle, not the initial home pose.
                inspect = next((f for f in result.frames if f.phase == "weld" and f.status == "COLLISION"),
                               next(f for f in result.frames if f.phase == "weld"))
                self.timeline.seek(inspect.t_s)
        count = len(report.conflicts)
        state = "已取消 · PE_NOT_CHECKED" if result.cancelled else self.diagnosis.status
        msg = f"{state}    /    {len(result.frames)} 站    ·    {count} 个干涉站    ·    {len(self.rows)} 条记录"
        self.w.summary.setText(msg)
        self.w.tabs.setCurrentIndex(1)
        self.w.summary.setStyleSheet("color:#087453;font-weight:600" if state == "CLEAR" else "")
        self.w.log(msg)
        if state != "CLEAR":
            grouped = summarize_plan_errors(self.w.project, result, self.diagnosis)
            if grouped:
                summary_parts = [f"{g.name_zh}({g.code})·{g.weld_name} {g.count}条" for g in grouped[:6]]
                more = f" 等共 {len(grouped)} 组" if len(grouped) > 6 else ""
                self.w.log("异常归类：" + "  ｜  ".join(summary_parts) + more + "（点下方「报错汇总与修正指南」逐项定位）")
        if result.transitions_rrt:
            self.w.log("RRT-Connect 已绕障并复验    段序 "+", ".join(str(i+1) for i in result.transitions_rrt))
        elif result.transitions_retried:
            self.w.log(f"转场复核    抬枪通过 {len(result.transitions_lifted)} 段    RRT-Connect 未采用")
        self.w.stage(4)

    def fill_table(self):
        table = self.w.table
        rows = [(i, d) for i, f in enumerate(self.solved.frames) for d in f.diagnostics]
        if not rows:
            rows = [(i, None) for i, f in enumerate(self.solved.frames)
                    if i == 0 or f.segment_index != self.solved.frames[i-1].segment_index]
        self.rows = [i for i, _ in rows]
        table.setUpdatesEnabled(False)
        try:
            table.setRowCount(len(rows))
            for row, (index, event) in enumerate(rows):
                f = self.solved.frames[index]
                code = event.code if event else f.status
                angles = "    ".join(f"{v:+.1f}" for v in f.joints_deg or ()) or "—"
                values = [code, f"{f.segment_index+1:02}   {PHASE[f.phase]}", f"#{index:03}",
                          f"{f.t_s:.2f} s", angles, describe(event) if event else "该段已检采样站均通过"]
                if self.solved.carrier and self.solved.carrier.pos.kind == "linear_track":
                    x = f.positioner_joints[self.solved.carrier.pos.id][0]
                    values[-1] = f"龙门 {x:+.2f} mm    ·    {values[-1]}"
                for col, text in enumerate(values):
                    item = QTableWidgetItem("  "+text)
                    item.setToolTip(str(event.detail) if event and col == 5 else text)
                    if col == 0:
                        color = {PE_COLLISION: "#cb2442", "CLEAR": "#007950"}.get(code, "#ab5107")
                        item.setForeground(QColor(color))
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    table.setItem(row, col, item)
        finally:
            table.setUpdatesEnabled(True)

    def locate(self, row):
        if self.dual_solved and 0 <= row < len(self.rows):
            t, event, _, issue, _ = self.rows[row]
            self.timeline.pause()
            self.timeline.seek(t)
            self.w.diagnostic_bar.present_dual(self.dual_solved, event, issue)
            return
        if not self.solved or not 0 <= row < len(self.rows):
            return
        if self.w.hecz_preview.part:
            self.w.select("cell", None)
        index = self.rows[row]
        frame = self.solved.frames[index]
        if frame.weld_id:
            weld = next((w for w in self.w.project.welds if w.id == frame.weld_id), None)
            if weld is not None and self.w.active() is not weld:
                self.w.select("weld", weld)
        if self.timeline.solved is not None:
            self.timeline.pause()
            self.timeline.seek(frame.t_s)
        if self.diagnosis and not self.healing:
            issue = self.diagnosis.issues[row] if self.diagnosis.issues else None
            self.w.diagnostic_bar.present(self.diagnosis, station=index, issue=issue)

    def pose(self, frame):
        if self.view and not self.panel.preview:
            if isinstance(frame, DualPlaybackFrame):
                self.view.pose_dual(frame)
            else:
                self.view.pose(frame)

    def draw(self, reset=False):
        active = self.w.active()
        self.view.set_active_weld(active.id if active else None)
        if self.timeline.frame:
            self.pose(self.timeline.frame)
        else:
            self.view.update_home(self.axes)
        if reset:
            self.w.viewport.orient()

    def close(self):
        self.timer.stop()
        self.timeline.pause()
        self.jobs.shutdown()


def load_arms(project):
    return [_load(arm, project.assets) for arm in project.robots]


def load_arm(project):
    return _load(project.robots[0], project.assets) if project.robots else None


def _load(arm, assets):
    kin = load_robot(arm, assets)
    if not kin.dof:
        raise WeldError("ERR_PROGRAM", "工作站需要可动关节")
    return kin
