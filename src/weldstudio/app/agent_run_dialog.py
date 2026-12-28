"""Prepare a replacement cell on a detached project before changing the desktop."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from weldstudio import EXAMPLES
from weldstudio.agents import WorkflowOptions, plan_workflow
from weldstudio.agents.nodes import gantry_description, gantry_details
from weldstudio.cad.importer import import_part, read_geometry
from weldstudio.core.models import Project, WeldPoint, WeldSeam, Workpiece, uid
from weldstudio.core.project_io import load_project
from weldstudio.core.standard_scenes import (
    _clear_scene_fixtures, build_standard_scene, has_zhongke_urdf, list_standard_scenes,
    load_zhongke_urdf_assets, zhongke_urdf_dir,
)
from weldstudio.robot import load_robot
from weldstudio.robot.layout import place_dual_gantry_workcell
from weldstudio.robot.mount import torch_mount
from weldstudio.robot.robot_lib import iaii_cas_root


BRANDS = {"fanuc_ls": "FANUC LS", "abb_rapid": "ABB RAPID", "yaskawa_inform": "Yaskawa INFORM",
          "kuka_krl": "KUKA KRL"}
DEMO = EXAMPLES/"demo_mvp2_cell.weldproj"
DUAL = "dual_gantry_inverted"


def kr70_available():
    if not has_zhongke_urdf():
        return False
    folder = zhongke_urdf_dir()
    try:
        model = ElementTree.parse(folder/"zhongke_kr70_r2100.urdf")
        meshes = [Path(m.attrib["filename"]).name for m in model.iter("mesh")]
        return bool(meshes) and all((folder/"meshes"/name).is_file() for name in meshes)
    except (ElementTree.ParseError, OSError, KeyError):
        return False


def presets():
    for spec in list_standard_scenes():
        if spec.id.startswith("zhongke_v1") and kr70_available():
            records = spec.manifest["components"]
            keys = ("table", "pedestal")
            title = spec.name
        elif spec.id == "boom_stick_cell":
            if not (iaii_cas_root()/"components"/"Robot"/"KUKA"/"KR120_R2500_pro.hecz").is_file():
                continue
            records = spec.manifest["subassemblies"]
            keys = ("right_base_track", "left_base_track", "main_rail_rm3", "fixture_left", "fixture_right")
            title = "动臂斗杆多导轨焊接工作站"
        else:
            continue
        if all(k in records and (spec.folder/records[k]["stl"]).is_file() for k in keys):
            yield title, spec.id
    if kr70_available() or DEMO.is_file():
        yield "双臂倒挂龙门", DUAL


def _record_origin(project, source):
    # Session-only provenance travels with deepcopy, never into the .weldproj schema.
    project._gantry_origin = {(r.id, r.urdf_file): source for r in project.robots}


def dual_scene(p, geometry):
    if not p.parts:
        import trimesh
        base = trimesh.creation.box((1000., 160., 80.)).apply_translation((0., 0., 40.))
        web = trimesh.creation.box((900., 8., 75.)).apply_translation((0., 0., 117.5))
        part = Workpiece("双臂示例加筋梁", "stl", trimesh.util.concatenate([base, web]).export(file_type="stl"))
        p.parts.append(part)
        geometry[part.id] = read_geometry(part)
        for i, center in enumerate((-405., 405.), 1):
            pts = [WeldPoint((center+x, -4., 80.), (1., 0., 0.)) for x in (-30., 30.)]
            normal = (0., -2**-.5, 2**-.5)
            p.welds.append(WeldSeam(f"W{i:03}", pts, normal, work_angle_deg=70., part_id=part.id))
    loaded = load_zhongke_urdf_assets() if kr70_available() else None
    if loaded is not None:
        arm, assets = loaded
        # Inverted preset Home. All motion still requires full collision and joint checks.
        arm = replace(arm, joint_zeros=(0., 75., -85., 0., 35., 0.))
        p.robots = [arm, replace(arm, id=uid())]
        p.assets.update(assets)
        p.cell.length_mm, p.cell.nozzle_radius_mm = 260., 9.
        p.cell.body_radius_mm, p.cell.stickout_clearance_mm = 20., 18.
        p.cell.tcp_matrix = torch_mount(p.cell)
        chains = [load_robot(r, p.assets) for r in p.robots]
        place_dual_gantry_workcell(p, geometry, chains, table_preset="table_adaptive", gantry_lateral_mm=0.)
        _record_origin(p, "本地缓存")
        return p
    template = load_project(DEMO)
    arm, = template.robots
    p.robots = [arm, replace(arm, id=uid())]
    p.assets.update(template.assets)
    p.cell.stickout_clearance_mm = 28.
    p.cell.tcp_matrix = torch_mount(p.cell)
    chains = [load_robot(r, p.assets) for r in p.robots]
    place_dual_gantry_workcell(p, geometry, chains, table_preset="table_adaptive", gantry_lateral_mm=-264.)
    _record_origin(p, "无缓存内置回退")
    return p


def prepare_scene(window, preset, path):
    if not (preset or path):
        return None
    p, geo = deepcopy(window.project), dict(window.geometry)
    if path:
        if Path(path).suffix.lower() not in (".step", ".stp", ".igs", ".iges", ".stl"):
            raise ValueError("请选择 STEP、IGES 或 STL 工件文件")
        part, geometry = import_part(path)
        old = {a.id for a in p.parts}
        p.parts, geo = [part], {part.id: geometry}
        p.welds, p.setups, p.active_setup_id, p.programs = [], [], None, []
        for f in p.fixtures:
            f.holds = tuple(k for k in f.holds if k not in old)
        p.name = Path(path).stem
    if preset:
        if p.setups or any(s.positioner_targets for pg in p.programs for s in pg.segments):
            raise ValueError("当前工件存在已绑定工步或外轴目标，请沿用工作站或选择新 CAD")
        # Retain custom obstacles and their assets. Only the old station is replaced.
        p = Project(name=p.name, parts=p.parts, welds=p.welds, settings=p.settings,
                    fixtures=p.fixtures, assets=p.assets)
        _clear_scene_fixtures(p)
        p.assets = {k: v for k, v in p.assets.items() if any(f.envelope.get("path") == k for f in p.fixtures)}
        if preset == DUAL:
            p = dual_scene(p, geo)
        else:
            src = "zhongke_kr70_r2100" if preset.startswith("zhongke_") else None
            p = build_standard_scene(preset, p, geo, robot_source=src)["project"]
    if not p.robots:
        raise ValueError("请先选择可用的工作站环境")
    return p, geo


class RunDialog(QDialog):
    def __init__(self, window, profile="full_12"):
        super().__init__(window)
        self.setWindowTitle("新建自定义工单")
        self.setMinimumWidth(760)
        self.prepared = self.submitted = None
        self._preview_key = self._preview_gantry = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(26, 20, 26, 20)
        outer.setSpacing(15)
        heading = QLabel("新建自定义工单")
        heading.setStyleSheet("font-size:21px; font-weight:700; color:#123961")
        outer.addWidget(heading)
        form = QFormLayout()
        form.setVerticalSpacing(14)
        form.setHorizontalSpacing(20)
        outer.addLayout(form)
        p = window.project
        plan = plan_workflow(p)
        self.title = QLineEdit(((p.parts[0].name if p.parts else p.name)+" · 焊接工单")[:100])
        self.title.setMaxLength(100)
        self.initial_title = self.title.text()
        form.addRow("工单名称", self.title)
        self.station = QComboBox()
        self.station.addItem("沿用当前工作站", "")
        for label, key in presets():
            self.station.addItem(label, key)
        form.addRow("工作站环境", self.station)
        self.source = QComboBox()
        self.source.addItem("沿用当前工程工件", "current")
        self.source.addItem("浏览选择本地 CAD 文件…", "local")
        form.addRow("工件来源", self.source)
        row = QHBoxLayout()
        self.cad = QLineEdit()
        self.cad.setReadOnly(True)
        self.cad.setPlaceholderText("STEP / STP / IGS / IGES / STL")
        self.browse = QPushButton("浏览…")
        self.browse.clicked.connect(self.choose_cad)
        row.addWidget(self.cad, 1)
        row.addWidget(self.browse)
        form.addRow("本地 CAD", row)
        self.profile = QComboBox()
        self.profile.addItem("完整 12 节点 · 含离线仿真与经验估算", "full_12")
        self.profile.addItem("核心 8 节点 + 总控", "core_8")
        self.profile.setCurrentIndex(self.profile.findData(profile))
        form.addRow("工作流", self.profile)
        self.brand = QComboBox()
        for key, value in BRANDS.items():
            self.brand.addItem(value, key)
        self.default_brand = plan.target_brand
        form.addRow("目标品牌", self.brand)
        self.mode = QComboBox()
        for label, key in (("关键关卡人工确认（推荐）", "gates"), ("逐节点单步确认（演示 / 教学）", "step"),
                           ("全自动一键托管", "auto")):
            self.mode.addItem(label, key)
        form.addRow("执行控制", self.mode)
        self.review_process = QCheckBox("工艺参数推荐后也暂停确认")
        form.addRow("", self.review_process)
        self.lay = QCheckBox("自动放平并复核贴台")
        self.heal = QCheckBox("异常时尝试自愈并重新全检")
        self.detect = QCheckBox("重新识别焊缝")
        row = QHBoxLayout()
        row.addWidget(self.lay)
        row.addWidget(self.detect)
        form.addRow("装夹与识缝", row)
        form.addRow("安全检查", self.heal)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("background:#eaf4ff; color:#205588; padding:12px; border-radius:6px")
        outer.addWidget(self.note)
        self.error = QLabel()
        self.error.setStyleSheet("color:#b7334a")
        self.error.setWordWrap(True)
        self.error.hide()
        outer.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.start = buttons.button(QDialogButtonBox.Ok)
        self.start.setText("开始运行")
        self.start.setObjectName("primary")
        self.start.setDefault(True)
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.launch)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self.station.currentIndexChanged.connect(self.change_station)
        self.source.currentIndexChanged.connect(self.refresh)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.change_station()

    def change_station(self):
        key = self.station.currentData()
        brand = ("kuka_krl" if kr70_available() else "fanuc_ls") if key == DUAL else (
            "kuka_krl" if key else self.default_brand)
        self.brand.setCurrentIndex(self.brand.findData(brand))
        self.refresh()

    def refresh(self):
        local = self.source.currentData() == "local"
        self.cad.setEnabled(local)
        p = self.parent().project
        preset = self.station.currentData()
        self.detect.setEnabled(local or not p.setups)
        self.lay.setEnabled(self.detect.isEnabled() and (bool(preset) or all(a.carries_robot for a in p.positioners)))
        dual = preset == DUAL if preset else self.parent().station.is_dual
        self.heal.setEnabled(not dual)
        gates = self.mode.currentData() == "gates"
        self.review_process.setEnabled(gates)
        note = {"gates": "识缝后暂停，核对焊缝与方向后继续。", "step": "每波结束后暂停，并发分支一起确认。",
                "auto": "自动运行至完成或安全阻断。"}[self.mode.currentData()]
        if dual and (preset == DUAL or any(a.carries_robot and a.kind == "linear_track" for a in p.positioners)):
            note += "\n"+self.gantry_summary(preset, self.cad.text() if local else "")+"\n"
        self.note.setText(note+"只有整机全检 CLEAR 才可导出。\n"
                          "更换 CAD 会替换现有工件和路径，停止工单可恢复运行前的工程。")

    def gantry_summary(self, preset, path):
        window = self.parent()
        try:
            key = (preset, path, Path(path).stat().st_mtime_ns if path else None, kr70_available())
            if key != self._preview_key:
                # Preview on the same detached assembly used at launch, including CAD height.
                p = prepare_scene(window, preset, path)[0] if preset else window.project
                self._preview_gantry = gantry_details(p)
                self._preview_key = key
            return gantry_description(self._preview_gantry)
        except Exception as exc:
            self._preview_key = self._preview_gantry = None
            return "双臂配置待核对 · "+str(exc)

    def choose_cad(self):
        path = QFileDialog.getOpenFileName(self, "选择本地 CAD 工件", "",
                                           "CAD 工件 (*.step *.stp *.igs *.iges *.stl)")[0]
        if path:
            self.set_cad(path)

    def set_cad(self, path):
        self.source.setCurrentIndex(1)
        self.cad.setText(str(path))
        self.cad.setToolTip(str(path))
        self.refresh()
        self.lay.setChecked(True)
        self.detect.setChecked(True)
        if not self.title.isModified():
            self.title.setText((Path(path).stem+" · 焊接工单")[:100])

    def options(self):
        def checked(b):
            return b.isEnabled() and b.isChecked()
        return WorkflowOptions(profile=self.profile.currentData(), target_brand=self.brand.currentData(),
                               auto_lay_flat=checked(self.lay), auto_heal=checked(self.heal),
                               redetect=checked(self.detect), dual_strategy=self.parent().station.dual_strategy,
                               title=self.title.text().strip(), execution_mode=self.mode.currentData(),
                               review_process=checked(self.review_process))

    def accept(self):
        # Desktop OK/Return calls launch(). For direct programmatic acceptance preserve
        # old automatic callers only if none of the new controls was configured.
        if self.submitted is None:
            if (self.station.currentData() or self.source.currentIndex() or self.review_process.isChecked()
                    or self.mode.currentIndex() or self.title.text() != self.initial_title):
                self.launch()
                return
            self.submitted = replace(self.options(), execution_mode="auto")
        super().accept()

    def launch(self):
        try:
            opts = self.options()
            if not opts.title:
                raise ValueError("请输入工单名称")
            local = self.source.currentData() == "local"
            if local and not self.cad.text():
                raise ValueError("请先浏览选择本地 CAD 工件")
            self.prepared = prepare_scene(self.parent(), self.station.currentData(), self.cad.text() if local else "")
            project = self.prepared[0] if self.prepared else self.parent().project
            if not project.robots:
                raise ValueError("请在工作站环境中选择可用预设")
            plan = plan_workflow(project, opts)
            if plan.workstation_kind == DUAL and gantry_details(project) != self._preview_gantry:
                self._preview_key = None
                self.refresh()
                raise ValueError("双臂配置已变化，请核对机型、TCP、Home 和梁高后重新启动")
        except Exception as exc:
            self.error.setText("工件导入或工作站装配失败，请检查选择。"+str(exc))
            self.error.show()
            return
        self.submitted = opts
        self.accept()
