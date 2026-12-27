"""Device-independent workshop charts. Every value comes from a workflow record."""
from math import ceil

from PySide6.QtCore import Qt, QPointF, QRect, QSignalBlocker, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

INK, SOFT, BLUE, TEAL = "#163354", "#567087", "#1865c9", "#008879"
PALE, TRACK, RULE = "#f1f6fc", "#e6eef7", "#dce6f1"
GREEN, AMBER, RED = "#007859", "#965306", "#b7334a"
VERDICTS = {"放行": (GREEN, "#e1f6ed"), "复检": (AMBER, "#fff1d5"), "异常": (RED, "#ffe5e8")}
STATUS = {
    "awaiting_review": ("待确认", AMBER),
    "pending": ("待执行", SOFT), "running": ("执行中", BLUE), "completed": ("已完成", GREEN),
    "skipped": ("跳过", SOFT), "warning": ("告警", AMBER), "failed": ("异常", RED),
    "blocked": ("阻断", RED), "cancelled": ("已取消", SOFT),
}
SHORT = ["总控", "工件", "焊缝", "配准", "工步排序", "任务分配", "工艺推荐", "轨迹防碰", "程序质检"]
TITLES = ["工单总览", "工件尺寸与装夹", "焊位分布", "点云配准", "工步与排序", "机器人任务分配",
          "焊接工艺参数", "碰撞与安全检查", "焊缝放行矩阵"]
FULL_SHORT = ["总控", "工件", "3D 粗扫", "配准", "焊缝", "精扫重建", "工步排序", "任务分配", "工艺推荐",
              "热输入", "轨迹防碰", "程序质检"]
FULL_TITLES = [*TITLES[:2], "3D 多视角粗扫", TITLES[3], TITLES[2], "线激光与 RANSAC 坡口重建",
               *TITLES[4:7], "热输入与熔深校核", *TITLES[7:]]
MEASURES = [("current_a", "电流", "A"), ("travel_speed_mm_s", "焊速", "mm/s"),
            ("heat_input_kj_mm", "线能量", "kJ/mm")]
TIME = [("read_ms", "读取", "#77a6eb"), ("exec_ms", "执行", BLUE), ("archive_ms", "归档", TEAL)]


def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else str(round(value))


def elapsed(ms):
    return f"{ms/1000:.2f} s" if ms >= 1000 else f"{ms:.1f} ms"


def font(px=14, bold=False):
    f = QFont("Microsoft YaHei UI")
    f.setPixelSize(px)
    f.setBold(bold)
    return f


class ChartCanvas(QWidget):
    """Use the same layout pass to measure and draw; long names and reasons wrap."""

    weld_selected = Signal(str)

    def __init__(self):
        super().__init__()
        self.run, self.code, self.measure = None, "00", 0
        self.selected_id = None
        self.tiles = {}
        self.setMinimumWidth(325)
        self.setMouseTracking(True)
        self.setAccessibleName("工单工程图表")

    def set_data(self, run, code, measure=0):
        if self.run is not run:
            self.selected_id = None
        self.run, self.code, self.measure = run, code, measure
        if run and run.lineage and self.selected_id is None:
            self.selected_id = next((r.weld_id for r in run.lineage if r.robot_id), run.lineage[0].weld_id)
        self.reflow()

    def reflow(self):
        self.layout_chart(None)
        self.setMinimumHeight(self.y+16)
        self.update()

    def resizeEvent(self, event):
        if event.size().width() != event.oldSize().width():
            self.reflow()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), Qt.white)
            p.setRenderHint(QPainter.Antialiasing)
            self.layout_chart(p)
        finally:
            p.end()
            self.p = None

    def mouseMoveEvent(self, event):
        self.setCursor(Qt.PointingHandCursor if self.hit(event) else Qt.ArrowCursor)

    def hit(self, event):
        return next((k for k, r in self.tiles.items() if r.contains(event.position().toPoint())), None)

    def mousePressEvent(self, event):
        key = self.hit(event)
        if key and event.button() == Qt.LeftButton:
            self.selected_id = key
            self.reflow()
            self.weld_selected.emit(key)

    def box(self, x, y, w, h, color, radius=5, border=None):
        if self.p is not None and w > 0:
            self.p.setPen(QPen(QColor(border), 2) if border else Qt.NoPen)
            self.p.setBrush(QColor(color))
            self.p.drawRoundedRect(QRect(x, y, w, h), radius, radius)

    def text(self, x, y, w, value, px=14, color=INK, bold=False, align=Qt.AlignLeft, height=0):
        f = font(px, bold)
        flags = align | Qt.AlignVCenter | Qt.TextWrapAnywhere
        h = max(height, QFontMetrics(f).boundingRect(QRect(0, 0, w, 100000), flags, str(value)).height()+3)
        if self.p is not None:
            self.p.setFont(f)
            self.p.setPen(QColor(color))
            self.p.drawText(QRect(x, y, w, h), flags, str(value))
        return h

    def line(self, value, color=SOFT, bold=False, px=14):
        self.y += self.text(16, self.y, self.w, value, px, color, bold)+7

    def section(self, title):
        self.y += 13
        self.box(16, self.y+4, 4, 16, BLUE, 2)
        self.y += self.text(29, self.y, self.w-13, title, 15, INK, True)+9

    def pair(self, label, value, color=INK):
        h = self.text(16, self.y, 103, label, 13, SOFT)
        h = max(h, self.text(121, self.y, self.w-105, value, 14, color, True, Qt.AlignRight))
        self.y += h+6
        self.box(16, self.y, self.w, 1, RULE, 0)
        self.y += 6

    def kpis(self, cells):
        width = (self.w+6)//len(cells)
        for i, (name, value, color) in enumerate(cells):
            x = 16+i*width
            self.box(x, self.y, width-6, 67, PALE)
            self.text(x, self.y+6, width-6, name, 13, SOFT, align=Qt.AlignCenter)
            self.text(x, self.y+28, width-6, value, 19, color, True, Qt.AlignCenter)
        self.y += 75

    def bar(self, name, value, limit, unit="", color=BLUE):
        h = self.text(16, self.y, self.w//2, name, 14, INK, True)
        h = max(h, self.text(16+self.w//2, self.y, self.w-self.w//2, f"{number(value, 4)} {unit}",
                             14, color, True, Qt.AlignRight))
        self.y += h+3
        self.box(16, self.y, self.w, 9, TRACK)
        if limit:
            self.box(16, self.y, round(self.w*min(1., max(0., value/limit))), 9, color)
        self.y += 23

    def columns(self, values, unit, color=BLUE):
        maximum = max([v for _, v in values]+[0])
        if not values:
            self.line("没有可用的测量值")
            return
        self.line(f"单位   {unit}", px=13)
        ticks = [number(maximum*k/4, 3) for k in range(5)]
        margin = max(QFontMetrics(font(12)).horizontalAdvance(tick) for tick in ticks)+11
        size = min(6, max(2, (self.w-margin)//76))
        for offset in range(0, len(values), size):
            group = values[offset:offset+size]
            col = (self.w-margin)//len(group)
            bottom = self.y+159
            for k, tick in enumerate(ticks):
                self.box(16+margin, bottom-31*k, self.w-margin, 1, RULE, 0)
                if k == 0 or (maximum and (unit != "条" or (maximum*k) % 4 == 0)):
                    self.text(16, bottom-31*k-10, margin-7, tick, 12, SOFT, align=Qt.AlignRight)
            self.box(16+margin, bottom-124, 1, 125, RULE, 0)
            h = 0
            for i, (name, value) in enumerate(group):
                x = 16+margin+i*col
                height = round(value*124/maximum) if maximum else 0
                width = min(54, col//2)
                self.box(x+(col-width)//2, bottom-height, width, height, color, 4)
                self.text(x, bottom-height-28, col, number(value, 3), 14, color, True, Qt.AlignCenter)
                h = max(h, self.text(x+2, bottom+5, col-4, name, 13, INK, True, Qt.AlignCenter))
            self.y = bottom+h+21

    def layout_chart(self, painter):
        self.p, self.y, self.w = painter, 10, self.width()-32
        self.tiles.clear()
        if not self.run:
            self.section("等待工单")
            self.line("新建工单或从运行记录中选取已归档的工单。")
            return
        step = self.run.steps[self.code]
        self.m = step.metrics
        self.names = {r.weld_id: r.weld_name for r in self.run.lineage}
        key = self.run.plan.keys[int(self.code)]
        if key == "publish" and self.run.lineage:
            self.matrix()
        elif self.code == "00":
            self.overview()
        elif key == "solve" and "plan_status" in self.m:
            self.safety()
        elif step.status in ("pending", "running", "cancelled", "blocked", "failed"):
            label, color = STATUS[step.status]
            self.section(label)
            self.line(step.error or step.summary or "等待节点完成计算", color)
        else:
            {"analyze": self.bounds, "identify": self.positions, "register": self.registration,
             "sequence": self.sequence, "assign": self.assignment, "recommend": self.process,
             "solve": self.safety, "publish": self.overview, "coarse": self.coarse,
             "laser": self.laser, "thermal": self.thermal}[key]()
        if step.warnings and key != "publish":
            self.section("复核提示")
            for warning in step.warnings:
                self.line(warning, AMBER)

    def overview(self):
        s = self.run.summary
        self.kpis([("焊缝 / 条", s.get("weld_count", "—"), BLUE), ("程序 / 份", s.get("program_count", "—"), TEAL),
                   ("用时 / s", number(s["elapsed_ms"]/1000) if "elapsed_ms" in s else "—", INK)])
        self.section("节点耗时构成")
        for i, (_, name, color) in enumerate(TIME):
            x = 16+i*self.w//3
            self.box(x, self.y+6, 10, 10, color)
            self.text(x+17, self.y, 64, name, 13)
        self.y += 30
        steps = list(self.run.steps.values())
        top = max(1., *(sum(getattr(s.timing, k) for k, _, _ in TIME) for s in steps))
        for s in steps:
            titles = FULL_SHORT if self.run.profile == "full_12" else SHORT
            self.text(16, self.y, 104, s.code+"   "+titles[int(s.code)], 13, INK, True)
            self.text(122, self.y, self.w-106, elapsed(s.timing.total_ms), 13, SOFT, align=Qt.AlignRight)
            self.y += 24
            self.box(16, self.y, self.w, 8, TRACK)
            x = 16
            for k, _, color in TIME:
                width = round(getattr(s.timing, k)*self.w/top)
                self.box(x, self.y, width, 8, color, 1)
                x += width
            self.y += 21
        self.line("条长按三项实测耗时之和缩放。右侧为含等待的节点总用时。", px=13)

    def coarse(self):
        m = self.m
        self.line("离线仿真    /    多视角表面采样", BLUE, True)
        if "views" not in m:
            self.line("没有可用的工件网格", AMBER)
            return
        self.columns([(v["name"], v["count"]) for v in m["views"]], "点", TEAL)
        self.bar("表面覆盖率", m["coverage_pct"], 100, "%")
        self.pair("测点总数", m["total_points"])
        self.pair("噪声 σ", f"{number(m['noise_std_mm'], 4)} mm  ·  设定 {m['sigma_mm']} mm")
        self.pair("包围盒最大偏差", f"{number(m['bbox_error_mm'], 3)} mm")
        self.line(m["coverage_method"])
        self.line(m["disclaimer"], AMBER)

    def laser(self):
        self.line("离线仿真    /    RANSAC 双翼截面拟合", BLUE, True)
        rows = self.m["by_weld"]
        row = rows.get(self.selected_id, next(iter(rows.values()), {}))
        if "lines" not in row:
            self.line(row.get("error", "无可用截面"), AMBER)
            return
        self.kpis([("夹角 / °", number(row["groove_angle_deg"]), BLUE),
                   ("根偏差 / mm", number(row["root_error_mm"], 4), TEAL),
                   ("内点率 / %", number(row["inlier_ratio_pct"], 1), INK)])
        a, b = row["lines"]
        colors = (BLUE, TEAL, "#d16c28")
        points = [*a["inliers"], *b["inliers"], *row["outliers"], row["root_uv_mm"], [0., 0.]]
        for i, (title, color) in enumerate(zip(("翼板 A 内点", "翼板 B 内点", "离群点"), colors)):
            x = 16+i*self.w//3
            self.box(x, self.y+7, 9, 9, color)
            self.text(x+14, self.y, self.w//3-15, title, 12, INK)
        self.y += 29
        bound = max(5, 5*ceil(max(max(abs(u), abs(v)) for u, v in points)/5))
        left, width = 52, self.w-48
        scale = width/(2*bound)
        base = self.y+round(scale*bound)+19
        bottom = base+round(max(4, -min(v for _, v in points)+1)*scale)
        center = left+width//2

        def point(uv):
            return QPointF(center+scale*uv[0], base-scale*uv[1])

        self.box(left, self.y+11, width, bottom-self.y-11, "#f6f9fc")
        for i in range(-2, 3):
            tick = i*bound/2
            x = round(center+scale*tick)
            self.box(x, self.y+11, 1, bottom-self.y-11, RULE if i else "#9cb5cf", 0)
            self.text(x-14, bottom+2, 31, number(tick, 1), 11, SOFT, align=Qt.AlignCenter)
            y = round(base-scale*tick)
            if y <= bottom:
                self.box(left, y, width, 1, RULE if i else "#9cb5cf", 0)
                self.text(16, y-10, 30, number(tick, 1), 11, SOFT, align=Qt.AlignRight)
        if self.p:
            for group, color in zip((a["inliers"], b["inliers"], row["outliers"]), colors):
                self.p.setPen(Qt.NoPen)
                self.p.setBrush(QColor(color))
                for uv in group:
                    self.p.drawEllipse(point(uv), 2.6, 2.6)
            root = point(row["root_uv_mm"])
            for wing, color in zip((a, b), ("#102f73", "#005348")):
                self.p.setPen(QPen(QColor(color), 2))
                self.p.drawLine(root, point(wing["end_uv_mm"]))
            self.p.setPen(QPen(QColor(INK), 2))
            self.p.setBrush(Qt.NoBrush)
            self.p.drawEllipse(point((0, 0)), 8., 8.)
            self.p.setBrush(QColor(RED))
            self.p.setPen(QPen(QColor("white"), 1))
            self.p.drawEllipse(root, 4.5, 4.5)
        self.y = bottom+26
        self.line("横轴 u  /  纵轴 v   (mm)     ·     实线为翼板拟合直线", SOFT, px=12)
        self.line("○  CAD 角根 (0, 0)     ·     ●  重建角根", RED, True, 13)
        u, v = row["root_uv_mm"]
        self.pair("重建 u / v", f"{u:+.4f}   /   {v:+.4f} mm")
        self.pair("焊长 / 取样位置", f"{row['length_mm']:.2f}   /   {row['section_at_mm']:.2f} mm")
        self.pair("内点 A / B", f"{len(a['inliers'])}   /   {len(b['inliers'])}     ·     离群 {len(row['outliers'])}")
        self.line(row["disclaimer"], AMBER, px=13)

    def thermal(self):
        rows = list(self.m["by_weld"].values())
        self.line("离线经验估算    /    单道热输入与熔深", BLUE, True)
        self.line("Q = η · U · I / (1000 · v)     η = 0.80", INK, True)
        self.line("柱高为最大单道 Q (kJ/mm)    ·    虚线为分档参考带", SOFT, px=13)
        size = max(2, (self.w-49)//90)
        for offset in range(0, len(rows), size):
            group = rows[offset:offset+size]
            top = max(max(r["heat_input_kj_mm"], r["reference_kj_mm"][1]) for r in group)*1.2
            bottom = self.y+200
            for i in range(5):
                y = bottom-42*i
                self.box(61, y, self.w-48, 1, RULE, 0)
                self.text(16, y-11, 39, number(top*i/4), 12, SOFT, align=Qt.AlignRight)
            col = (self.w-48)//len(group)
            height = 0
            for i, r in enumerate(group):
                x = 61+i*col
                lo, hi = [bottom-round(168*q/top) for q in r["reference_kj_mm"]]
                self.box(x+5, hi, col-10, lo-hi, "#d7f1ed", 1)
                if self.p:
                    self.p.setPen(QPen(QColor(TEAL), 1.5, Qt.DashLine))
                    for y in (lo, hi):
                        self.p.drawLine(x+5, y, x+col-5, y)
                q = r["heat_input_kj_mm"]
                h = round(168*q/top)
                color = BLUE if not r["risks"] else AMBER
                width = min(54, col//2)
                self.box(x+(col-width)//2, bottom-h, width, h, color)
                self.text(x, bottom-h-24, col, number(q, 3), 14, color, True, Qt.AlignCenter)
                height = max(height, self.text(x+3, bottom+4, col-6, r["weld_name"], 13, INK, True, Qt.AlignCenter))
            self.y = bottom+height+18
        for r in rows:
            color = AMBER if r["risks"] else GREEN
            self.section(f"{r['weld_name']}    /    {r['process_type']}    ·    {r['position']}")
            self.box(16, self.y, self.w, 34, "#fff1d5" if r["risks"] else "#e1f6ed")
            status = r["status"]+"   ·   "+("、".join(r["risks"]) or "示例工艺范围内")
            self.text(18, self.y, self.w-4, status, 13, color, True, Qt.AlignCenter, 34)
            self.y += 40
            self.pair("板厚 / 来源", f"{r['thickness_mm']:g} mm    ·    {r['thickness_source']}")
            lo, hi = r["reference_kj_mm"]
            self.pair("参考区间", f"{lo:.3f} – {hi:.3f} kJ/mm")
            self.pair("熔深 / 板厚比", f"{r['penetration_mm']:.2f} mm    ·    {r['penetration_ratio']:.1%}", color)
            for i, s in enumerate(r["passes"], 1):
                self.pair(f"第 {i} 道", f"{s['heat_input_kj_mm']:.3f} kJ/mm    ·    {s['penetration_mm']:.2f} mm")
        self.line(self.m["disclaimer"], AMBER, True, 13)
        self.line(self.m["reference_note"], px=12)
        if rows:
            self.line(rows[0]["formula"], px=12)

    def bounds(self):
        m = self.m
        if m.get("bounds_mm"):
            a, b = m["bounds_mm"]
            dims = [hi-lo for lo, hi in zip(a, b)]
            self.section("世界坐标包围盒")
            for label, v, color in zip("XYZ", dims, [BLUE, TEAL, "#745eca"]):
                self.bar(label+" 轴", v, max(dims), "mm", color)
        self.pair("实体 / 闭合分量", m["solid_count"])
        self.pair("水密性", {True: "水密", False: "非水密", None: "未知"}[m["watertight"]])
        self.section("承载面复核")
        self.pair("工作台", m["table"] or "未配置标准台面")
        self.pair("贴台误差", number(m["seating_error_mm"], 6)+" mm")
        self.pair("holds 复核", {True: "通过", False: "未通过", None: "不适用"}[m["holds_verified"]])

    def positions(self):
        m = self.m
        self.columns(list(m["positions"].items()), "条")
        self.pair("焊缝总数", str(m["weld_count"])+" 条")
        self.pair("端面包角", str(m["end_wrap_count"])+" 条")
        self.pair("总焊长", number(m["total_length_mm"])+" mm")

    def registration(self):
        m = self.m
        if self.run.steps["03"].status == "skipped":
            self.section("标称零偏移跳过")
            self.line("未提供外部点云，本次没有配准测量值。")
        else:
            self.section("ICP 配准质量")
            rms = m["rmse_mm"]
            self.bar("RMSE", rms, max(1., rms), "mm")
            self.line(f"均方根误差 {rms:.4g} mm，量程 0 至 {max(1., rms):g} mm", px=13)
            self.bar("Fitness", 100*m["fitness"], 100, "%", TEAL)
            self.pair("迭代次数", m["iterations"])
        self.pair("XYZ 平移", " / ".join(number(v, 4) for v in m["translation_mm"])+" mm")

    def sequence(self):
        m = self.m
        self.pair("当前工步", m["active_setup_id"] or "原位装夹")
        for s in m["setups"]:
            self.pair(s["name"], f"{s['count']} 条")
        self.pair("启用焊缝", f"{len(m['order'])} 条")
        self.section("排序前后对比")
        for name, key in [("空程", "travel"), ("最小质心间距", "spacing"), ("平均质心间距", "mean_spacing")]:
            a, b = [m.get(f"{k}_{key}_mm") for k in ("before", "after")]
            if a is None or b is None or (len(m["order"]) < 2 and key != "travel"):
                self.pair(name, "无相邻数据")
            else:
                self.bar(name+" · 前", a, max(a, b), "mm", SOFT)
                self.bar(name+" · 后", b, max(a, b), "mm", TEAL)


    def assignment(self):
        m = self.m
        if "arm_counts" in m:
            self.section("双臂负载")
            for key, unit in [("arm_counts", "条"), ("estimated_times_s", "s")]:
                values = list(m[key].values())
                for i, v in enumerate(values):
                    self.bar(f"Arm-{i+1}", v, max(values), unit, (BLUE, TEAL)[i])
            self.pair("负载均衡比", number(m["balance_ratio"]*100)+" %")
            self.line("分配节点按匹配前工艺估时，节拍以联合复验为准。")
        else:
            self.section("几何包络")
            self.bar("覆盖率", m["coverage_pct"], 100, "%", TEAL)
            self.pair("完整覆盖", f"{m['covered_welds']} / {len(m['coverage'])} 条")
            stations = m.get("stations_mm", {})
            if stations:
                self.section("导轨预选站位")
                low, high = m["travel_mm"]
                self.line(f"行程   {low:g} 至 {high:g} mm")
                for key, axes in stations.items():
                    v = next(iter(axes.values()))[0]
                    self.pair(self.names.get(key, "焊缝"), number(v)+" mm")
                    self.box(16, self.y, self.w, 6, TRACK)
                    x = min(1., max(0., (v-low)/max(high-low, .001)))
                    self.box(16+round(x*(self.w-9)), self.y-4, 9, 14, BLUE)
                    self.y += 18
            self.line("几何覆盖仅用于筛选，须以整机逐站检查为准。")

    def process(self):
        key, name, unit = MEASURES[self.measure]
        rows = self.m["by_weld"]
        self.section("按焊缝对比"+name)
        self.columns([(self.names.get(k, f"#{i}"), v[key]) for i, (k, v) in enumerate(rows.items(), 1)], unit)
        self.section("板厚来源")
        for source, color in [("估算板厚", TEAL), ("默认回退", AMBER)]:
            self.bar(source, sum(v["thickness_source"] == source for v in rows.values()), len(rows), "条", color)
        self.pair("道次合计", f"{self.m['total_passes']} 道")
        self.pair("预计焊时", number(self.m["estimated_time_s"])+" s")
        self.section("线能量估算")
        self.line("Q = η · U · I / (1000 · v)    kJ/mm", BLUE, True)
        self.line(f"热效率 η = {self.m['eta']:g}。按条目名义焊速估算，现场须经 WPS 工艺评定复核。")

    def safety(self):
        m = self.m
        state = m.get("plan_status", "FAILED")
        ok = state == "CLEAR" and self.run.node("solve").status in ("completed", "warning")
        self.box(16, self.y, self.w, 65, "#e1f6ed" if ok else "#ffe5e8")
        self.text(16, self.y, self.w, state if ok or state != "CLEAR" else "FAILED", 23,
                  GREEN if ok else RED, True, Qt.AlignCenter, 65)
        self.y += 79
        self.kpis([("采样 / 站", m["station_count"], BLUE), ("碰撞 / 次", m["collision_count"], GREEN if ok else RED),
                   ("节拍 / s", number(m["duration_s"]), INK)])
        if "joint_samples" in m:
            self.section("双臂联合检查")
            self.pair("联合采样", str(m["joint_samples"])+" 帧")
            self.pair("净距下界", number(m["min_dual_clearance_mm"])+" mm")
            self.pair("滑鞍最小中心距", number(m["min_saddle_gap_mm"])+" mm")
            self.pair("要求中心距", number(m["required_gap_mm"])+" mm")
            self.pair("间距违规", m.get("saddle_violations", "—"))
            self.line("最小净距使用联合采样的包围盒距离下界。")
        for code, count in m["code_counts"].items():
            self.pair(code, f"{count} 次", RED)
        self.section("程序安全门禁")
        self.line(self.run.node("publish").summary or "等待生成结果", GREEN if ok else RED, True)
        for a in self.run.node("publish").outputs:
            if a.kind == "program":
                self.line(a.path.split("/")[-1], BLUE)
        self.line("离线离散采样，未验证连续扫掠与控制器联锁。禁止直接上机。")

    def matrix(self):
        rows = self.run.lineage
        self.kpis([(v+" / 条", sum(r.verdict == v for r in rows), c[0]) for v, c in VERDICTS.items()])
        self.line("选择焊缝查看血缘与判定依据", px=13)
        cols = min(len(rows), max(2, self.w//96))
        width = (self.w+6)//cols-6
        selected = next((r for r in rows if r.weld_id == self.selected_id), rows[0])
        for start in range(0, len(rows), cols):
            group = rows[start:start+cols]
            flags = Qt.TextWrapAnywhere | Qt.AlignCenter
            height = max(45, max(QFontMetrics(font(14, True)).boundingRect(
                QRect(0, 0, width-12, 100000), flags, r.weld_name).height()+20 for r in group))
            for i, r in enumerate(group):
                x = 16+i*(width+6)
                self.tiles[r.weld_id] = QRect(x, self.y, width, height)
                fg, bg = VERDICTS[r.verdict]
                self.box(x, self.y, width, height, bg, 6, fg if r == selected else None)
                self.text(x+6, self.y, width-12, r.weld_name, 14, fg, True, Qt.AlignCenter, height)
            self.y += height+7
        r = selected
        fg = VERDICTS[r.verdict][0]
        self.section(f"{r.weld_name}    /    焊缝血缘")
        self.pair("判定", r.verdict, fg)
        self.pair("焊位 / 长度", f"{r.position or '—'}    ·    {number(r.length_mm)} mm")
        arms = list(self.run.node("assign").metrics.get("arm_counts", {}))
        arm = f"Arm-{arms.index(r.robot_id)+1}" if r.robot_id in arms else (r.robot_id or "未分配")
        self.pair("执行臂 / 工步", arm+"    ·    "+(r.setup_id or "原位"))
        axes = []
        for key, values in r.external_axis_summary.items():
            for i, a in enumerate(values, 1):
                span = number(a["start"])
                if a["minimum"] != a["maximum"]:
                    span = number(a["minimum"])+" 至 "+number(a["maximum"])
                axes.append(f"{key}  E{i}   {span} {a['unit']}")
        self.pair("外轴", "\n".join(axes) or "无记录")
        for record in r.reviews:
            if record["gate"] == "weld_review":
                state = "保留 · 方向翻转" if record["flipped"] else "保留" if record["enabled"] else "已剔除"
                self.pair("人工确认", state, BLUE)
            else:
                self.pair("工艺复核", "已调整" if record["change"] else "原值通过", BLUE)
        self.pair("工艺 / 道次", f"{r.process_name or '—'}    ·    {r.pass_count or '—'} 道")
        self.pair("板厚来源", r.thickness_source or "未匹配")
        self.pair("电流 / 电压", f"{number(r.current_a)} A     {number(r.voltage_v)} V")
        self.pair("焊速 / 名义 Q", f"{number(r.travel_speed_mm_s)} mm/s    {number(r.heat_input_kj_mm, 3)} kJ/mm")
        self.simulation_text = ""
        if r.simulation:
            data = r.simulation
            self.line(f"离线仿真 · 粗扫表面覆盖 {number(data.get('coverage_pct'), 1)}%", SOFT, True, 13)
            self.simulation_text = (f"离线仿真 · RANSAC {number(r.groove_angle_deg)}°   /   "
                                    f"角根偏差 {number(r.root_error_mm, 4)} mm")
            self.line(self.simulation_text if r.groove_angle_deg is not None else
                      "无有效 RANSAC 截面，未估算坡口角与角根偏差", BLUE, True, 13)
            if r.penetration_mm is not None:
                q = data["heat_input_kj_mm"]
                self.line(f"离线经验估算 · Q {q:.3f} kJ/mm   /   熔深 {r.penetration_mm:.2f} mm", TEAL, True, 13)
                self.line(f"热输入 {data['thermal_status']}   ·   非实测金相，须复核 WPS", AMBER, px=13)
            else:
                self.line("未参与热输入经验估算", AMBER, px=13)
        self.pair("规划 / 碰撞", f"{r.plan_status}    ·    {number(r.collision_count)} 次",
                  GREEN if r.plan_status == "CLEAR" else RED)
        if r.min_dual_clearance_mm is not None:
            self.pair("双臂净距下界", number(r.min_dual_clearance_mm)+" mm")
        self.pair("导出程序", "\n".join(s.split("/")[-1] for s in r.exported_files) or "未导出", BLUE)
        self.section("判定依据")
        for reason in r.verdict_reasons:
            self.line(reason, fg, True)
        self.line("仅限离线验证，严禁直接上机。", px=13)


class AgentCharts(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel()
        self.title.setObjectName("section")
        self.title.setStyleSheet("font-size:16px; padding:12px 16px;")
        column.addWidget(self.title)
        self.switch = QWidget()
        row = QHBoxLayout(self.switch)
        row.setContentsMargins(9, 5, 9, 0)
        row.setSpacing(3)
        self.group = QButtonGroup(self)
        for i, (_, name, unit) in enumerate(MEASURES):
            b = QPushButton(f"{name} ({unit})")
            b.setStyleSheet("padding:7px 3px; font-size:12px;")
            b.setCheckable(True)
            self.group.addButton(b, i)
            row.addWidget(b)
        self.group.button(0).setChecked(True)
        self.group.idClicked.connect(self.change_measure)
        column.addWidget(self.switch)
        self.weld_combo = QComboBox()
        self.weld_combo.setAccessibleName("选择截面焊缝")
        self.weld_combo.currentIndexChanged.connect(self.change_weld)
        column.addWidget(self.weld_combo)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.canvas = ChartCanvas()
        self.scroll.setWidget(self.canvas)
        column.addWidget(self.scroll, 1)

    def change_measure(self, index):
        self.canvas.set_data(self.canvas.run, self.canvas.code, index)

    def change_weld(self, index):
        if index >= 0:
            self.canvas.selected_id = self.weld_combo.itemData(index)
            self.canvas.reflow()
            self.canvas.weld_selected.emit(self.canvas.selected_id)

    def present(self, run, code, full=False):
        full = run.profile == "full_12" if run else full
        titles = FULL_TITLES if full else TITLES
        self.title.setText(f"{code}    /    {titles[int(code)]}")
        self.switch.setVisible(code == ("08" if full else "06"))
        rows = run.steps[code].metrics.get("by_weld", {}) if run and full and code == "05" else {}
        self.weld_combo.setVisible(bool(rows))
        if code != self.canvas.code or run is not self.canvas.run:
            self.scroll.verticalScrollBar().setValue(0)
        self.canvas.set_data(run, code, self.group.checkedId())
        if rows:
            with QSignalBlocker(self.weld_combo):
                self.weld_combo.clear()
                for key, row in rows.items():
                    self.weld_combo.addItem("截面焊缝    /    "+row["weld_name"], key)
                self.weld_combo.setCurrentIndex(max(0, self.weld_combo.findData(self.canvas.selected_id)))
                self.canvas.selected_id = self.weld_combo.currentData()
                self.canvas.reflow()
