# WeldStudio MVP-2 / MVP-3 架构与接口规格书（v0.2 · 已吸收 Executor 评审）

> 作者：Qwen4｜软件学习与模仿分析师 · 2026-12-23
> 依据：`docs/research/01-verbotics-weld-functional-analysis.md`（归档调研）、
> 当前 MVP-1 代码（`src/weldstudio/`）、公开开源组件文档。
> 合规边界：本轮未访问 `E:\Welding Software\Verbotics` 的二进制/DLL，未反编译；
> 全部结论来自文本观察 + 公开资料 + MVP-1 已落地代码。
> 状态：v0.2（2026-12-23）—— 已按 Executor 工程评审（msg_10512b02792a）修订，
> 采纳情况见 §6.1。待用户拍板后升 v1.0 启动实现。

---

## 0. 总纲：从 MVP-1 到 MVP-2 的架构跃迁

MVP-1 已经把「工程数据 + 四类设置 + 焊缝 + 简化焊枪包络 + R-tree/SAT 干涉检测 +
`.weldproj` 原子包」打通，数据模型是纯 dataclass + 封闭 JSON Schema（`weldstudio/1`，
`additionalProperties=False`），单位 mm/deg，位姿为行主序 4×4 右手刚体矩阵。
这套纪律是 MVP-2 能平滑演进的根基。

MVP-2 的本质跃迁是：**从"焊枪圆柱对工件"的单点几何问题，升级为"六轴机器人整机
在关节空间中对全工作站的运动学 + 碰撞联合求解问题"**。因此架构上新增四个正交模块，
且全部通过既有 `core/` 数据总线与 `collision/` 检测原语复用：

```
src/weldstudio/
├── core/            # 既有：Project/Workpiece/WeldSeam/RobotCell + schema + project_io
│   ├── models.py    # 扩展：RobotModel/Positioner/PositionerAxis/Fixture/Program 数据类
│   └── schema.py    # 扩展：cell.json 保持 v1；robot.json / program.json 独立版本封闭 schema
├── robot/           # 新增：URDF 装载、FK/IK、关节限位与奇异点
│   ├── urdf_loader.py   # 受限 XML 解析串联 URDF 子集 → 关节链模型（缓存三角网格）
│   ├── kinematics.py    # ikpy 链装配 + 多解 IK + 限位/缠绕/翻转校验
│   └── limits.py        # 关节限位、可达性包络、奇异点判据
├── collision/       # 升级：整机联动检测（复用现有 checker/torch 原语）
│   ├── checker.py   # 既有 Obstacle/triangle_hits 保留，新增场景组装器
│   ├── scene.py     # 新增：机器人连杆 + 焊枪 + 工件 + 夹具 + 变位机 → 碰撞世界
│   └── torch.py     # 既有：包络/姿态/站位采样（被 scene.py 复用）
├── trajectory/      # 新增：轨迹程序模型与时间轴
│   ├── program.py   # Home→Approach→Weld→Retract→Transition 段模型
│   ├── plan.py      # MVP-2 顺序点位；MVP-3 接入 RRT/优化
│   └── playback.py  # 时间轴求值（Qt.QTimer → viewport 关节/焊枪刷新）
├── welds/           # 既有：detector（MVP-3 扩展 XCAF 多体识缝）
├── cad/             # 既有：importer（MVP-3 扩展 OCP XCAF/BRep 布尔求交）
├── app/             # 既有：main_window + viewport（挂时间轴 UI 与机器人可视化）
└── export/          # 新增（MVP-3 主体）：IR 轨迹 → 插件后处理器（FANUC .ls 首发）
```

关键设计原则（继承 Verbotics 调研的可移植经验，见 01 号文档 §架构）：

1. **JSON 领域模型 + 封闭 schema 是唯一事实源**；机器人/变位机/轨迹都进 `cell.json`
   或新 `program.json`，不放代码常量。`.weldproj` 仍是唯一交付格式。
2. **检测原语只有一份**：`checker.py` 的 R-tree 宽相 + 三角 SAT 窄相 + 水密封装包含
   检测继续作为唯一几何裁决者；MVP-2 只新增"场景组装"层（scene.py），把机器人
   连杆、焊枪、夹具、变位机统一变换到世界系后喂给既有检测器。避免双引擎漂移。
3. **IK 与碰撞解耦**：`robot/kinematics.py` 只输出关节解与质量指标；
   `collision/scene.py` 只吃关节向量吐 `PE_*` 错误码。二者通过 `Program` 数据组合。
4. **错误码沿用 `WeldError(code, detail)` 体系**，新增 `PE_*` 前缀（见 §3.4），
   与 MVP-1 的 `ERR_*` 并存，UI 诊断表格零改动即可显示新错误。

---

## 1. MVP-2 工作站与设备建模（Cell Setup）

### 1.1 目标

把 MVP-1 `cell.json` 中"裸焊枪参数 + 单一 TCP 矩阵"扩展为完整工作站描述：
六轴机器人（URDF + 碰撞网格）、焊枪安装法兰与 TCP 标定、工件夹具（固定）、
变位机外部轴（旋转/双轴）。用户可在 UI 中为工程指定机器人型号、摆位（基坐标系
相对工件世界系的 placement）、以及夹具/变位机的简化几何。

### 1.2 内置示例机器人选型（clean-room 决策）

**推荐：自绘参数化 6 轴焊接机器人 URDF（`assets/robots/weld6_demo/`）**，理由：

- UR 系列（`UniversalRobots/Universal_Robots_ROS2_Description`）URDF 质量高、
  `link_fk()`/`collision_trimesh_fk()` 直接可用，但许可为 BSD-3，且其 mesh 是
  厂商导出件；作为"示例"引入没有问题（BSD 允许再分发，保留版权声明即可）。
- 因此折中方案：**内置 demo 用 UR5e 参数（关节限位/连杆长度取自公开 URDF）**，
  几何体用简化碰撞原语（关节侧圆柱 + 连杆胶囊近似）自建，不直接分发 UR mesh。
  这既保住"独立实现"的洁净室姿态，又获得真实可达性/限位数据的代表性。
- URDF 规范本身（XML schema：`robot/link/joint/visual/collision/origin/limit/
  dynamics`）是公开标准，任何机器人厂商的 URDF 都能被同一装载器读取，
  这也是 MVP-2 之后接真机的通用入口。

目录规划：

```
assets/robots/weld6_demo/
├── weld6_demo.urdf          # 参数化 6 轴（J1..J6，限位 ±180°/±180°/±180°，
│                            #   J1 连续关节 wrap=wrap）
├── meshes/                  # 可选简化碰撞 STL（每个 link 一个凸/低面数网格）
└── robot.json               # 元数据：工作半径、负载、焊枪法兰定义
```

### 1.3 工作站数据模型（`core/models.py` 扩展；`cell.json` 保持 v1 不变）

新增数据类（与现有 `RobotCell` 并存；`RobotCell` 保留为"焊枪几何 + TCP"角色，
`cell.json` 字段与语义在 MVP-2 完全不变，工作站信息全部进独立的
`robot.json` / `program.json`）：

```python
@dataclass
class RobotModel:
    name: str                      # "weld6_demo" 或用户 URDF 文件名
    urdf_file: str                 # zip 内相对路径 assets/robots/<name>/<name>.urdf
    base_matrix: tuple[float, ...] = IDENTITY   # 基坐标系在工件世界系中的位姿
    joint_zeros: tuple[float, ...] = ()         # Home 位形（deg），长度=自由度数
    id: str = field(default_factory=uid)

@dataclass
class PositionerAxis:
    kind: str                      # "revolute" | "prismatic"
    axis_matrix: tuple[float, ...] = IDENTITY   # 轴向（父系内，右手）
    limit: tuple[float, float] = (-180., 180.)  # revolute: deg；prismatic: mm
    home: float = 0.0              # 零位关节值

@dataclass
class Positioner:
    kind: str                      # "turntable" | "positioner_2axis" | "linear_track"
    placement: tuple[float, ...]   # 安装位姿 4×4（行主序，同 Part.matrix 约定）
    parent: str | None = None      # 父坐标系引用：None=world，否则为机器人 base id
    axes: list = field(default_factory=list)    # PositionerAxis 列表，顺序=运动链顺序
    id: str = field(default_factory=uid)

@dataclass
class Fixture:
    name: str
    holds: tuple[str, ...]         # 被夹持 Workpiece id（仅引用；被夹件自身网格参与碰撞）
    envelope: ...                  # 夹具本体几何（盒/柱包络或网格）；与被夹持对象
                                   #   分开建模，避免同一实体重复碰撞
    placement: tuple[float, ...] = IDENTITY
    id: str = field(default_factory=uid)
```

`Project` 增加可选字段（全部带默认值，`asdict` 序列化后旧工程加载时按默认回填）：

```python
@dataclass
class Project:
    ...
    robots: list[RobotModel] = field(default_factory=list)
    positioners: list[Positioner] = field(default_factory=list)
    fixtures: list[Fixture] = field(default_factory=list)
    programs: list[Program] = field(default_factory=list)  # 唯一轨迹数据定义
    # （Program 数据类只在 models.py 一份；Qt 播放控制器放 app/）
```

**坐标与单位约定（子任务 a 第一步冻结）**：

- 变换链 `T_world_base · T_base_robot · … · T_flange_tcp`，行主序 4×4，
  左乘作用列向量（与 MVP-1 一致）。world=工件世界系，base=机器人基座系，
  flange=工具安装法兰，TCP=焊枪尖端；每个引用的变换方向在 UI 中明示。
- URDF 内部 m/rad → 装载时**一次性**换算为工程 mm/deg，此后不再二次换算。
- `WeldSeam` 保持单 `part_id`（MVP-1 语义）；多件焊缝引用（`part_ids` 元组）
  **推迟 MVP-3**，schema 只预留字段；部件相对其定位父系移动后，依赖焊缝
  必须重算（提示而非静默保留）。

### 1.4 `.weldproj` 向后兼容与包结构策略（按 Executor 评审修订）

**包结构**：MVP-1 四份必需文档（project/welds/settings/cell.json）+ `parts/**`
保持不变。扩展为两份**可选**文档：

- `robot.json`：**单一对象**，自带 `"robot-schema": "weldstudio/robot/1"` 版本
  字段，含 `robots` / `positioners` / `fixtures` / `assets` 四个数组
  （不是无版本的顶层数组）。`assets` 逐项声明 zip 内 URDF 与网格的相对路径、
  字节数与 SHA-256。
- `program.json`：同样自带独立版本 `"program-schema": "weldstudio/program/1"`，
  含 `programs` 数组。

**读取侧改造**（Executor 核实现状：`load_project` 遍历 SCHEMAS 强制读取全部
文档、`names != expected` 即拒绝、`schema.obj` 全字段 required——**仅给
dataclass 加默认值不够**）：

1. 拆分"必需四文档"与"可选扩展文档"两张清单；扩展缺失 → 空列表 + UI 提示，
   MVP-1 行为不变。
2. 按版本字段选择校验器并**显式迁移**；未知版本、缺关键轴/位姿/引用 →
   明确报错，不静默回填。
3. 只有扩展 schema 中声明为可选的字段才回填默认；必填字段（机器人 base 位姿、
   变位机轴定义、资产引用）缺失即拒绝。
4. 资产逐项验证：相对路径（禁 `..` 越界与绝对路径/外部 URI）、zip 内存在、
   无重复条目、字节数与 SHA-256 匹配、引用完整性（robot.json 声明 ↔ assets
   清单 ↔ URDF `<mesh filename>`）；读写同一限额，计入 1 GiB 上限。
5. URDF 用受限 XML 解析：禁 XML 外部实体（DTD/ENTITY）；网格一律 zip 内相对
   路径，`ZipFile.read()` 取字节 → `trimesh.load(file_obj=...)`，永不解压到
   磁盘（沿用 `project_io` "只读命名字条目"纪律）。

**兼容矩阵**（实现时写入 README）：

| 读取方 ↓ / 包 → | MVP-1 包（四文档） | MVP-2 包（四文档+扩展） |
|---|---|---|
| MVP-1 程序 | ✅ | ❌ 拒绝（未知条目，明示升级提示） |
| MVP-2 程序 | ✅ 无扩展 → 空工作站，行为同 MVP-1 | ✅ |

**修正**：MVP-1 并不把碰撞检测报告写入 ZIP（报告是派生数据），故不存在
"旧报告补字段"问题；`CollisionReport` 新增字段只影响内存与 UI，无包格式
兼容负担。

---

## 2. MVP-2 运动学：FK/IK 选型与实现（Windows `weld_olp` 环境实测导向）

### 2.1 环境约束复核（已核实 + Executor 实测修订）

`weld_olp`（Python 3.12.16，`E:\Anaconda\envs\weld_olp`）无本地 C++ 编译链。
Executor 已核实：ikpy 5.0.0、NumPy 2.4.6、SciPy 1.18.1、Trimesh 5.2.6、
rtree 1.4.1 已装；urdfpy、networkx、lxml、FCL、Cython 均未装。

| 候选 | Windows py312 可得性（实测） | 结论 |
|---|---|---|
| **ikpy 5.0** | 已安装，纯 Python；数值优化型 IK | **主链**：锁定 5.0.0 |
| **urdfpy 0.0.22** | 自身 wheel 仅 26 KB，但精确锁定 networkx==2.2 与 pycollada==0.6（PyPI 只有 sdist 无 wheel），另拉 pyrender | **删除硬依赖**，不用 `--no-deps` 绕过；改用**受限 XML 解析自写 URDF 串联子集装载**（可选 defusedxml 0.7.1，约 25 KiB） |
| **python-fcl 0.7.0.11** | cp312 win_amd64 wheel 存在；连同 Cython 3.3.2 隔离加载实测：下载 3.79 MiB、展开 15.07 MiB，与 Trimesh/rtree/OCP/VTK/Qt 同进程导入正常；单位盒 0.9 偏移命中、1.5 分离且间距 0.5 | **保守候选筛选**：只做宽相，SAT/包含仍裁决；FCL mesh 阴性不得直接淘汰完全包含对；默认关闭，上线前 `pip --dry-run --only-binary=:all:` 核对并锁定 Cython+FCL 版本 |
| **Pinocchio** | conda-forge win-64 已有 `pinocchio-python-4.1.0-py312h03d9780_2` 与 `libpinocchio-4.1.0`（两包约 17 MiB，未计 CasADi/coal/eigenpy/Boost 传递依赖）；无 pip wheel | 另建 env 做性能对照，不进硬依赖 |

**ikpy 使用纪律**（Executor 核实）：`orientation_mode='all'`；用
`optimizer_budget` 而非无效的 `max_iter`；解必须经 **FK 重验位置与姿态**后才
可用。ikpy 无公开 `Chain.jacobian()`——几何雅可比由 FK 各关节轴自行构造
（§2.3）。

结论：MVP-2 运动学主链 = **自写受限 URDF 子集装载（`robot/urdf_loader.py`）+
ikpy 5.0（链 IK/多解/优化）+ 自写限位/奇异点/缠绕校验层**。零新增硬依赖
（defusedxml 可选）。Pinocchio 仅性能对照。

### 2.2 关节链装配（`robot/urdf_loader.py` + `robot/kinematics.py`）

- `urdf_loader.load(robot_model, zip_file) -> RobotKin`：解析 URDF，抽取
  serial chain（base_link → tool_flange），产出 `RobotKin`：
  各关节 `name/axis/type(lower,upper)/origin`、每连杆简化碰撞网格
  （`trimesh`，来自 URDF `<collision>` 或生成的胶囊/圆柱）。
  非 serial（差速/并联）链 → `PE_CHAIN_UNSUPPORTED` 明确报错，不静默截断。
- `kinematics.py` 用 ikpy `Chain` 装配同一条链（ikpy 以 DH/关节序列建模），
  提供三个纯函数：

```python
def fk(kin: RobotKin, q: Vec) -> np.ndarray: ...
def ik_all(kin: RobotKin, target: np.ndarray, seeds: list[Vec]) -> list[IKSolution]:
    """每个 seed 一个解；返回 (q, residual_mm, wrist_flip, q_within_limits)。"""
def ik_best(kin: RobotKin, target: np.ndarray, seeds, penalty: float) -> IKSolution | None:
    """按 (残差, 限位裕度, 离当前位形距离) 加权选优；全失败返回 None。"""
```

- **多解策略**：**不保证任意 6R 链最多 8 解**（Executor 更正；腕部翻转组合
  只是常见情形，不作上界承诺）。MVP-2 策略：**首站多 seed**（4 个预设：
  两种腕翻转 × 两种肩部左右），**后续站热启动**（上一站解作首 seed；失败/
  跳变/碰撞时才扩展回多 seed）。实测（代理 6R 链、120 mm 直线 300 站、
  NumPy 后端、optimizer_budget=80、末关节固定 0）：热启动单 seed 中位
  0.69–0.71 ms、P95 0.87–0.95 ms；每站 5 seed 中位 9.68–9.76 ms、300 站
  2.99 s（早期另一运行曾达 7.71 s）。故 **<5 ms 只对热启动单 seed 成立**，
  扫描预算按多 seed 修正。解析解穷举留给 MVP-3 可达性预计算（§4.2）。
- **连续性（防关节跳变）**：对相邻轨迹站，`ik_best` 的代价函数包含
  `‖q_i − q_{i-1}‖_1` 项；若最优解与上一站关节差 > 30° 且残差相近，记录
  `PE_JOINT_FLIP` 警告（不阻断，交用户裁决）。

### 2.3 关节限位、>360° 缠绕与奇异点（`robot/limits.py`）

- **限位校验**：逐关节 `lower ≤ q ≤ upper`（deg）。URDF 中 `continuous` 关节
  （如 J1 常为无限回转）特殊处理：记录累计缠绕量 `wrap_total`，当
  `|wrap_total| > 360°` 时报 `PE_JOINT_WRAP`（提示整圈缠绕，需重排 Home）。
  这正是 Verbotics 调研中"轴缠绕检查"的可移植等价物。
- **奇异点判据**：自写几何雅可比 `J(q)`（6×n）——由 FK 沿链取各旋转关节轴
  与世界平移分量构造（ikpy 无公开 `Chain.jacobian()`），按连杆特征长度
  归一化后做 SVD。判据
  `σ_min(J)/σ_max(J) < 1e-3`（可配置）→ `PE_SINGULARITY`，并输出最近奇异方向
  （`J` 最小奇异值对应奇异向量），供 UI 提示"腕奇异/肘奇异"。MVP-2 只标记
  不修复；MVP-3 用零空间阻尼（DLS, `J^T(JJ^T+λ²I)^{-1}`）穿越。
- **可达性**：`ik_best` 无解或残差 > 0.1 mm → `PE_IK_UNREACHABLE`，detail 附
  TCP 目标点与最近可达距离估计（对目标做可达包络球投影，1 次迭代即可）。

### 2.4 基准验证（写入测试）

- `tests/test_kinematics.py`（Executor 实测基线，随机种子 20261223）：
  用正式创建模前的 **6R 代理链**（非 weld6_demo）做 200 随机可达点 FK→IK
  往返。**两类初值分开测试**：(a) 带 0.08 rad 标准差扰动的初值 → 实测
  200/200 收敛；(b) 全零初值 → 实测仅 185/200，不得与 (a) 混算通过率。
  容差规定：位置 ≤0.1 mm 且姿态 ≤0.001 rad（替代无单位的 1e-6）。
  **数值未收敛 ≠ 几何不可达**：未收敛报 `PE_IK_NO_CONVERGE`（§3.4），
  多 seed + 扩大预算仍失败才允许报 `PE_IK_UNREACHABLE`。
  另对 20 个已知奇异位形（腕重合）确认 `PE_SINGULARITY` 触发。
- 性能基准（`scripts/bench_ik.py`）：热启动单 seed 中位 <5 ms；首站多 seed
  与全程扫描按 §2.2 实测预算执行（300 站多 seed ≈3 s；含碰撞联动 ≤10 s
  为固定 demo 预算，实机型另测）。

---

## 3. MVP-2 整机联动碰撞与可达性诊断

### 3.1 从"焊枪-工件"到"全工作站"的场景模型（`collision/scene.py`）

现状：`checker.check_weld` 只检测焊枪包络（`torch.envelopes`）对工件网格。
升级为一个**碰撞世界组装器**，输入关节向量与位姿，输出 `CollisionReport`：

```python
@dataclass
class CollisionWorld:
    robot_links: list[Obstacle]      # 机器人各连杆网格（FK 变换到世界系）
    torch: Obstacle                  # 焊枪包络（复用 torch.envelopes）
    parts: list[Obstacle]            # 工件（既有 Workpiece 网格，世界系）
    fixtures: list[Obstacle]         # 夹具包络（Fixture.envelope 或共享 part 网格）
    positioners: list[Obstacle]      # 变位机平台/回转体（按 Positioner 当前角变换）

def build_world(project, robot, q) -> CollisionWorld: ...
def check_world(world, pairs: set[tuple[str,str]]) -> CollisionReport: ...
```

- **邻接剔除**：按**显式允许接触对**清单排除（机器人连杆父子对、焊枪-法兰
  安装对等），清单外的一切候选对都精检；不做隐式"相邻即跳过"。
  静态索引（工件/夹具/变位机网格的 R-tree）一次构建、全程复用，
  **不得每站重建**；每站只重建机器人连杆的世界系变换（代理联测已按此
  达到站 P95 6.60–6.73 ms）。
- **检测原语复用 + 一处扩展**：`Obstacle`（R-tree + 水密封装包含）与
  `triangle_hits` 搬用；但现有 `Obstacle.intersects` 只返回布尔，需扩展为
  可返回**可空侵入深度**（None=相交但深度未算），供 `PE_COLLISION` detail
  使用。焊枪包络继续由 `torch.envelopes` 生成并按 TCP 位姿变换。
- 可选加速开关 `WELDSTUDIO_FCL=1`：`python-fcl` 只做**保守候选筛选**（宽相），
  SAT 与包含检测仍是唯一裁决者；FCL mesh 碰撞阴性不得直接淘汰完全包含对。
  默认关闭；启用前锁定 Cython+python-fcl 版本（§2.1 实测），并跑与纯 Python
  路径的逐位回归对比。

### 3.2 检测调度：轨迹级扫描

对 `Program`（§4）的每一站：

```
for pose in stations:            # 复用 torch.stations（≤10 mm 步距、≥5 姿态）
    q = ik_best(target=pose.tcp, seeds=[...])   # §2.2
    if q is None: report += PE_IK_UNREACHABLE
    elif limit/flip/singular issues: report += PE_*   # §2.3
    else: report += check_world(build_world(project, robot, q))
```

每站聚合一条 `CollisionSample`（沿用现有结构，扩展 `joints: list[float]`
字段记录关节解）。**每站允许多个诊断并存**：限位/奇异警告不得短路碰撞检测
（反之亦然）。`CLEAR` 语义收紧：只有 IK 收敛、检测完成且零命中才标 CLEAR；
无解、数值未收敛、任务取消、未检查一律不得标 CLEAR（分别为
`PE_IK_UNREACHABLE` / `PE_IK_NO_CONVERGE` / `PE_NOT_CHECKED`）。
**现有诊断表格需扩展**（关节列、多诊断行、新码着色），不是零改动。
点击行 → 视口按关节解摆出机器人 + 红色冲突段。

### 3.3 性能预算与降级路径

| 场景 | 预算 | 实测依据（Executor，代理 6R 链） |
|---|---|---|
| 300 站 × (热启动 IK + FK 复核 + 整机检测) | ≤ 10 s（33.3 ms/站，**固定 demo 预算**） | 两次复测 1.81 s / 300 站，站 P95 6.60–6.73 ms（6×48 面连杆 + 三段枪体 + 36 面 T 件，34 对）；实机型与正式 weld6_demo 模型确定后另测 |
| 单站实时摆位（拖动变位机） | ≤ 200 ms | 单点 IK + 检测；静态索引复用 |
| 可达性预扫描（整包络） | MVP-3 | 关节空间栅格/八叉树预计算，离线脚本 |

代理联测中全部 300 站存在某种干涉、214 站枪-件命中，且**无变位机、无 UI**
——不能据此认定正式整机达标，正式 demo 确定后必须重跑基准。

**线程模型（已确认）**：扫描与预计算跑 **QObject worker + QThread**；
`guard()` 仅作同步异常包装，不承担长任务。详见 §4.3。

### 3.4 错误码体系（`PE_*`，对齐 Verbotics 调研命名）

沿用 `WeldError(code, detail)`；`code` 命名空间与 `ERR_*` 并存：

| code | 含义 | detail 必含 |
|---|---|---|
| `PE_COLLISION` | 连杆/焊枪/夹具/变位机干涉 | 冲突对名称、侵入深度估计、站索引 |
| `PE_JOINT_LIMIT` | 超关节限位 | 关节名、q、[lower, upper] |
| `PE_JOINT_FLIP` | 相邻站关节跳变（腕翻转） | 关节名、Δq、两解残差 |
| `PE_JOINT_WRAP` | 连续轴缠绕 >360° | 关节名、累计角 |
| `PE_IK_UNREACHABLE` | IK 无解（多 seed + 扩预算仍失败） | 目标 TCP、最近可达距离 |
| `PE_IK_NO_CONVERGE` | 数值未收敛（≠ 几何不可达） | 残差、已用预算、seed 数 |
| `PE_NOT_CHECKED` | 取消/未检查（不得标 CLEAR） | 站索引、原因 |
| `PE_SINGULARITY` | 雅可比奇异 | 最小奇异值、奇异类型（腕/肘） |
| `PE_CHAIN_UNSUPPORTED` | URDF 非串联链 | 链摘要 |
| `PE_URDF_INVALID` | URDF 解析失败 | lxml/校验错误原文 |

`CollisionReport` 增加 `joints` 与 `code` 统计字段；`check_project` 输出按
`PE_*` 聚合的摘要行。报告是派生数据、不入 ZIP（MVP-1 即如此），无包格式
兼容负担。

---

## 4. MVP-2 轨迹组织与 3D 仿真动画

### 4.1 轨迹程序模型（`trajectory/program.py`）

沿用 `.weldproj` 纪律：轨迹是纯数据 + 封闭 schema，新条目 `program.json`：

```python
PHASES = ("home", "approach", "weld", "retract", "transition", "park")

@dataclass
class ProgramSegment:
    phase: str                    # 上述之一
    weld_id: str | None = None    # weld/approach/retract/transition 关联焊缝
    joint_mode: str = "ik"        # "ik" | "explicit"（显式关节向量）
    joints: tuple[float, ...] = ()   # joint_mode == "explicit" 时
    approach_mm: float = 30.0     # approach/retract 沿焊枪轴向外退距离
    speed_mm_s: float = 100.0
    process: str | None = None    # 起弧/收弧等（关联四类设置之一）
    id: str = field(default_factory=uid)

@dataclass
class Program:
    robot_id: str
    segments: list[ProgramSegment]
    home_joints: tuple[float, ...]     # Home 位形
    id: str = field(default_factory=uid)
```

段序生成规则（`trajectory/plan.py`）：对每条焊缝 W 生成
`Home → (transition→)approach(W) → weld(W) → retract(W)`，相邻焊缝间自动插
`transition`（两点间关节空间直线插补，逐点碰撞校验；失败则插入中间抬枪点
`PE_IK_UNREACHABLE` 报告）。MVP-2 全部为**顺序点位 + 直线插补**；
圆弧/样条与 RRT 留给 MVP-3（§5.2）。

### 4.2 可达性预计算（为 MVP-3 铺垫，MVP-2 只做轻量版）

MVP-2 提供 `scripts/preflight.py`：对目标焊缝包络做粗栅格（10 mm）可达性
热力图，标记不可达区域；输出 JSON 供 UI 底色渲染。MVP-3 升级为关节空间
八叉树/采样包络（Pinocchio 或自写采样均可，届时再定）。

### 4.3 时间轴播放与 UI（`trajectory/playback.py` + `app/`）

- **线程与求值分离**（Executor 确认）：**扫描/预计算**跑 QObject worker +
  QThread——不可变输入快照、独立几何索引、任务版本号、取消与进度信号；
  主线程按版本号丢弃过期结果。`guard()` 仅同步异常包装。
- **`TimelineController(QObject)` 只驱动已求解的时间轴**：`tick(t)` →
  按段速度积分求当前位形（关节插值），发信号 `posed(joints, tcp_matrix,
  phase)`；支持播放/暂停/单步/拖动进度条/循环。
  VTK actor 在主线程**增量更新矩阵**，避免每帧 `viewport.draw` 清场重建；
  轨迹线用既有 `_path` 叠加层，当前段高亮。
  转场段插补增加**关节角步长上限与外轴（变位机）同步采样**，不只插笛卡尔点。
- UI 挂接（`main_window.py` 扩展，不动 viewport 核心）：
  - 左树新增"轨迹程序"节点：焊缝右键 →"生成轨迹"（自动段序）；
  - 底部/右栏新增时间轴面板：Qt `QSlider` + 播放按钮，段色带显示 phase；
  - 视口新增"机器人"显示开关（复用现有"视图"菜单模式），机器人网格半透明，
    碰撞红色高亮沿用现有配色（RED/GREEN）。
- 保存：`program.json` 进 ZIP；播放位置等易变 UI 状态不入包。

### 4.4 MVP-2 验收标准（草案，供 Executor 细化）

1. 空工程 → 导入 demo T 型接头 → 添加 weld6_demo 机器人 → 300 mm 焊缝生成
   5 段轨迹 → 时间轴播放。**验收不接受"任何可解释 PE 即过"**：分别构造
   明确安全场景（全 CLEAR）、明确碰撞场景（指定站 `PE_COLLISION`）、
   明确不可达场景（`PE_IK_UNREACHABLE`），三者结果必须与构造一致。
2. 拖动变位机 90° → 实时重算，冲突站红色可见；恢复 → CLEAR。
3. 人为把 J2 限位改窄 → `PE_JOINT_LIMIT` 出现在诊断表格并可点击定位；
   限位警告与碰撞诊断同站并存、互不短路。
4. 包兼容（对齐 §1.4 矩阵）：MVP-1 旧包 → 新程序打开（无扩展、行为同
   MVP-1）→ 旧程序再读该包仍可用；扩展包往返（保存→重开）机器人/轨迹/
   资产完整还原；负例：缺件、路径越界、未知版本各自明确报错。
5. 播放交互：暂停、拖动进度条、取消扫描、旧结果失效（改参数后重扫时
   旧帧不残留）均通过。
6. **保留 MVP-1 原有 53 项回归全数通过**；`scripts/verify_ui.py` 风格截图
   覆盖：机器人装配视图、时间轴播放帧、碰撞诊断表格（含 `PE_*` 行）三图。

---

## 5. MVP-3 前瞻：架构预留与关键能力优势设计

### 5.1 OCP XCAF 装配层次 + B-Rep 曲面求交识缝（`cad/` 扩展）

现状：`cad/importer.py` 把 STEP 拍平成三角网格 + 拓扑边/面清单，
`welds/detector.py` 只能在**单件平面角钢**上做四象限采样识缝。
MVP-3 演进路径（全部走既有 `cadquery-ocp` 7.9.3 绑定，无新依赖）：

1. **保留装配层次**：`import_part` 增加 XCAF 模式（`XCAFDoc_DocumentTool` /
   `TDocStd_Document`），每个 STEP 装配的 children 成为独立 `Workpiece`
   （或新增 `Assembly` 容器）。`WeldSeam` 在 MVP-2 保持单 `part_id`
   （当前一个 STEP 已支持多实体）；**多件焊缝引用 `part_ids` 推迟到
   MVP-3**，届时 schema 向后兼容单 id → `[id]`，并配单一定位父系：
   部件相对父系移动后依赖焊缝要求重算。
2. **B-Rep 精确求交识缝**：用 `BRepAlgoAPI_Common` / `BRepIntCurveSurface_Inter`
   对相邻两件的面做精确交线计算（替代四象限采样），支持：
   - 曲面-曲面相贯线（圆管-圆管、圆管-平板）；
   - 多体交点聚合 → 候选交线 → 按夹角/长度过滤 → 生成 `WeldPoint` 折线；
   - 现有平面 fillet 检测保留为快速路径与回归基准。
3. **多道焊**：`WeldProcess` 增加 `passes: list[PassSpec]`（每道偏移/摆宽/
   电流），`trajectory/plan.py` 按道展开段序列；这是数据模型级预留，
   MVP-2 不实现，只在 schema 中留 `passes` 可选数组。

### 5.2 无碰撞避障规划与姿态优化（`trajectory/plan.py` → MVP-3）

- **采样规划**：引入 OMPL 的 Windows 路线评估——OMPL 无官方 win wheel，
  备选：(a) 自写 RRT/RRT-connect（numpy 百行级，与自写采样包络配合）；
  (b) `trimesh` 场景 + 自写势场引导。**推荐 (a)**：无新依赖、可测试、
  与 MVP-2 的 `check_world` 直接对接（每条边做碰撞校验）。
- **姿态寻优**：在焊缝法向/切向约束下优化工作角/行走角使
  `min_i σ_i(J)` 与碰撞裕度最大（沿现有 `torch.pose()` 参数化，1–2 维搜索，
  scipy `differential_evolution` 即可，已有依赖）。
- **路径简化**： waypoints 串 → 视线简化（line-of-sight pruning，逐段
  `check_world` 验证）+ 关节空间 shortcut；输出仍为 `ProgramSegment` 列表，
  与 MVP-2 播放/导出管线同构。

### 5.3 控制器无关中间轨迹（IR）+ 插件后处理器（`export/`，MVP-3 主体）

```
export/
├── ir.py           # 中间表示：TrajectoryIR = 关节/笛卡尔点列 + 工艺元数据 + 坐标系引用
├── base.py         # PostProcessor 协议：process(ir, project) -> ExportResult(bytes, report)
└── plugins/
    ├── fanuc_ls.py # 首发：FANUC .ls 模板（公开语法：POS/JP/UT 坐标系、
    │               #   CALL/REGISTER/PATH 指令、起收弧 ATC/WELD 指令映射）
    ├── rapid_stub.py   # ABB RAPID 占位（接口签名齐全，输出 skeleton）
    └── yaskawa_stub.py # 安川占位
```

- IR 设计原则：只含**机器人无关语义**（TCP 笛卡尔点 + 关节解 + 工艺参数 +
  用户坐标系引用名），不含任何控制器专有指令；后处理器插件只做翻译。
  注册机制：`export/base.py` 提供 `ENTRY_POINTS`/显式 `PLUGINS` 表，
  MVP-2 只需在 `Program` 导出时走 `ir.py` 组装（即使只有 FANUC 一个后端）。
- **`.ls` 首发价值**：FANUC 公开语法资料最丰富（.ls 为文本模板，
  变量替换即可生成），且 MVP-1 已验证"模板 + 参数"模式可行
  （`sample_welds.csv`/导出对话框同构）。

### 5.4 传感纠偏统一接口（MVP-3）

```python
# correction.py（新模块，接口先行）
@dataclass
class CorrectionResult:
    offset_matrix: tuple[float, ...]   # 作用于焊缝/轨迹的纠偏 4×4
    method: str                        # "manual" | "touch" | "icp"
    confidence: float
```

- `manual`：UI 输入 Δx/Δy/Δz/Δr（MVP-2 可先落地此法，零成本）。
- `touch`：触测寻位协议抽象（探针接触 4 点 → 圆/面拟合 → 偏移），
  MVP-3 接硬件或仿真探针。
- `icp`：点云配准（trimesh + scipy 已有；`trimesh.proximity` 或自写 ICP
  ~50 行），点云源：结构光相机（Zivid 公开 API 文档参考，接口层不绑定厂商）
  或扫描线。三者输出统一 `CorrectionResult`，由 `trajectory/plan.py` 应用到
  目标位姿——**上层规划代码对纠偏来源无感知**。

### 5.5 MVP-3 与 MVP-2 的接口冻结点（现在就定，防止返工）

1. `ProgramSegment` / `Program` 字段命名与语义（MVP-2 冻结）。
2. `CollisionWorld` / `check_world` 签名（MVP-2 冻结；MVP-3 规划器是它的调用方）。
3. `ir.py` 的 `TrajectoryIR` 结构（MVP-2 末定义草案，MVP-3 细化）。
4. `CorrectionResult` 结构（本文件 §5.4 即接口，MVP-2 只实现 manual）。
5. `PE_*` 错误码表（§3.4）新增只能追加、不改语义。

---

## 6. 与 Executor 的评审对接（已完成，2026-12-23）

> 评审问题已发 Executor（bot:91085c6f-4133-47d6-8478-9e9c7d6eb9c1，
> msg_b26d0eb5a219）；Executor 已通读 v0.1 全文并核对当前代码（pip check
> 通过，未修改仓库或环境），回复 msg_10512b02792a。结论已全部吸收进本文
> v0.2 对应章节。

### 6.1 Executor 反馈结论（采纳记录）

**总体判断：有条件可行，按三点修订后启动。**

1. **目录与兼容（→ §0/§1.3/§1.4 已修订）**：赞成 robot / collision/scene /
   trajectory / export 分层；Program 数据定义只留一份（models.py），Qt 控制器
   放 app。cell.json 保持 v1；robot.json 为带 `robot-schema` 版本的单一对象
   （robots/positioners/fixtures/assets 四数组）；program.json 独立版本化；
   Project 增加 programs。`load_project` 需拆分必需/可选文档清单并按版本
   显式迁移（仅 dataclass 默认值不够）。扩展资产逐项验证（相对路径/重复/
   尺寸/SHA-256/引用完整性，读写同限额），禁外部 URI 与 XML 外部实体。
   兼容矩阵：新读旧 ✅，旧读带扩展新包 ❌（须写入 README）。MVP-1 报告不入
   ZIP，无旧报告补字段问题。`part_ids` 推迟 MVP-3，保留单 part_id + 定位
   父系 + 移动后重算。变位机按轴 revolute/prismatic + 父子关系 + deg/mm
   行程；夹具几何与被夹持对象分离。冻结 world/base/flange/TCP 变换方向与
   m/rad 一次性换算。
2. **依赖与实测（→ §2 已修订）**：删除 urdfpy 硬依赖（networkx==2.2/
   pycollada 无 wheel + pyrender），改受限 XML 解析自写 URDF 子集装载
   （可选 defusedxml）→ ikpy.joint.Joint + Chain，锁 ikpy 5.0.0，
   `orientation_mode='all'`、`optimizer_budget`、FK 重验；自写几何雅可比
   （无公开 Chain.jacobian()）；不承诺 6R ≤8 解。python-fcl 隔离实测
   （3.79 MiB 下载 / 15.07 MiB 展开，无基础冲突）→ 仅作保守候选筛选，
   默认关闭、锁版本。Pinocchio 更正：conda-forge 已有 win-64 py312
   pinocchio-python 4.1.0（约 17 MiB，未计传递依赖），仍建议另环境。
   IK 实测：热启动单 seed 中位 0.69–0.71 ms（P95 0.87–0.95）；5 seed
   300 站 2.99 s；扰动初值 200/200、全零初值 185/200（分开测试，容差
   0.1 mm / 0.001 rad，未收敛 ≠ 不可达）。
3. **拆分与验收（→ §2.4/§3/§4 已修订）**：赞成 a→b→c→d；a 先冻结坐标/
   关节顺序/单位/program/诊断接口。a 验收含旧包→新读→旧读、扩展往返、
   缺件/越界/未知版本负例。b 用 6R 代理链实测基线（种子 20261223）。
   c 代理联测 1.81 s/300 站、P95 6.6–6.7 ms，但无变位机无 UI，正式模型
   须重跑；≤10 s 为固定 demo 预算；静态索引不逐站重建；邻接按显式允许
   接触对排除；`Obstacle.intersects` 需可空侵入深度；每站多诊断并存、
   警告不短路碰撞；无解/取消/未检查不得标 CLEAR；转场加关节角步长与
   外轴采样；诊断表格需扩展。d QObject worker + QThread（不可变快照、
   独立索引、任务版本号、取消/进度、丢弃过期结果）；QTimer 只驱动已求解
   时间轴；VTK 主线程增量更新。验收保留 53 项回归 + 明确安全/碰撞/不可达
   三场景 + 暂停/拖动/取消/失效 + 三图截图。

---

## 附录 A · 环境与依赖事实（含 Executor 实测更正）

- `weld_olp`：Python 3.12.16；已装 ikpy 5.0.0、NumPy 2.4.6、SciPy 1.18.1、
  Trimesh 5.2.6、rtree 1.4.1、vtk 9.6.2、cadquery-ocp 7.9.3.1.1
  （`docs/environment_weld_olp.txt`）；未装 urdfpy、networkx、lxml、FCL、Cython。
- **Pinocchio（更正）**：conda-forge API 已有 win-64
  `pinocchio-python-4.1.0-py312h03d9780_2.conda` 与
  `libpinocchio-4.1.0-hef15082_2.conda`（两包约 17.0 MiB，未计 CasADi、coal、
  eigenpy、Boost 等传递依赖）；无 Windows pip wheel（上游确认）。
  元数据源：`pypi.org/pypi/{包名}/{版本}/json`、
  `api.anaconda.org/package/conda-forge/pinocchio-python`。
- **python-fcl 0.7.0.11（实测）**：PyPI 有 cp312 win_amd64 wheel；连同
  Cython 3.3.2 于临时目录隔离加载，合计下载 3.79 MiB、展开 15.07 MiB；
  与现有 Trimesh/rtree/OCP/VTK/Qt 同进程导入正常；单位盒偏移 0.9 命中、
  1.5 分离且间距 0.5，R-tree 返回 12 三角形。未见基础冲突，复杂场景一致性
  未证明——故仅作保守候选筛选，上线前锁版本。
- **urdfpy 0.0.22（实测，弃用为硬依赖）**：自身 wheel 26,336 B，但精确锁定
  networkx==2.2 与 pycollada==0.6（PyPI 分别只有 zip 与 tar.gz、无 wheel），
  另拉 pyrender。API（`link_fk()`/`collision_trimesh_fk()`）仍可作为自写
  装载器的行为参照。URDF 为公开标准格式，受限 XML 解析串联子集即可。

## 附录 B · MVP-1 既有可复用资产清单

| 资产 | 位置 | MVP-2 用法 |
|---|---|---|
| R-tree 宽相 + 三角 SAT 窄相 + 水封包含 | `collision/checker.py` | 唯一几何裁决器，scene.py 复用 |
| 焊枪包络/姿态/站位采样 | `collision/torch.py` | 直接复用 |
| `WeldError(code, detail)` | `core/models.py` | `PE_*` 错误码沿用 |
| 封闭 schema + 校验器 | `core/schema.py` | `robot.json`/`program.json` 同构扩展 |
| 原子 ZIP I/O（命名条目、sha256、1 GiB） | `core/project_io.py` | 新条目同纪律 |
| 视口叠加层/拾取/截图脚本 | `app/viewport.py`, `scripts/` | 机器人可视化与验收截图 |
| 平面 fillet 检测（回归基准） | `welds/detector.py` | MVP-3 XCAF 识缝的对照 |





