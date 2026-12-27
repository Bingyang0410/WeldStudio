# WeldStudio · 六轴与双臂机器人焊接离线编程工作站

> **最新完整操作与功能验证手册（含三大标准场景、KUKA KRL、7 轴同步、12 节点内嵌智能体工作台与 Strata Qwen AI 助手）**：请直接查阅 [docs/USER_GUIDE.md](docs/USER_GUIDE.md)。

Windows 桌面焊接离线编程原型。可导入 STEP 装配、IGES（`.igs` / `.iges`）或 STL，创建和编辑焊缝，管理四类命名设置，检查简化焊枪与工件的干涉，并将原始 CAD 与设置一起保存为 `.weldproj`。核心代码、参数化示例和图标均为独立实现。功能规格参考 [归档文档](docs/research/01-verbotics-weld-functional-analysis.md)。

## 运行与演示

本机已在独立 Conda 环境中以可编辑方式安装。下列命令在 PowerShell 运行，无需激活其他环境。

```powershell
Set-Location E:\Orca\WeldStudio
$py = 'E:\Anaconda\envs\weld_olp\python.exe'
& $py -m weldstudio --demo-robot
# 兼容原来的 T 型接头示例
& $py -m weldstudio --demo
# 启动空白工程
& $py -m weldstudio
```

### 新建与复用工作站

1. 按 **Ctrl+Shift+W** 打开“新建工作站向导”。默认使用紧凑台和内置六轴 `weld6_demo`，也可搜索本地机器人或从磁盘加载 `.hecz` / `.hemz`。自定义台面长、宽各为 500–10000 mm，高为 300–2000 mm。空站承载面中心位于世界原点，加装垫块后工作台下移 60 mm。
2. 基座中心距台缘指基座原点到所选台边直线的水平垂距。前后侧沿世界 X 偏置，左右侧沿世界 Y 偏置，机器人 +X 指向台心。标高以承载面为零。取消自动推荐后可手动调整，摘要会提示底座与台边的间距限制。
3. 选择“暂不导入”并创建工作站，按 **Ctrl+S** 将空站保存为 `.weldproj`。用 **Ctrl+O** 重开模板，导入 `examples/t_joint_assembly.step`，选中工件后点击“居中落台”。“贴合台面”只调整 Z，绕世界轴旋转 90° 后会自动重新贴台。用“另存为”保留空站原件。
4. 按 **F6** 识缝，再按 **F8** 检查整机轨迹。可在“工作站”菜单按工件和焊缝重算推荐站位，在“视图”菜单切换坐标系与参考圈。蓝圈为臂展球与承载面的截圆，青色双圈为推荐区间，琥珀圈为内死区估计。参考圈忽略关节限位与障碍物，最终判定以 F8 离线规划为准。

向导为新识别的焊缝设置初始工作角和行进角。内置六轴采用 78° / 5°，干伸余量 28 mm，组件机器人采用 70° / 0°，干伸余量 16 mm。示例参数用于离线验证，使用前需核对实际焊枪、TCP 与工艺。运行 `& $py scripts/verify_m7_workcell_wizard.py` 可复现模板复用与两条焊缝的整机扫描，截图和 JSON 写入 `outputs/mvp3_verification/`。

### 模型库与机器人预览

按 **Ctrl+L** 打开模型库，可浏览资产、管理个人模型并将模型导入 3D 视口。也可用“导入 CAD”直接打开 `.hecz` 或 `.hemz`，查看带原始材质颜色的装配网格。

选中具有有效关节链的机器人后，在右侧拖动滑块调整姿态、查看世界 TCP 位姿，或生成关节演示、IK 示教轨迹并用底部时间轴回放。本机已验证 162 台机器人。演示轨迹未做碰撞检测，仅供预览，不写入焊接程序。

`assets/third_party/iaii_cas/` 仅存放本地授权的离线研究资产。Git 忽略整个目录，核心源码仓不提交或分发这些文件。没有该目录时仍可使用内置示例和个人模型库。

### 将组件机器人装入焊接工作站

1. 导入 `examples/t_joint_assembly.step`，按 **F6** 识缝。在 **Ctrl+L** 的机器人组件库选中 ABB IRB 2600 或 Fanuc ARCMate，点击“作为工作站机器人加载”。也可通过“工作站 → 从文件加载机器人”选择 `.hecz` / `.hemz`，或选中已导入的机器人部件后点击“设为当前工作站机器人并挂载焊枪”。
2. 工作站将预览部件移出工件列表。替换首台机械臂会清除该臂的旧轨迹程序。基座与 Home 为初始建议值，点击左树机器人名称可核对基座 XYZ、枪体尺寸与 TCP。工作站用机械法兰乘以工程的 `cell.tcp_matrix` 得到 TCP，组件自带的 `tool_frame` 仅用于预览。
3. 选择 W001，执行“工作站 → 仅为选中焊缝生成轨迹”。按 **F8** 扫描，点击诊断行定位碰撞。按 **F9** 寻优，检查完整程序通过后再回放和导出。验证示例只规划 W001，另一侧 W002 需要单独检查。

`.weldproj` 沿用 `weldstudio/robot/1`，`urdf_file` 指向包内 URDF 或组件原件。含组件的工程可离线重开，分享前请核对原件授权。FANUC `.ls` 仅供离线格式验证，不能在 ABB 上直接使用。

### 编辑焊缝、工艺和工作站

- **拆分、端剪、合并**　在焊缝属性栏或“焊接”菜单中操作。拆分位置和两端裁剪量均沿焊缝量取。合并会自动选向，默认最大间距 5 mm、最大夹角 35°。间隙以直线连接，合并后沿用所选焊缝的工艺。编辑会移除引用旧焊缝的程序，按 F8 重新生成并检查。
- **多道焊**　在左树展开“命名设置库 → 焊接工艺”，选中具体设置。双击表格编辑道次，焊速、电压、电流留空时继承基准值。可填充 Root / Fill / Cap 三道示例。变更会同步更新引用该工艺的标准程序，请重新扫描后再导出。
- **工作站搭建**　从“工作站 → 工作站搭建与配置”编辑夹具、变位机、机器人基座和焊枪 TCP。夹持勾选只豁免指定工件与该夹具的接触。变位机 Home 须在软限位内，软限位不能超出硬限位。配置在点击“应用配置”后生效，会清除旧扫描与临时纠偏。名称及可选软限位随工程保存。
- **外部点云**　在传感纠偏窗口选“ICP 外部点云文件”，指定测量工件和文件单位 mm 或 m，载入世界系点云。支持顶点在前的 ASCII / 二进制 PLY、ASCII / 未压缩二进制 PCD 和 XYZ 文本。PCD 会滤除非有限回波，至少需 12 个有效点。核对包围盒、矩阵、RMS 和内点率后再应用。原始点云和本次偏移不写入标称工程。

### MVP-3 离线操作

| 功能 | 操作与验证 |
| --- | --- |
| 工件归零落台 | 远坐标 CAD 导入后，在“文件”或“工作站”菜单点“一键居中落台 (归零原点)”。全部可见件一起平移，联合包围盒 XY 居中、最低点落在 Z=0。装配体请先显示所有关联件，也可在部件属性中点“全部可见件整体落台”。 |
| 装配与曲面识缝 | 在空工程中选择“文件 → 导入 XCAF 装配体 (STEP)…”，打开 `examples/pipe_plate_assembly.step` 或 `examples/two_part_lap_assembly.step`。按 Shift+F6 识别曲面和跨件焊缝。管板示例保留 R40 外圈，筋板示例有四条跨件焊缝。 |
| 多道焊 | 工艺的 `PassSpec` 定义每道横向、高度、工作角、行走角、焊速和工艺覆盖。运行 3c 验证脚本后可打开 `outputs/mvp3_verification/three_pass_3c.weldproj`，按 F8 检查打底、填充、盖面共 13 段。 |
| 寻优与绕障 | 机器人示例中先将 W001 工作角改到 45°，等待碰撞结果，再按 F9。后台检查候选姿态、进退枪和完整程序，只有整机 CLEAR 才回填。F8 默认依次尝试关节直连、抬枪、双向 RRT-Connect、视线剪枝和边上短接。 |
| 传感纠偏 | 用“工作站 → 传感纠偏 (手动 / 触测 / ICP)…”。手动模式可导入导出偏置表。触测和 ICP 模式中的六个输入仅用于生成仿真测量，按“求解与预览”检查矩阵、残差和置信度，再应用并重算。可清除纠偏回到标称工程。 |
| 离线导出 | 按 F8 得到 CLEAR 后，在“文件”或“工作站”选择“导出机器人程序 (.ls / .mod / .jbi)…”，也可导出 Markdown、JSON、CSV 工艺报表。工作站、焊缝、工艺或纠偏发生变化后需重新规划。 |

### 三品牌离线后处理

三种内置后处理器共用同一份六轴采样轨迹。选择品牌后，点位模式和校准提示随之更新。输出保留单道或多道的工艺编号、焊速、起收弧、摆动和变位机轴顺序。

| 格式 | 可选点位 | 复核重点 |
| --- | --- | --- |
| FANUC LS `.ls` | XYZWPR / JOINT | 核对 UF、UT、CONFIG 圈数、GP2 与焊接计划表。 |
| ABB RAPID `.mod` | ROBTARGET / JOINTTARGET | 工具系和工件系使用标量在前的单位四元数。关节模式的非焊段使用 MoveAbsJ，弧焊段保留 ArcL 系列插补。核对估算构型、工具负载、外轴和 Arc 设备数据。 |
| Yaskawa INFORM `.jbi` | RECTAN / PULSE | 核对 BASE、RCONF、ST1 和工艺文件。脉冲默认按 1000 pulse/deg 换算，需用实机标定值替换。桌面端可设置六轴共同比例，离线 API 支持逐轴输入。 |

桌面仅允许导出当前有效的 CLEAR 结果。Python API 显式指定 `allow_unsafe=True` 时会写入 `!!! UNSAFE DRAFT !!!`。取消、缺解和过期的结果仍会被拒绝。

**纠偏约定**　世界系左乘，旋转为外旋 XYZ（Rz Ry Rx），平移 mm，角度 deg。手动表头为 `target,dx_mm,dy_mm,dz_mm,rx_deg,ry_deg,rz_deg`，可加末列 `confidence`。目标使用唯一焊缝名或全局 `*`。批量载入后每次选择一行应用，共用部件的焊缝与其关联工件整体移动。夹具与机器人基座固定。纠偏只应用于当前仿真副本，保存工程保留标称坐标，工艺报表保留实际使用的矩阵。触测按网格射线首个命中记录，遇到遮挡、脱靶、退化或有效点不足会拒绝或降低置信度。ICP 使用独立表面采样、截尾最近邻、Kabsch 正旋转与点到面精配准，对初值和几何可观性敏感。置信度是基于有效测量和拟合残差的启发式指标。

**安全边界**　所有测量与寻位均为离线仿真。仅检查离散站位，未验证连续扫掠、控制器摆动、真实传感器、工装标定及实体控制器。有限寻优不能保证全局最优。导出文件只供离线复核，禁止直接上机。

详见 [导出规则](docs/export_3a.md)、[避碰规划](docs/planning_3b.md)、[装配与多道焊](docs/cad_welds_3c.md)。

### 六轴工作站

1. 用 `--demo-robot` 或“文件 → 载入机器人工作站示例”打开 `examples/demo_mvp2_cell.weldproj` 的工作副本。示例含一条 300 mm 的 W001、六轴臂、焊枪、A1 回转台、托座和固定限位柱。基座位于 (0, −520, 0) mm，偏航 +90°。也可从普通工程通过“工作站 → 向当前工程添加 weld6_demo”装入示例臂，核实基座与 TCP 后为选中焊缝生成轨迹。
2. “生成轨迹”按工程焊缝顺序生成程序。“整机规划与扫描”（F8）后台求解。示例按 Home → Transition → Approach → Weld → Retract 执行，默认进退 30 mm，转场每步至多 5°，外轴同步插补。直连有干涉时尝试抬枪及 RRT-Connect 绕行，替代路线未通过就保留原冲突。可随时取消，未检站显示 `PE_NOT_CHECKED`。
3. 点击播放、暂停、停止、单步或循环。色带按程序段排列，可点击跳段，滑块按实际时间定位。单击诊断行查看当站关节角及红色冲突部位。无解时隐藏不可确定的机械臂和枪姿。“视图 → 显示机器人”可切换显隐。
4. 选 W001，保持行走角 0°。工作角 68° 时，A1 从 0° 调到 90° 再复位，预期为 CLEAR → 腕部自碰 → CLEAR。A1 保持 0°，把工作角改为 45°、J2 软下限调至 −45°，在第 030 站可同时看到一条限位与五条碰撞诊断。改参数后旧结果失效，程序将自动重算。
5. 保存时只写入工程、设备资产和轨迹段。外轴模拟目标、软限位、检查报告、播放游标不入包。桌面模式使用首台机器人的首份标准程序。单转台示例将声明夹持关系的夹具及其工件挂载到转台，固定限位柱留在世界系。其他挂载关系可通过 `plan_program(..., mounts=...)` 明确指定。

### 基础工件与焊缝

1. `--demo` 打开 `examples/demo_project.weldproj` 的工作副本。首次保存会询问新路径。也可从空白工程导入 `examples/t_joint_assembly.step`，点击“识别角焊缝”（F6）。有两条 300 mm 的 90° 直焊缝。再次识别会跳过同部件同端点焊缝。
2. 左键旋转，中键平移，滚轮缩放，F 复位。右上角切换拾取边或面，单击高亮。选择边后点击“从选中边创建”。面拾取用于检查面类型。焊缝与箭头在独立叠加层显示，可透视被遮挡的路径。在“视图”菜单切换焊缝或焊枪。
3. F7 检测。W001 位于挡板侧，45° 时出现 11 个干涉姿态，索引 7–17，能看到红色枪体和红色冲突段。W002 处于开放侧，31 个姿态均通过。点击碰撞诊断表格的行可查看对应枪姿。部件勾选只控制显示，隐藏的夹具仍参与检测。
4. 选中 W001，在右栏将工作角从 45° 改为 68°，行走角保持 0°。旧检测结果自动失效。再次按 F7，两条焊缝均为 CLEAR。切换端视图可检查枪体与挡板的空间关系。
5. 在左树“命名设置库”选择类别，新建或编辑设置。焊接工艺包括电压、电流、焊速、起收弧时间和摆动开关。设置改名同步到引用，删除后回退到同类默认项。选中焊缝可绑定四类设置、改名、分组、翻转及删除。Ctrl+S 保存，Ctrl+O 重新打开。检测结果为派生数据，打开后应重检。

## 工程、单位和计算范围

- 毫米、度。位姿为行主序 4×4 右手刚体矩阵，作用在列向量上。部件变换使用世界平移和 xyz 欧拉角。关联焊缝跟随部件变换，CSV 导入的焊缝使用世界坐标。工作角 45° 表示沿开口角平分线，增加角度向部件局部上方倾斜。行走角相对路径切线定义。枪长从干伸段末端起算，TCP 偏移在枪局部坐标系内应用。
- 部件属性中的“一键居中落台 (归零原点)”仅移动当前件。整体平移保留装配关系与跨件焊缝，部分移动导致相对位置改变时须重新识别相关跨件焊缝。落台只更新工程位姿，保留原始 CAD、CSV 世界坐标、夹具及机器人基座。落台会清除临时传感纠偏并使旧规划失效，请核对装夹位置、重新测量并用 F8 验证。
- 工程是 ZIP，包含 `project.json`、`welds.json`、`settings.json`、`cell.json` 与 `parts/*`。保存先校验再原子替换。读取检查封闭 JSON Schema、刚性、引用、部件哈希、路径及重复条目。总解包上限 1 GiB，每份 JSON 上限 32 MiB。错误码包括 `ERR_CORRUPT_JSON`、`ERR_INVALID_MATRIX`、`ERR_MISSING_PART`、`ERR_CORRUPT_PART` 与 `ERR_INVALID_CSV`。
- [12 列示例](examples/sample_welds.csv) 使用 UTF-8。按 Weld 名称聚合，至少两个不同点，方向归一化。空或 NaN 坡口角回退至 90°。空设置名绑定默认项，其他新名称在同类中建立。CSV 只携带表头所列字段，不保存 CAD 关联、角平分线、枪姿或设置参数。需要完整复现枪姿时请使用工程包。
- F6 平面快速识别逐个可见 STEP 文件执行，支持同一装配中的多实体和平面共享直边。以 B-Rep 直边为候选，投影到两平面交线后按有限面裁切，通过实体四象限采样排除凸棱。默认贴合容差 0.5 mm，界面可调，函数 `detect_fillets(..., angle_range=(45, 135))` 可配置角度范围。跨文件或跨部件识缝请用 Shift+F6。STL 采用三角面和网格边，支持手工创建与干涉检查。曲边手动路径使用离散折线。
- 沿路径以最多 10 mm 步长、至少 5 个姿态采样，折线角点检查入段和出段两个方向。对闭合喷嘴、鹅颈和枪体三角网格进行 R-tree 候选筛选、三角形分离轴相交和封闭网格包含检测。接触计为干涉。相邻任一采样点命中即标红对应区间。非封闭网格只能可靠检查表面相交。
- **安全范围**　基础模式仅检查焊枪。整机模式检查已采样的机器人、焊枪、工件、夹具和平台，按明确的安装或夹持对豁免接触。CLEAR 只适用于已检查的采样站。帧间插值仅用于播放，未验证连续扫掠、线缆或真实控制器安全。模型为简化包络，接触深度未计算。禁止据此直接驱动设备。

## MVP-2 工程兼容矩阵

| 读取程序 | 四文档基础包（可含工件） | 带工作站或轨迹扩展的包 |
| --- | --- | --- |
| MVP-1 | 可读 | 拒绝未知条目，报 `ERR_PACKAGE`。请升级读取程序 |
| MVP-2 | 可读，工作站与轨迹列表为空 | 可读，恢复设备、轨迹和全部资产字节 |

`project.json` 的版本仍为 `weldstudio/1`。`welds.json`、`settings.json`、`cell.json` 和声明的 `parts/*` 沿用 MVP-1。MVP-3 保留主件 `part_id`，跨件增加 `part_ids`，曲线增加局部接近向，多道焊增加 `passes` 和 `pass_index`，未用扩展时省略相应字段，`cell.json` 仅描述焊枪几何与 TCP。无设备、资产和轨迹时保存只写基础包。需保留扩展时请使用新程序，旧程序无法读取带扩展的工程。

### 数据接口

- `core/models.py` 定义工作站与唯一的 `Program` 数据模型。轨迹求解和时间轴求值在 `trajectory/` 中进行，均可脱离 Qt 调用。
- `T_world_base · T_base_robot · … · T_flange_tcp` 采用行主序 4×4 右手刚体矩阵，`T_a_b` 左乘列向量，将 b 系点映到 a 系。工程单位为 mm、deg。URDF 原文按字节保留，后续装载运动学模型时才将 m、rad 一次性转换。关节向量按基座到法兰的活动关节顺序排列，外轴按父到子排列。旋转轴限位和零位用 deg，直线轴用 mm。
- 有机器人、变位机、夹具或资产时，`robot.json` 使用 `robot-schema = weldstudio/robot/1`，包含 `robots`、`positioners`、`fixtures`、`assets` 四个数组。变位机 `parent` 省略或为空表示世界系，否则引用机器人 ID。夹具 `holds` 引用工件 ID，`envelope` 单独描述夹具本体。可用 `{"kind":"box","size_mm":[20,30,45]}`、`{"kind":"cylinder","radius_mm":7,"height_mm":8}`、`{"kind":"mesh","path":"assets/fixtures/jaw.stl"}`。
- 有轨迹时，`program.json` 使用 `program-schema = weldstudio/program/1` 和 `programs` 数组。机器人引用必须存在。段的 `phase` 可取 `home / approach / weld / retract / transition / park`。段的 `weld_id`、`process` 可省略，非空焊缝 ID 必须存在。`joint_mode` 为 `ik` 时 `joints` 为空数组，为 `explicit` 时需给出与 `home_joints` 等长的非空向量。未知版本、缺少必需字段、悬空设备或焊缝引用分别报 `ERR_SCHEMA_VERSION`、`ERR_SCHEMA`、`ERR_REFERENCE`。
- `Project.assets` 持有 ZIP 路径到原始 bytes 的映射。`Project.asset_records` 从字节生成路径、大小和 SHA-256，保存无需另传清单。资产使用 `assets/` 下的规范相对路径和正斜杠。`mesh filename` 以 `assets/` 开头时从 ZIP 根定位，否则相对 URDF 所在目录查找。禁止盘符、绝对路径、点段、外部 URI、DTD 和实体声明。XML 校验只检查包内引用，不加载网格到运动学引擎。
- 读写均限制解包总量 1 GiB、每份文档 32 MiB，拒绝重复或未声明条目。资产错误细分为 `ERR_ASSET_PATH`、`ERR_DUPLICATE_ASSET`、`ERR_MISSING_ASSET`、`ERR_ASSET_SIZE`、`ERR_ASSET_HASH`。URDF 解析或实体声明错误报 `PE_URDF_INVALID`。ZIP 资产只读入内存，校验失败保留原工程。
- `CollisionSample` 可附关节向量与多个 `Diagnostic`，`CollisionReport.code_counts` 汇总各码。无解、未收敛、取消或未检查的站位不能判为 CLEAR。诊断与碰撞报告只保留在内存中。

## 环境与复现

本机验证平台为 Windows x64、Python 3.12.16、PySide6 6.10.3、cadquery-ocp 7.9.3.1.1、PyVista 0.49.3、PyVistaQt 0.14.2、VTK 9.6.2、Trimesh 5.2.6、NumPy 2.4.6。完整清单见 [environment_weld_olp.txt](docs/environment_weld_olp.txt)。NumPy 限制在 2.5 以下以兼容此版本 VTK 的数组接口。使用本机原生 Qt 和支持 OpenGL 的图形会话。

仅在新机器、目标环境尚不存在时创建环境。第三方依赖仅取预编译包，工程以源目录可编辑安装以便访问 examples。

```powershell
Set-Location E:\Orca\WeldStudio
& E:\Anaconda\Scripts\conda.exe create --prefix E:\Anaconda\envs\weld_olp --override-channels -c conda-forge python=3.12 pip setuptools wheel -y
$py = 'E:\Anaconda\envs\weld_olp\python.exe'
& $py -m pip install --only-binary=:all: --no-build-isolation -e '.[test]'
& $py -m pip check
```

## 自检

在纯源码环境中，pytest 仅跳过依赖本地 IAII-CAS 原件的用例。目录存在时会运行完整回归，缺件或哈希不符将导致校验失败。

```powershell
Set-Location E:\Orca\WeldStudio
$py = 'E:\Anaconda\envs\weld_olp\python.exe'
& $py -m pytest -q
& $py -m pytest -q tests\test_trajectory.py tests\test_ui_mvp2.py
& $py -m pytest -q tests\test_correction_3d.py tests\test_ui_mvp3.py
& $py scripts\verify_export.py
& $py scripts\bench_planning_3b.py
& $py scripts\verify_cad_welds_3c.py
& $py scripts\verify_correction_3d.py
& $py scripts\verify_ui_mvp3.py
# 需本机离线组件，生成工作站截图、核验 JSON、工程包、程序和报表
& $py scripts\verify_m2_hecz_workstation.py
# 仅用内置示例，验证多道焊、外部点云、工作站配置和焊缝编辑
& $py scripts\verify_m3_ui_closure.py
# 回读三品牌程序和三道焊样例。本机存在 IRB 2600 时追加组件机器人验证
& $py scripts\verify_m4_postprocessors.py
& $py scripts\preflight.py
& $py scripts\verify_ui_mvp2.py
& $py scripts\bench_ik.py
& $py scripts\bench_scene_collision.py
# 按需重建独立的机器人示例包
& $py scripts\build_demo_cell.py
& $py -m pyflakes src scripts tests
& $py scripts\verify_geometry.py
& $py scripts\verify_ui.py
# 仅在需要重新生成四份内置样例时运行，会重写 examples 下的样例
& $py scripts\build_examples.py
```

Qt 测试使用真实 Qt/VTK 控件和 `WA_DontShowOnScreen`。截图脚本驱动可见主窗口、读取 Qt 实际渲染结果后自动关闭。校验输出位于 Git 忽略的 `outputs/mvp1_verification/`。

| 产物 | 内容 |
| --- | --- |
| `geometry.json` | 端点、角度误差、枪姿矩阵、干涉部位与采样索引 |
| `01_mvp1_mainwindow_autowelds.png` | T 型接头、自动识别与方向箭头 |
| `02_mvp1_collision_highlight.png` | 45° 碰撞高亮和诊断 |
| `03_mvp1_adjusted_clear.png` | 68° 避碰端视图 |

### MVP-3 验证输出

M4 在 `outputs/mvp3_verification/` 生成 `M4_*` 离线样例、`verify_m4_postprocessors.json` 及 `01_m4_multibrand_export.png`。核验包括文件反读、逐点位姿、外轴同步、脉冲量化误差与起收弧配对。文本往返精度只衡量数值表示，现场精度还取决于机型、标定和控制器。

`outputs/mvp3_verification/` 包含 3a 的程序与报表、3b 的 `bench_planning_3b.json`、3c 的 `verify_cad_welds_3c.json` 及 3d 的 `verify_correction_3d.json`。3d 验证使用 T 型件，触测使用六自由度偏移，ICP 默认 1500 个测量点、0.15 mm 高斯噪声及 10% 离群点。窗口脚本保存 1860×1220 的 `01_mvp3_pipe_plate_curved_seam.png`、`02_mvp3_angle_opt_and_rrt_clear.png`、`03_mvp3_correction_and_export.png`。

### MVP-2 本机验证

全量 pytest 共 248 项通过。以下基准的工程配置和采样密度不同，均保存在 `outputs/mvp2_verification/`。

| 阶段 | 实测与产物 |
| --- | --- |
| 运动学 | `bench_ik.json` 中代理链扰动初值收敛 200/200，全零初值 185/200。weld6_demo 热启动中位 0.957 ms、P95 1.195 ms |
| 整机扫描 | `bench_scene.json` 中固定基准 300 站含加载与索引构建共 1.975 s。接入轨迹后的复测为 1.938 s，110 个冲突站，16 棵 R-tree 复用 |
| 轨迹与界面 | `preflight.json` 中 10 mm 栅格 372/372 点有逆解，仅检查可达性。工作站示例默认整机 42 站 CLEAR，45° 时 51 站中有 12 个冲突站。原生窗口截图为 `01_mvp2_robot_cell_assembly.png`、`02_mvp2_timeline_playback.png`、`03_mvp2_pe_diagnostics.png` |

## 源码导航

| 路径 | 职责 |
| --- | --- |
| `src/weldstudio/core/` | 纯数据模型、校验与工程包 |
| `src/weldstudio/cad/` | STEP、IGES、STL 导入，面边拓扑与三角网格，HECZ / HEMZ 网格与关节链读取 |
| `src/weldstudio/welds/` | 边建缝、变换、平面内角检测与 CSV |
| `src/weldstudio/robot/` | URDF 与 HECZ / HEMZ 串联机器人装载、ikpy 逆解、独立正解、限位与奇异判据 |
| `src/weldstudio/collision/` | 焊枪包络、整机索引、站位扫描和多诊断报告 |
| `src/weldstudio/trajectory/` | 段序、多道焊展开、插补、姿态寻优、RRT-Connect 和时间轴 |
| `src/weldstudio/correction/` | 手动、触测及 ICP 纠偏和工程副本变换 |
| `src/weldstudio/export/` | 控制器无关轨迹、插件和工艺报表 |
| `src/weldstudio/app/` | Qt 界面、版本化 QThread 任务、时间轴及 VTK 增量矩阵更新 |
| `scripts/`、`examples/`、`tests/` | 示例生成、实测、原创工件和回归测试 |
