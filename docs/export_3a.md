# WeldStudio 3a 离线导出

运行 `E:\Anaconda\envs\weld_olp\python.exe -m weldstudio --demo-robot`，按 F8。整机扫描显示 CLEAR 后，在“文件”或“工作站”菜单选择导出机器人程序或工艺报表。选择 FANUC、ABB 或 Yaskawa 后再选点位模式。保存完成后，操作日志显示路径、点数和需核对的事项。

**所有输出仅供离线审查，严禁直接上机。** 检测只覆盖离散采样位姿。没有通过厂商编译器、真实控制器或安全系统验证。文件中的操作数不能替代现场标定、工艺评定和独立的设备安全验证。

## 接口和安全条件

- `build_ir(project, solved, ...)` 生成控制器无关的 `TrajectoryIR`。点号从 1 开始，程序段索引从 0 开始。每个焊接段按首、末点标注起弧和收弧。单点段使用 `start_end`。多次执行同一条焊缝时，每个焊接段单独配对。
- `export_program("fanuc_ls", project, solved, pose_mode="cartesian")` 返回 `ExportResult`。使用 `.content` 二进制写入，避免系统再次转换 CRLF。另一个点位模式为 `joint`。报表接口是 `export_report(project, solved, ir, fmt="json")`，可省略 `ir`。
- 未规划、扫描已取消、无关节解、输入几何或程序失效、检测记录与位姿不一致时，导出报 `ERR_EXPORT_UNSAFE`。默认还拒绝所有非 CLEAR 结果。仅 Python 接口允许显式传入 `allow_unsafe=True` 检查有完整关节解的仿真草稿，该选项始终设置不安全标志。桌面端不提供此豁免。
- 通过 `register_plugin` 注册类或实例。启动时仅加载内置后处理器。安装的 Python 入口点可能执行任意插件代码。限在可信环境中调用 `discover_plugins(trusted={"受信任的入口点名"})`，组名为 `weldstudio.postprocessors`。返回值提供加载错误，重复标识不会替换原插件。

## 坐标与控制器约定

- 世界、基座、法兰、TCP 变换均为 4×4 右手刚体矩阵，左乘列向量。传入的 `user_frame_matrix` 为用户系到世界系的变换，默认单位阵。输出 TCP 矩阵为 `inv(T_world_user) @ T_world_tcp`。UF/UT 编号默认均为 1，仅选择寄存器，不能自动标定对应设备。
- XYZ 单位 mm。WPR 单位度，外旋 XYZ 等价于内旋 ZYX，转动矩阵为 `Rz(R) @ Ry(P) @ Rx(W)`。俯仰角为 ±90° 时令 R 为 0，W 保存合成转角。逐点重建矩阵并检查最大元素误差不超过 1e-6。
- FANUC 列表将程序名规范化为大写 ASCII，首字符为字母，最多 8 个字符。文件名可与内部程序名不同。可传 `timestamp` 指定 ISO 时间或 Python datetime，默认固定为 2000-01-01，便于复现。长度和内存字段预留为 0，LINE_COUNT 按实际指令行计数。
- 六个旋转轴映射至 GP1。外轴按工程变位机及轴顺序映射至 GP2，回转轴使用 deg，直线轴使用 mm。笛卡尔模式采用 N U T 构型假设，按 J1、J4、J6 估算圈数。真实机型的构型、圈数、坐标、运动组和控制器选件均需单独核验。
- 关节运动比例 `joint_speed_pct` 默认 20%，独立于仿真角速度。直线段沿用求解程序的 mm/s。电压、电流以注释列出，焊接及摆动计划号按工艺首次出现顺序从 1 分配。列表不会写入控制器焊接计划表。报表时长仅累计求解时间轴，不含控制器加减速和附加等待。
- 三品牌均为 `is_complete=True`，表示已实现约定的离线文本段。使用对应控制器的编译器、安全系统和实际工装独立验证之前，严禁直接上机。

### ABB RAPID

`export_program("abb_rapid", project, solved, uframe_num=1, utool_num=1)` 生成最多 32 字符的模块名。编号范围为 1–99，避免覆盖系统的 tool0 和 wobj0。tooldata 采用法兰到 TCP 的变换，wobjdata 的用户系来自 `user_frame_matrix`，对象系为单位阵。四元数顺序为 [w,x,y,z]，w 非负。外轴以度或毫米填入最多 6 个 extjoint 槽，其余为 9E9。cf1、cf4、cf6 为对应关节角除 90° 向下取整，cfX 暂取 0。

默认 `cartesian` 使用 MoveAbsJ 转场、MoveL 进退枪。选择 `pose_mode="joint"` 后，所有点均有 jointtarget，非焊段采用 MoveAbsJ。两种模式的焊段都用 robtarget 和 ArcLStart / ArcL / ArcLEnd。起弧延时作为 WaitTime 注释供核对，收弧后输出 WaitTime。单点段在同一目标配对起收弧，需另行核对控制器对零长度段的支持。

工程没有实测负载和焊机配置。列表采用名义负载 0.001 kg、九字段弧焊设备记录和 2 mm 摆动节距。电压、电流按计划号列在注释中。请逐项核对 RobotWare 版本、Arc 选件、seamdata、welddata、weavedata 及焊机计划表，尤其要检查起弧时序和实际摆幅。

### Yaskawa INFORM

`export_program("yaskawa_inform", project, solved)` 生成最多 8 字符的作业名。请避免同一前缀截断后重名。默认 RECTAN 的前六列为用户系下的 XYZ 和外旋 XYZ 角，输出 BASE 标记，需确认用户系与控制器 BASE 一致。RCONF 默认全零，须按机型和姿态复核。外轴以工程顺序另列为 ST1 的 EC 点，保持度或毫米，运动行用 +MOVJ 同步。

选择 `pose_mode="pulse"` 后，机器人各轴按 `round(角度 × pulses_per_deg)` 写入 32 位整数。`pulses_per_deg` 默认 1000.0，可传正有限数或六元组。此比例仅用于六个机器人轴。请独立核对减速比、正负方向、零点、外轴单位及 ASF、AEF 和 WEV 文件。控制器计划表不随作业下发。

## 复现

在仓库根目录运行以下命令。样例脚本从独立六轴示例包重新求解，输出 3 份程序和 3 份 UTF-8 报表到 `outputs/mvp3_verification/`。CSV 每个程序段占一行，焊接工艺列仅在 weld 行填充，可能触发表格公式的文本前加单引号。

```powershell
$py = 'E:\Anaconda\envs\weld_olp\python.exe'
& $py -m pytest -q tests/test_export.py tests/test_m4_postprocessors.py
& $py scripts/verify_export.py
& $py scripts/verify_m4_postprocessors.py
```
