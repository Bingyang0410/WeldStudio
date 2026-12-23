# WeldStudio · MVP-1

Windows 桌面焊接离线编程原型。可导入 STEP 装配或 STL、创建和编辑焊缝、管理四类命名设置、检查简化焊枪与工件的干涉，并将原始 CAD 与设置一起保存为 `.weldproj`。代码、参数化示例、图标与测试数据均为独立实现。功能规格参考 [归档文档](docs/research/01-verbotics-weld-functional-analysis.md)。

## 运行与演示

本机已在独立 Conda 环境中以可编辑方式安装。下列命令在 PowerShell 运行，无需激活其他环境。

```powershell
Set-Location E:\Orca\WeldStudio
$py = 'E:\Anaconda\envs\weld_olp\python.exe'
& $py -m weldstudio --demo
# 启动空白工程
& $py -m weldstudio
```

1. `--demo` 打开 `examples/demo_project.weldproj` 的工作副本。首次保存会询问新路径。也可从空白工程导入 `examples/t_joint_assembly.step`，点击“识别角焊缝”（F6）。有两条 300 mm 的 90° 直焊缝。再次识别会跳过同部件同端点焊缝。
2. 左键旋转，中键平移，滚轮缩放，F 复位。右上角切换拾取边或面，单击高亮。选择边后点击“从选中边创建”。面拾取用于检查面类型。焊缝与箭头在独立叠加层显示，可透视被遮挡的路径。在“视图”菜单切换焊缝或焊枪。
3. F7 检测。W001 位于挡板侧，45° 时出现 11 个干涉姿态，索引 7–17，能看到红色枪体和红色冲突段。W002 处于开放侧，31 个姿态均通过。点击碰撞诊断表格的行可查看对应枪姿。部件勾选只控制显示，隐藏的夹具仍参与检测。
4. 选中 W001，在右栏将工作角从 45° 改为 68°，行走角保持 0°。旧检测结果自动失效。再次按 F7，两条焊缝均为 CLEAR。切换端视图可检查枪体与挡板的空间关系。
5. 在左树“命名设置库”选择类别，新建或编辑设置。焊接工艺包括电压、电流、焊速、起收弧时间和摆动开关。设置改名同步到引用，删除后回退到同类默认项。选中焊缝可绑定四类设置、改名、分组、翻转及删除。Ctrl+S 保存，Ctrl+O 重新打开。检测结果为派生数据，打开后应重检。

## 工程、单位和计算范围

- 毫米、度。位姿为行主序 4×4 右手刚体矩阵，作用在列向量上。部件变换使用世界平移和 xyz 欧拉角。关联焊缝跟随部件变换，CSV 导入的焊缝使用世界坐标。工作角 45° 表示沿开口角平分线，增加角度向部件局部上方倾斜。行走角相对路径切线定义。枪长从干伸段末端起算，TCP 偏移在枪局部坐标系内应用。
- 工程是 ZIP，包含 `project.json`、`welds.json`、`settings.json`、`cell.json` 与 `parts/*`。保存先校验再原子替换。读取检查封闭 JSON Schema、刚性、引用、部件哈希、路径及重复条目。总解包上限 1 GiB，每份 JSON 上限 32 MiB。错误码包括 `ERR_CORRUPT_JSON`、`ERR_INVALID_MATRIX`、`ERR_MISSING_PART`、`ERR_CORRUPT_PART` 与 `ERR_INVALID_CSV`。
- [12 列示例](examples/sample_welds.csv) 使用 UTF-8。按 Weld 名称聚合，至少两个不同点，方向归一化。空或 NaN 坡口角回退至 90°。空设置名绑定默认项，其他新名称在同类中建立。CSV 只携带表头所列字段，不保存 CAD 关联、角平分线、枪姿或设置参数。需要完整复现枪姿时请使用工程包。
- 自动识别逐个可见 STEP 文件执行，支持同一装配中的多实体和平面共享直边。以 B-Rep 直边为候选，投影到两平面交线后按有限面裁切，通过实体四象限采样排除凸棱。默认贴合容差 0.5 mm，界面可调，函数 `detect_fillets(..., angle_range=(45, 135))` 可配置角度范围。分开导入的不同文件需先在 CAD 中组成装配才会跨部件找缝。STL 采用三角面和网格边，支持手工创建与干涉检查。曲边手动路径使用离散折线。
- 沿路径以最多 10 mm 步长、至少 5 个姿态采样，折线角点检查入段和出段两个方向。对闭合喷嘴、鹅颈和枪体三角网格进行 R-tree 候选筛选、三角形分离轴相交和封闭网格包含检测。接触计为干涉。相邻任一采样点命中即标红对应区间。非封闭网格只能可靠检查表面相交。
- **安全范围**　CLEAR 仅表示已采样枪姿未检出干涉。细小障碍可能落在采样间隙。未覆盖连续扫掠、整机运动学、机器人连杆、线缆、进退枪或控制器安全验证。禁止据此直接驱动设备。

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

```powershell
Set-Location E:\Orca\WeldStudio
$py = 'E:\Anaconda\envs\weld_olp\python.exe'
& $py -m pytest -q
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

## 源码导航

| 路径 | 职责 |
| --- | --- |
| `src/weldstudio/core/` | 纯数据模型、校验与工程包 |
| `src/weldstudio/cad/` | STEP/STP 读入、面边拓扑与三角网格、STL |
| `src/weldstudio/welds/` | 边建缝、变换、平面内角检测与 CSV |
| `src/weldstudio/collision/` | 枪体包络、位姿、采样和干涉报告 |
| `src/weldstudio/app/` | 主窗口、属性、原创图标及 VTK 拾取与高亮 |
| `scripts/`、`examples/`、`tests/` | 示例生成、实测、原创工件和回归测试 |
