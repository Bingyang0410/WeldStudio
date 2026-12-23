# WeldStudio 3c 装配识缝与多道焊

在仓库根目录使用 `E:\Anaconda\envs\weld_olp\python.exe scripts/verify_cad_welds_3c.py` 复验。脚本将精度和姿态数据写入 `outputs/mvp3_verification/verify_cad_welds_3c.json`，同时生成两个装配工程、三道焊示例工程、FANUC 列表和三种报表。重建两份新增 STEP 示例可运行 `scripts/build_mvp3_examples.py`。

## 装配与焊缝

```python
from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_assembly
from weldstudio.core.models import Project
from weldstudio.welds.detector import detect_assembly_seams

parts, geometry, tree = import_assembly(EXAMPLES / "pipe_plate_assembly.step")
welds = detect_assembly_seams(parts, geometry, sample_step_mm=5.)
project = Project("管板", parts, welds)
```

- XCAF 返回的树按实例组织，路径为名称元组。同名兄弟在路径内加编号。节点矩阵为世界位姿，使用 mm 和 4×4 行主序。工程包保存叶组件的独立局部 STEP、名称、世界矩阵与焊缝引用。原始父组层次由导入时返回的树提供，重开工程时部件列表为平级。
- 旧版 `detect_fillets` 保留平面快速路径。高级单文件入口为 `detect_curved_seams(geometry, part)`。跨件求交使用实体面和部件世界变换。交线按弧长采样，局部切向依曲线方向取两外法向的叉积，开角取两外法向夹角的补角，接近向取外法向和的单位向量。闭环首尾各保留一个同位姿点。
- 识缝面向闭合 STEP 实体。对曲面采用局部实体分类、圆柱内壁排除与沿接近向的射线检查。只要某个内部采样点不满足条件，就剔除该交线片段。间隙补偿限于可沿支承平面法向平移闭合的间隙。外侧可见性只用于候选筛选，仍须做整机规划。
- `welds.creator.move_part` 会随动单件焊缝，跨件焊缝若发生相对移动则标为 `needs_recompute`，禁止继续规划。批量变换可在修改前保存 `{part.id: part.matrix}`，修改后调用一次 `affected_welds(project, previous_matrices)`。共同刚体运动会同步更新焊缝，相对运动须重新识缝。多件分属不同变位机时，规划会核验各件实际转位是否相同。

## 多道焊与导出

将 `PassSpec` 元组赋给绑定的 `WeldProcess.passes`。每道依次执行转场、进枪、焊接和退枪。段的 `pass_index` 从 0 开始。原始焊缝与工艺不被求解器修改。传入未标道次的旧标准程序时，求解器会在副本上展开，保存时可用 `solved.program` 替换工程中的原程序。

横向正方向为切向叉乘局部接近向，高度沿投影到切向法平面的接近向。先计算几何偏移，再应用工作角和行走角增量。道次焊速优先于程序默认速度。电压、电流、摆动开关未指定时继承所绑定的工艺。角度越界、非有限数、悬空部件或道次索引均会被拒绝。旧项目的空扩展字段省略，新曲线的逐点接近向和多道参数需使用新版读取。

**仅供离线验证。** FANUC 分道输出起收弧和计划号，电压、电流和摆幅作为计划核对信息。仿真检查的是离散中心轨迹，未模拟控制器摆动扫掠、熔敷堆积或热变形，未经现场验证禁止直接上机。
