# WeldStudio 串联臂运动学

本模块只负责装载、位姿、求解与诊断。内置 `weld6_demo` 是原创仿真模型，尺寸和限位仅用于工程验收，不能作为实体设备参数。

## 快速使用

```python
from weldstudio.robot.examples import demo_chain
from weldstudio.robot.kinematics import fk, link_transforms, solve_ik
from weldstudio.robot.limits import check_limits, check_singularity

kin = demo_chain()
q = [15, -55, 90, 20, -40, 15]
target = fk(kin, q)
target[1, 3] += 10
result = solve_ik(kin, target, prev_q=q)
if result.solution is not None:
    solved = result.solution.q_deg
    frames = link_transforms(kin, solved)
    print(solved, check_limits(kin, solved), check_singularity(kin, solved))
print(result.diagnostics)
```

## 装载与坐标

- `demo_assets()` 返回 `RobotModel` 与 `dict[str, bytes]`，可加入 `Project.robots` 和 `Project.assets`。资产目录的 `robot.json` 仅描述演示型号，工程包根目录的同名清单由工程保存器生成。
- 对完整工程先用 `load_project` 核对清单和哈希，再调用 `load_urdf(project.robots[0], project.assets)`。也支持直接传入打开的 `ZipFile` 作为字节源，此入口校验 ZIP 路径、重复、解包大小和 URDF 安全性，不代替工程清单校验。
- 单链从 `base_link` 到 `tool_flange`，支持 fixed、revolute、continuous、prismatic。关节向量按链顺序排列，省略固定轴。旋转轴用 deg，移动轴用 mm。URDF 内部 m/rad，工程数据为 mm/deg，ikpy 适配器单独使用求解器的 SI 单位。模型和网格数据不随求解改变。
- `link_transforms` 产出每个连杆相对于基座的位姿，包括基座单位阵。每个 `kin.collision_meshes[name]` 是连杆局部网格元组，已应用碰撞几何的局部 origin 和尺度。支持 box、sphere、cylinder 及内嵌 STL、OBJ、PLY。没有 collision 的连杆返回空元组。使用副本施加 `T_world_base @ frames[name]`，不要重复应用局部偏移。此阶段未实现整机场景检测。
- `world_tcp` 返回 `T_world_base @ fk(kin,q) @ T_flange_tcp`。IK 接受基座系的法兰位姿，世界 TCP 目标应先左乘基座变换的逆、右乘法兰到 TCP 变换的逆。位姿为行主序 4×4 右手刚体矩阵，作用于列向量。

## 求解与失败语义

`ik_all` 每个初值返回一个已审计候选，包含失败项。仅使用 `.converged` 为真的解。独立 FK 复验限位、位置 ≤ 0.1 mm、SO(3) 夹角 ≤ 0.001 rad。多初值可能得到相同的解。

`ik_best` 成功返回候选，失败返回 None。需要原因时使用 `solve_ik` 取得完整回执。默认首站 4 个初值，传入 `prev_q` 时优先尝试上一站。失败或出现大于 30° 的跳变后扩展初值，再按残差、与上一站的距离和限位裕度选解。若全部失败，默认以双倍预算重试。传入 `retry=False` 可关闭预算加倍。

- `PE_IK_NO_CONVERGE` 表示本次数值尝试未收敛。
- `PE_IK_UNREACHABLE` 的 `outside_envelope` 表示目标超出保守球界。此时距离为球界给出的下界，残差在参考位形处计算。`search_exhausted` 表示多初值加倍预算后仍未求得合格解，距离为最佳尝试的估计值，不能据此证明几何不可达。
- `check_wrap` 默认使用连续展开的原始轴值。若输入来自按 360° 回绕的编码器，且采样间实际转动小于 180°，可传 `wrapped=True`。越限、跳变、缠绕和奇异均可单独检查。
- `geometric_jacobian` 以基座系表示，旋转轴按每 rad 的速度列计算，直线轴按每 mm 计算。`check_singularity` 将平移块按特征长度归一化，报告最小奇异值及左右奇异向量。肩、肘、腕分类针对示例臂的几何结构，其他轴型的分类属于启发式提示。

## 在仓库根目录复验

```powershell
$py = 'E:\Anaconda\envs\weld_olp\python.exe'
& $py -m pytest -q tests/test_kinematics.py
& $py scripts/bench_ik.py
# 如需另外生成一套示例文件用于比对
& $py scripts/build_robot_assets.py --output-dir outputs/mvp2_verification/regen
```

基准写入 `outputs/mvp2_verification/bench_ik.json`。单初值使用上一站解。五初值为上一站解和四个预设初值，逐站都运行五次。每种场景 300 站，沿基座 Y 轴平移 120 mm，姿态固定。计入求解、独立 FK 复验和选解，排除装载、碰撞与界面耗时。
