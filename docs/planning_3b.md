# WeldStudio 3b 离线避碰规划

在仓库根目录运行 `E:\Anaconda\envs\weld_olp\python.exe scripts/bench_planning_3b.py`。脚本分别加载工作站示例的两个内存副本，按固定种子 20261223 验证姿态寻优与高挡板绕行，并将候选、诊断、路径、耗时和播放及导出验证结果写入 `outputs/mvp3_verification/bench_planning_3b.json`。

## 焊枪姿态

`trajectory.optimize.optimize_torch_angles(project, robot_model, kin, weld)` 默认评估最多 20 组角度。先考察标称角与粗网格，再在当前最佳角度附近细化。工作角范围为 25° 至 80°，行走角范围为 −25° 至 25°。可传入同一工程及挂载关系的 `static_scene` 复用索引。各候选检查从原点到退枪的全部指令站，进枪、焊接和退枪的默认间距上限为 10 mm。候选转场仅尝试直连和抬枪，以控制总预算。

排序先排除碰撞、越限、无解、未检等硬错误，然后比较跳变、缠绕与奇异告警次数。最后综合最小归一化雅可比奇异值比、最小关节限位余量、最大相邻关节变化和相对标称角偏差。有限预算内未找到可行解时，`feasible=False`，`code_counts` 给出最佳失败候选的诊断。取消时不返回建议角度。

寻优不修改工程。确认工艺允许后才将可行结果的 `work_angle_deg` 和 `travel_angle_deg` 写回焊缝，再用实际程序、变位机目标和限位执行完整 `plan_program`。可行候选可能带告警，默认导出仍要求整份轨迹为 `CLEAR` 且通过 3a 的快照和诊断校验。

## 转场与复验

`plan_program` 按直连、抬枪、双向 RRT-Connect 顺序尝试。默认 `use_rrt=True`、`rrt_max_iters=600`、`rrt_seed=20261223`。成功绕行的段索引记录在 `transitions_rrt`，从 0 计数。找不到绕行路径时保留实际冲突，取消时剩余未检站标为 `PE_NOT_CHECKED`。

`trajectory.rrt.plan_rrt_connect` 在限位内搜索，连续轴保持实际圈数。外轴沿起终点连线单调插补，可在机器人移动时暂停。算法先做视线剪枝，再尝试边上短接。路径长度为相邻机器人关节向量的欧氏距离之和，以六旋转轴的度数计，外轴行程另行同步。失败原因包括 `start_in_collision`、`goal_in_collision`、`max_iters_exceeded` 和 `cancelled`，失败结果不含可播放路径。

**验证边界**　转场默认指令步长上限为每轴 5°，直线轴按相同数值的 mm 计算。通过的转场边在原指令间还按不超过 0.5° 或 0.5 mm 采样。基准另以 0.1° 复查高挡板绕行边。采样无法排除更窄的站间干涉，有限搜索也无法证明全局最优或无解。离线结果未经控制器、真实设备或安全系统验证，禁止直接上机。
