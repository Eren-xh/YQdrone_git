# XH1 碰撞恢复仿真工程

本工程包含 XH1 四旋翼的 MuJoCo 物理模型、ArduPilot SITL 联调链路、
浏览器调试回放工具，以及后续强化学习训练所需的基础环境。当前工程已
清理旧的 PPO 训练入口和旧策略产物。现有任务环境保留，后续可以重新设计
观测、动作、奖励和训练流程。

## 目录结构

    drone_xh1/
    ├── drone_model/
    │   ├── drone0.xml                 MuJoCo 机体、碰撞体、装甲板和传感器
    │   └── meshes/                    机体 STL 网格
    ├── envs/
    │   └── xh1_aviary.py              MuJoCo + Gymnasium 基础环境
    ├── physics/
    │   ├── xh1_propulsion.py          电机滞后、推力和反扭矩
    │   └── xh1_aerodynamics.py        叶片阻力、地效和风力接口
    ├── tasks/
    │   └── impact_recovery.py         现有碰撞恢复任务环境，后续可重写
    ├── prelaunch/
    │   ├── ground_station/
    │   │   └── approach.py            临时 MAVLink 上位机
    │   └── sitl_bridge/
    │       ├── run_sitl.py            Windows 联调入口
    │       ├── json_bridge.py         PWM 与 MuJoCo 状态桥接
    │       ├── wsl_relay.py           WSL 内 SITL 转发器
    │       ├── xh1_sitl.parm          SITL 参数
    │       └── README.md              联调说明
    ├── debug_dashboard.py             浏览器调试和 JSONL 回放服务器
    ├── web/
    │   ├── dashboard.html             调试页面
    │   └── mixer_explainer.html       混控原理页面
    ├── tests/                         物理、坐标和桥接回归测试
    ├── Machine_related/               URDF、CAD 导出文件和 ROS 资料
    └── runs/                          联调、调试和分析记录

目录职责按数据流划分。临时上位机只负责 MAVLink 任务指令，
sitl_bridge 只负责 SITL 与 MuJoCo 的数据交换，物理和环境代码位于
根目录下的 envs、physics 和 tasks。

## Windows 环境

当前机器使用 Python 3.10、MuJoCo 3.3.4、Gymnasium 1.1.1、
NumPy 2.2.6 和 pymavlink 2.4.50。进入工程根目录后：

    $Project = 'C:\Users\lenovo\Desktop\bisai\rm\drone\mujoco\drone_xh1'
    $Python = 'D:\Miniconda\Miniconda_install\envs\mujoco\python.exe'
    Set-Location $Project

其他机器可创建 Python 3.10 环境并安装：

    python -m pip install mujoco==3.3.4 gymnasium==1.1.1 numpy pymavlink==2.4.50

## MuJoCo 基础模型

drone_model/drone0.xml 是当前实际加载的模型。它包含一个浮动基座、
四个刚性电机组件、IMU、地面和装甲板碰撞体。当前标称整机质量为
0.200 kg。机体坐标采用 FRD，X 向前、Y 向右、Z 向下，世界坐标 Z 向上。

XH1Aviary 使用 1000 Hz 物理频率和 200 Hz 控制频率。基础环境的四路
动作表示按电机顺序排列的推力比例，取值范围为 [0, 1]。环境每个控制步会
推进多个 MuJoCo 物理子步，并返回传感器快照、接触信息、电机转速和推力。

当前推进参数仍是工程初值：

| 参数 | 当前值 |
| --- | ---: |
| 质量 | 0.200 kg |
| 最大转速 | 57,500 rpm |
| 推力系数 kf | 2.674e-8 N/(rad/s)^2 |
| 反扭矩系数 km | 6.794e-11 N·m/(rad/s)^2 |
| 电机时间常数 | 25 ms |

这些参数需要用台架的 RPM、推力、扭矩和阶跃响应数据重新标定。

## ArduPilot SITL 联调

启动方式和文件职责见 prelaunch/sitl_bridge/README.md。

    & $Python -B -m prelaunch.sitl_bridge.run_sitl

当前链路是：

    approach.py
        ↓ MAVLink 起飞、解锁、GUIDED 位置目标
    ArduPilot SITL
        ↓ 四路 PWM
    json_bridge.py / wsl_relay.py
        ↓
    MuJoCo 物理、推进、气动、接触和模拟传感器

联调当前在首次装甲板接触时停止。RFLEX 模式、机库推理输入、
机库恢复动作和控制权交接尚未接入本工程的训练入口。

## 浏览器调试和回放

debug_dashboard.py 保留本地 HTTP 调试页面、逐帧 JSONL 记录和离线回放
功能。它不启动训练，也不负责控制飞控。已有历史记录可以这样回放：

    & $Python -B debug_dashboard.py --replay runs/debug/<session>/telemetry.jsonl

页面还保留混控讲解入口。直接打开 web/mixer_explainer.html 可以离线查看。

## 测试

在工程根目录运行：

    & $Python -B -m unittest discover -s tests -v

测试覆盖 MuJoCo 模型坐标和速度、推进与气动接口、PWM 通道顺序、
JSON 状态轴向、重复帧和调试日志回放。

## 训练规划状态

旧的 train_ppo.py、evaluate_ppo.py、旧 PPO ZIP、VecNormalize 文件和
对应评估 JSON 已删除。现有 tasks/impact_recovery.py 暂时保留，后续可以
在确认以下接口后重新规划训练入口：

1. 策略实际接收哪些飞控或 MuJoCo 观测；
2. 策略输出哪一级控制指令；
3. FlightControl 如何把动作交给 SITL 或 RFLEX；
4. 奖励、恢复成功判据和超时规则；
5. 单个策略步对应多少 SITL 帧和 MuJoCo 物理步；
6. 训练、评估和机库部署使用什么网络结构。

重新设计训练代码时，浏览器调试工具可以继续作为逐步观测、动作、
实际执行结果和接触事件的记录工具。

## 常见问题

**XML 找不到网格。** 从工程根目录启动，确保 drone_model/meshes/
下的五个 STL 文件存在。

**SITL 没有输出 PWM。** 检查 WSL 发行版、ArduPilot 二进制路径和
prelaunch/sitl_bridge/xh1_sitl.parm。

**没有装甲板接触。** 检查初始位置、装甲板位置、碰撞 geom 名称以及
contype 和 conaffinity。

**浏览器回放打不开。** 确认 JSONL 以 session 记录开头，并从工程根目录
启动 debug_dashboard.py。
