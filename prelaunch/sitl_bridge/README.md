# ArduPilot SITL 与 MuJoCo 联调

本目录只放 ArduPilot SITL 与 Windows MuJoCo 之间的联调代码。临时
MAVLink 上位机位于同级的 ../ground_station/，负责起飞、解锁和接近目标。

## 文件职责

| 文件 | 作用 |
| --- | --- |
| run_sitl.py | Windows 入口，启动 MuJoCo、WSL 转发器和联调循环 |
| json_bridge.py | 解码 SITL PWM，推进 MuJoCo，并编码 IMU、姿态、位置和速度 |
| wsl_relay.py | 在 WSL 中启动 ArduCopter，转发物理 JSON 和 MAVLink 数据 |
| xh1_sitl.parm | XH1 当前 SITL 参数 |
| ../ground_station/approach.py | 临时 MAVLink 地面站逻辑 |

## 启动

在工程根目录的 PowerShell 中运行：

    $Python = 'D:\Miniconda\Miniconda_install\envs\mujoco\python.exe'
    & $Python -B -m prelaunch.sitl_bridge.run_sitl

默认参数使用 WSL Ubuntu、/home/user/src/Drone 和
/home/user/venvs/xh1-sitl/bin/arducopter。需要更换时：

    & $Python -B -m prelaunch.sitl_bridge.run_sitl `
      --distro Ubuntu `
      --ardupilot-dir /home/user/src/Drone `
      --sitl-binary /home/user/venvs/xh1-sitl/bin/arducopter

联调当前在 MuJoCo 首次检测到装甲板接触时结束，并打印
ARMOR_CONTACT。恢复模式、机库指令和训练适配器属于后续工作。

## 数据流

    临时上位机 -- MAVLink --> ArduPilot SITL
    ArduPilot SITL -- PWM --> wsl_relay.py -- JSON --> Windows
    Windows -- 四路电机输入 --> MuJoCo
    MuJoCo -- IMU、姿态、位置、速度 --> Windows -- JSON --> ArduPilot SITL

