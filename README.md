# ZX200 Autonomy State Machine

## 概要
- opera-sim(AGX版)に実装されている,ドラグショベル(ZX200)に対して, 掘削から放土の一連動作を行うサンプルコードである.

https://github.com/user-attachments/assets/9f23cc2d-f3f2-4431-a181-689af55a93ab

*Envitonment 0f Opera-sim(AGX)*

## ビルド手順
```bash
cd ~/ros_ws/src
git clone https://github.com/Ryoya1012/ZX200_autonomy_state_machine.git
colcon build --packages-select zx200_autonomy
source install/setup.bash
ros2 run zx200_autonomy state_machine_node
```

## Unity / Opera-sim PhysX での5回積載

ZX200は地形点群から掘削位置を選び、IC120の荷台へ5回積載します。放土前に荷台位置に合わせ、放土中は旋回・ブーム・アームの指令角を固定します。バケットの角度指令は0.20秒で最大0.80 rad/sまで加速します。荷台の土量増加を確認し、5回目の戻り旋回開始時に作業完了を通知します。学習済みの軌道係数はパッケージに同梱しています。

ROS 2 JazzyのOpera-simワークスペースで、このリポジトリと [Opera-sim_hackathon-Sample](https://github.com/Ryoya1012/Opera-sim_hackathon-Sample/tree/release/bucket-only-loading) の両方を `release/bucket-only-loading` ブランチに切り替えます。Unityの初期シーンを再生し、ROS-TCP Endpointに接続した状態で、ワークスペース直下から実行します。

```bash
colcon build --symlink-install --packages-select zx200_autonomy task_manager
source install/setup.bash
ros2 launch task_manager hackathon_sample.launch.py zx200_controller:=learned_cycle
```
