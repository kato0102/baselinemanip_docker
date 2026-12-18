# baselinemanip_docker — ROS 2 Jazzy

作業ブランチは `ros2_devel`。Ubuntu 24.04 / Python 3.12 を使用します。
ROS 1 版のイメージ `base_line_manip:irsl_one` とコンテナ `robomanip` はそのまま利用できます。
同じ作業ディレクトリを古いコンテナがマウントしている場合、ホストでの編集はそちらにも見えます。
両版を並行使用する場合は ROS 1 版を別の worktree に置いてください。

## ビルドと確認

Docker、Git、IRSL レジストリへの接続が必要です。通常起動には X11 と NVIDIA Container Toolkit を使います。

```bash
git switch ros2_devel
docker pull repo.irsl.eiiris.tut.ac.jp/irsl_system:24.04_jazzy
./build.sh
./tests/run.sh
```

- [irsl_docker_irsl_system](https://github.com/IRSL-tut/irsl_docker_irsl_system) は未取得なら build.sh が clone します。レジストリで証明書エラーが出る場合は管理者が配布する CA を Docker に設定してください。
- 検証したベースの digest は `sha256:518d3d089ebcdbbfc4d1c0c91f02b20fa3456a8d1016a5ef4aa3b16096842be8`。
- [IRSL版 RoboManipBaselines](https://github.com/IRSL-tut/RoboManipBaselines) とサブモジュールを再帰取得します。検証したコミットは `141ae7139c112ad553920a4549c4fafd8f23215a`。取得先の更新により依存解決や既存の save_interval パッチが変わり得ます。
- 標準ビルドで PyTorch 2.9.0+cu128、torchvision 0.24.0、torchcodec 0.8.0、NumPy 2.5.5 を確認しました。従来の TORCH_VERSION=2.7 / 2.8 は未検証です。
- ROS 側はシステム Python、NumPy 1.26.4、rclpy、cv_bridge、control_msgs、rosbag2_py、SQLite3/MCAP プラグイン、ros2_control、xacro を使用します。SpaceMouse は pyspacemouse 2.2.0 と hidapi を使用します。
- Iceoryx2 0.7.0 と共通ライブラリは /opt/python にインストールされます。irsl_manip_libs を変更した後は再ビルドしてください。

## 起動

```bash
# ホスト。ドメイン番号は接続先と合わせる
export ROS_DOMAIN_ID=42
./run.sh
# 別端末から同じコンテナに入る場合
./exec.sh
```

イメージは `base_line_manip:irsl_jazzy`、コンテナは `robomanip_jazzy`。
GPU、ホストネットワーク、共有メモリ 1 GiB、/userdir とキャッシュのマウントを維持しています。
GPU がない場合は `./run.sh --no-gpu` を使用できます。
ホストの ROS_DOMAIN_ID、RMW_IMPLEMENTATION、ROS_AUTOMATIC_DISCOVERY_RANGE、ROS_STATIC_PEERS は設定時に引き継ぎます。
たとえばローカル探索には `export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` を指定します。
外部ラッパーが設定する ROS_MASTER_URI 等は Jazzy では使用しません。
通常起動は特権コンテナでホストとネットワークを共有します。隔離テストには `./tests/run.sh` を使ってください。

```bash
# ROS 用シェル
cd /userdir
source project_research/rollout/setup.sh
ros2 topic list -t
ros2 topic info -v /AssembleRobot/joint_states
ros2 interface show control_msgs/msg/JointTrajectoryControllerState
```

```bash
# 学習用の別シェル
cd /userdir
source /irsl_venv/bin/activate
export PYTHONPATH=/opt/python
python -c 'import torch, numpy, iceoryx2; print(torch.__version__, numpy.__version__)'
```

## 記録・データ変換

AssembleRobot の手順は [project_research](project_research/README.md) にあります。
HSR は ROS 側で次のいずれかを実行します。

```bash
python3 python/conv_bag_to_pkl_with_joint.py recordings/episode01 episode01.pkl
python3 python/conv_bag_to_pkl_with_joint.py recordings --outdir pkls --max-skew 0.05
python3 python/convert_bag_to_pickle.py recordings/episode01 legacy.pkl
```

入力は metadata.yaml 付きの記録ディレクトリ、単体 .db3 / .mcap、またはそれらの親ディレクトリです。
分割 Bag は記録ディレクトリで渡します。ROS 1 の .bag は ROS 1 環境で変換してください。
学習用シェルで `python python/conv_pkl_to_rmb_with_joint.py pkls --outdir dataset` を実行します。
pickle は信頼できるデータのみを読み込んでください。

| 形式 | 同期基準 | 保存項目 |
|---|---|---|
| HSR 関節あり | 頭部画像 | state_pos, action_pos, state_odom, action_odom, head_image, hand_image, reward, T |
| HSR 従来形式 | 速度指令 | トピック別の (秒, 値, 添字) と T |
| AssembleRobot | ハンド画像 | state_pos, state_trq, action_pos, hand_image, reward, T |

Header の有効な時刻を優先し、ない場合とゼロ時刻は記録時刻を使用して件数を表示します。
ナノ秒単位で最近傍を選び、秒単位で保存します。関節ありの形式は既定で最大 60 Hz です。
各ストリームの末尾を越えたフレームは除外します。先頭より前は先頭に合わせます。
既定では時間差に上限がありません。異なる時計や長い欠測がある場合は `--max-skew 秒` を指定し、除外件数と最大観測差を確認してください。
必須トピック、関節、必要な effort が欠けている場合や同期結果が空の場合、変換を中止します。
記録全体をメモリに読み込むため長時間録画はメモリ使用量に注意してください。

## 推論とトピック

[標準の Jazzy JointTrajectoryController](https://control.ros.org/jazzy/doc/ros2_controllers/joint_trajectory_controller/doc/userdoc.html)
に合わせ、指令は joint_trajectory、状態は controller_state、目標と実測には reference と feedback を使用します。
HSR と AssembleRobot の固有トピックは実機未確認です。起動前に型、関節順、QoS と名前空間を照合してください。
Relay の購読は BEST_EFFORT、指令の配信は RELIABLE、既定の深さは 1 です。
ROS 側は `--ros-args -r 元名:=実際の名前 -p poll_period:=0.0004` で変更できます。
Bag 変換は `--remap 元名:=記録名` を繰り返し指定できます。controller_state がない場合は同一コントローラの state も探索します。
HSR の速度指令は Relay では Twist、Bag 読み込みでは Twist と TwistStamped を扱います。

同一コンテナで Relay、センサー受信、推論の順に確認します。各ロボットのサービス名が重なるため、同一 IPC 環境で両 Relay を同時起動しないでください。
Iceoryx2 の uint8 スライス上で np.save / np.load を使います。関節状態は float32 の 8 要素、画像は BGR uint8、腕指令は HSR が 5 要素、AssembleRobot が 7 要素です。
HSR の頭部指令は 2 要素、速度は 3 要素、グリッパは両機種とも 1 要素です。

**推論を開始すると指令が配信されます。** 以下は接続先が隔離された模擬環境であると確認してから実行してください。
HSR は `./python/RolloutBash.sh --checkpoint /userdir/robot_checkpoint/policy_last.ckpt` で Relay 準備後に ACT を起動します。
同じディレクトリに対応する model_meta_info.pkl が必要です。AssembleRobot は [個別手順](project_research/README.md) を参照してください。

## 検証範囲と既知の問題

`./tests/run.sh` はネットワークなし、実機デバイスなし、ソース読み取り専用のコンテナで実行します。
SimpleHand のモックコントローラと 7 関節の JointState、模擬 SpaceMouse、両 Relay の JointState・画像・JointTrajectory 往復、
別 Python 環境間の Iceoryx2、合成 SQLite3 / MCAP、3 形式の pickle と RMB 保存、欠測と時間差、ACT の模擬ポリシーによる推論を検査します。

- 実測 Bag、既存 pickle、学習済み重みは同梱されていません。実データでの比較は、同一収録に対応する旧出力と新出力のキー、件数、関節順、画像色、時刻差、配列値を照合してください。学習済み ACT は隔離環境で同じ観測入力に対する出力を比較してください。
- 統合テストは CPU で実行しました。検証ホストでは nvidia-smi がドライバと NVML 595.112 の不一致を報告し、GPU 指定での Docker 起動は /run/nvidia-persistenced/socket がないため失敗しました。ホストのドライバとライブラリを揃え、nvidia-smi -L と NVIDIA Container Toolkit の設定を確認した後、通常コンテナの学習用シェルで `python -c 'import torch; print(torch.cuda.is_available())'` を確認してください。フル学習、Diffusion Policy、SARNN の精度は未検証です。
- 実機ロボットへの指令送信、物理 SpaceMouse、Choreonoid GUI と Notebook の通し実行は行っていません。SimpleHand のモックは物理・画像シミュレーションを含みません。
