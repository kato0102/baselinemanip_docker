# AssembleRobot / ROS 2 Jazzy

[ビルド、起動、ROS用・学習用シェルの準備](../README.md)を済ませてください。以下の作業ディレクトリは /userdir です。

## 記録と学習

ROS 側で実際の配信トピックと型を確認し、記録します。既定は MCAP です。SQLite3 は `BAG_STORAGE=sqlite3` を先頭に付けます。

```bash
ros2 topic list -t
./project_research/teleop/baseline_bag.sh -o recordings/episode01
# Ctrl+C で停止した後
ros2 bag info recordings/episode01
python3 project_research/train/conv_bag_to_pkl.py recordings --outdir pkls --max-skew 0.05
```

対象は /AssembleRobot の Camera0/color/image_raw、joint_states、trajectory_controller/controller_state、gripper_controller/controller_state です。
関節順は JOINT0〜JOINT6、GRIPPER。位置、effort、目標位置、RGB 画像、報酬、時刻を保存します。
旧データとの互換性のため、state_trq は従来通り RMB の MEASURED_JOINT_VEL キーに入ります。値の意味はトルクです。

学習側で実行します。

```bash
python project_research/train/conv_pkl_to_rmb.py pkls --outdir dataset
cd /RoboManipBaselines
python bin/Train.py Act --dataset_dir /userdir/dataset \
  --checkpoint_dir /userdir/robot_checkpoint --state_keys measured_joint_pos \
  --action_keys command_joint_pos --camera_names hand --skip 2 \
  --chunk_size 50 --num_epochs 20000 --save_interval 400
```

## 推論

指令が配信されるため、実機から隔離した環境で使用してください。
同じコンテナの別シェルで、Relay の準備とセンサー入力を確認してから ACT を起動します。

```bash
# ROS 側
./project_research/rollout/run_relay.sh
# 学習側
./project_research/rollout/run_policy.sh --checkpoint /userdir/robot_checkpoint/policy_last.ckpt
```

## SimpleHand のモック

ROS 側で `ros2 launch /userdir/project_research/teleop/robot/run_sim_robot.launch.py` を実行します。
別シェルで `ros2 control list_controllers -c /divided_robot/controller_manager` と
`ros2 topic echo /divided_robot/joint_states --once` を確認できます。

SimpleHand は /divided_robot の LINK_0〜LINK_6 を持つ 7 関節モデルです。8 関節の AssembleRobot とは別に使用します。
Jazzy 同梱の setup_cnoid.py は rospy を参照するため、モックには ros2_control の GenericSystem を使います。
旧 run_sim_robot.launch と world.yaml は ROS 1 時代の参考資料です。URDF の /tmp にある外部メッシュは同梱されていません。
RobotInterface2 の topic 経路には未実装箇所があるため、robot_interface.yaml は FollowJointTrajectory の arm、gripper と combined の default を使います。
Notebook は robot ディレクトリを作業場所とし、実機に接続せずにセルごとに確認してください。動作指令を含むため一括実行は避けてください。
