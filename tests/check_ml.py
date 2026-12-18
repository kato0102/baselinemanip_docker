"""Machine-learning half of the isolated integration test."""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from irsl_manip_libs.irsl_iceoryx2 import recvNumpy, sendNumpy

assert importlib.util.find_spec('rclpy') is None
if sys.argv[1].isdigit():
    sub = recvNumpy('ice_joint_states')
    camera = recvNumpy('ice_hand_image')
    pub = sendNumpy('ice_arm_cmd_out')
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        ary = sub.getLastAry()
        frame = camera.getLastAry()
        if ary is not None and frame is not None:
            assert frame.shape == (40, 60, 3) and frame.dtype == np.uint8
            np.testing.assert_equal(frame[0, 0], [3, 2, 1])
            np.testing.assert_equal(ary, np.arange(8))
            assert ary.dtype == np.float32
            for _ in range(5):
                pub.sendAry(ary[:int(sys.argv[1])].astype(np.float64))
                time.sleep(.05)
            sys.exit(0)
        time.sleep(.02)
    raise TimeoutError('No Iceoryx2 sample')

import torch
import torchcodec
from torchvision.transforms import v2
from project_research.rollout.Act.rollout_Act import InteractiveRollout
from project_research.train import lib_pkl_to_rmb as arm
from python import conv_pkl_to_rmb_with_joint as hsr, convert_pickle_to_rmb as old

print('ML', torch.__version__, torchcodec.__version__, np.__version__)
tmp = Path(sys.argv[1])
for name, converter in [('mcap_arm', arm), ('sqlite3_hsr', hsr), ('legacy', old)]:
    output = str(tmp / (name + '.rmb'))
    args = [] if converter == arm else [converter.data_names]
    converter.convert_pickle_to_rmb(str(tmp / (name + '.pkl')), output, *args)
    assert Path(output).exists()
runner = InteractiveRollout.__new__(InteractiveRollout)
runner.camera_names = ['hand']
runner.device = 'cpu'
runner.image_transforms = v2.ToDtype(torch.float32, scale=True)
runner.set_input(np.zeros(8), np.zeros((1, 48, 64, 3)))
assert runner.get_images().shape == (1, 1, 3, 48, 64)
from types import SimpleNamespace
runner.args = SimpleNamespace(no_temp_ensem=True)
runner.action_dim = 8
runner.reset_variables()
runner.model_meta_info = {key: {'mean': np.zeros(8), 'std': np.ones(8)}
                          for key in ('state', 'action')}
runner.policy = lambda state, images: (state + 1).unsqueeze(1)
runner.infer_policy()
np.testing.assert_equal(runner.policy_action, np.ones(8))
