"""Five-pass controller using a policy fitted to run_plan and move demonstrations."""
from importlib.resources import files
import json

import numpy as np
import rclpy

from .live_arm import LiveArm


class LearnedArm(LiveArm):
    def __init__(self):
        model = json.loads(files(__package__).joinpath('demonstrations.json').read_text())
        super().__init__(decision_source='Demonstration policy (move)')
        self.fractions = model

    def request_pass_moves(self):
        self.pass_truck = tuple(self.truck)
        self.pass_moves = {}
        start = np.asarray(self.measured)
        for stage in self.plan:
            end = np.asarray(stage.angles)
            fraction = np.asarray(self.fractions[stage.name])
            self.pass_moves[stage.name] = (start + fraction*(end-start)).tolist()
            start = end


def main(args=None):
    rclpy.init(args=args)
    node = LearnedArm()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
