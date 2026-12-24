import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from legged_gym.utils.logger import Logger


class LoggerResetTest(unittest.TestCase):
    def test_average_only_counts_episodes_since_reset(self):
        logger = Logger(dt=0.02)
        logger.log_rewards({"rew_tracking": np.array(8.0)}, 6)
        logger.log_state("velocity", 1.0)
        logger.reset()

        logger.log_rewards({"rew_tracking": np.array(2.0)}, 1)
        logger.log_rewards({"rew_tracking": np.array(5.0)}, 2)
        output = io.StringIO()
        with redirect_stdout(output):
            logger.print_rewards()

        self.assertFalse(logger.state_log)
        self.assertIn("rew_tracking: 4.0", output.getvalue())
        self.assertIn("Total number of episodes: 3", output.getvalue())
