"""The robot bridge: the brain in a real (or simulated) humanoid body.

``RobotWorld`` (``bridge.py``) is a ``world.api.WorldClient`` over a ``RobotDriver``
(``driver.py``): the simulated body over the reference world (``sim_driver.py``), a
ROS 2 humanoid (``ros2_driver.py``), or a manufacturer's own interface behind a driver
written for it. Between the bridge and the driver sits the hard safety layer
(``safety.py``, with the owner's limits in ``safety.toml``), which the being cannot
change. ``sim2real.py`` compares the simulated body with recordings of a real one.

    python live_in_world.py --world robot:world/robot/sim.toml ...

See ``docs/robot.md``.
"""

from .bridge import RobotWorld, TraceWriter
from .computer import DeskComputer
from .driver import (SKILLS, AudioChunk, CameraFrame, Contact, Detection, Person, Pose, RobotDriver,
                     Sensing, Skill, SkillResult, Target)
from .perception import Detector, Perception, StandInDetector, Tracker, load_detector
from .safety import SafetyConfig, SafetyLayer

__all__ = ["RobotWorld", "TraceWriter", "DeskComputer", "SKILLS", "AudioChunk", "CameraFrame", "Contact", "Detection",
           "Person", "Pose", "RobotDriver", "Sensing", "Skill", "SkillResult", "Target", "Detector",
           "Perception", "StandInDetector", "Tracker", "load_detector", "SafetyConfig", "SafetyLayer"]
