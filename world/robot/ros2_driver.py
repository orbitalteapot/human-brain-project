"""A ROS 2 driver skeleton: the bridge on a humanoid that speaks ROS 2.

**A skeleton, untested on hardware.** No humanoid of the kind the owner chose (Tesla
Optimus) offers outside control today (``docs/robot.md``, "What is known"); humanoids
that do (Unitree G1/H1 through ``unitree_ros2``, AgiBot X2 through AimDK) each name
their topics and skills their own way. This driver is written against the interfaces a
typical ROS 2 humanoid stack exposes — nav2 for walking, ``control_msgs`` for the head
and the hand, the common sensor messages — with every name in its configuration, and
with one generic door for the skills ROS 2 has no standard for (grasp an object, open a
door, sit): a configured action server per skill. ``REQUIREMENTS`` lists what a
manufacturer's interface must provide; ``docs/robot.md`` has it as a table.

It imports ROS 2 only when it is built: this module loads anywhere, and ``Ros2Driver``
says plainly what is missing where ``rclpy`` is not installed.

Configuration (``ros2.example.toml``, ``[driver.options]``): ``namespace``, ``topics``
(overrides of ``TOPICS``), ``actions`` (overrides of ``ACTIONS``), ``skills`` (the
manufacturer's skill actions: ``{grasp = {name = "/skills/grasp", type =
"vendor_msgs/action/Grasp", goal = {object_id = "{native}", max_effort = "{force}"},
success = "success", message = "message"}}``), ``head_joints``, ``map_frame``,
``base_frame``, ``people_kinds``, ``estop_wait``, ``estop_timeout``.

**The emergency stop fails safe.** The ``estop`` topic must be published at least every
``estop_timeout`` seconds (``ESTOP_TIMEOUT``, 1 s; e-stop state is usually published at
10 Hz or more). Before its first message, and whenever its newest message is older than
that, the e-stop reads *pressed*: a silent topic is an e-stop nobody can see, and the
safety layer stops and latches the body until a person resets it. ``connect`` waits up to
``estop_wait`` seconds (``ESTOP_WAIT``, 5 s) for the first message; the robot role
(``world/robot/serve.py``) refuses to serve a body whose e-stop it still cannot read then
(``estop_known``).

**A walk holds for its own time.** A walk's velocity is published once and kept by the
robot's controller; the driver itself publishes a zero velocity when the walk's ``ttl``
(0.5 s from the bridge) has passed without a newer command for the base (``_lapse``), so
the body does not rely on the safety layer's heartbeat watchdog alone to stop walking.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ..api import Heard
from .driver import (SKILLS, AudioChunk, CameraFrame, Contact, Detection, Person, Pose, RobotDriver, Sensing,
                     Skill, SkillResult)

#: What a manufacturer's ROS 2 interface must provide for this driver: (what, interface,
#: message or action type, why the bridge or the safety layer needs it).
REQUIREMENTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("hardware emergency stop state", "topic estop", "std_msgs/msg/Bool",
     "published at least once a second; silent or stale reads as pressed; the robot must ALSO cut "
     "motion itself"),
    ("deadman on the brain's heartbeat", "topic brain/heartbeat (published here)", "std_msgs/msg/Header",
     "the robot stops by itself if it is silent longer than the deadline in frame_id"),
    ("velocity command with a timeout", "topic cmd_vel", "geometry_msgs/msg/Twist",
     "the brain's locomotion; the robot must stop if no new command within ~0.5 s"),
    ("speed limit", "topic speed_limit", "nav2_msgs/msg/SpeedLimit",
     "the safety layer's limit for every navigation skill"),
    ("walk to a pose", "action navigate_to_pose", "nav2_msgs/action/NavigateToPose", "walk_to"),
    ("turn in place", "action spin", "nav2_msgs/action/Spin", "turn"),
    ("point the head", "action head_controller/point_head", "control_msgs/action/PointHead", "look_at"),
    ("open/close the hand with a force limit", "action gripper_controller/gripper_cmd",
     "control_msgs/action/GripperCommand", "grasp, release (max_effort is the grip limit)"),
    ("object-level skills", "one action per skill (configured)", "the manufacturer's",
     "reach, grasp, place, open, close, sit, stand, rest, gesture"),
    ("localisation in the home's map", "tf map -> base_link", "tf2", "pose, keep-out zones, the boundary"),
    ("odometry", "topic odom", "nav_msgs/msg/Odometry", "measured speed (the overspeed check)"),
    ("colour camera", "topic camera/color/image_raw + camera_info", "sensor_msgs/msg/Image, CameraInfo",
     "sight, the detector"),
    ("depth aligned to colour", "topic camera/aligned_depth_to_color/image_raw", "sensor_msgs/msg/Image",
     "distances of what is seen"),
    ("people all round", "topic people", "geometry_msgs/msg/PoseArray (base frame)",
     "slowing and stopping near people outside the camera's view"),
    ("microphones", "topic audio/in (PCM16) or speech/text", "audio_common_msgs/msg/AudioData, std_msgs/msg/String",
     "hearing"),
    ("speaker", "topic say", "std_msgs/msg/String", "speech (text to speech on the robot)"),
    ("touch and bumps", "topics contacts/*", "geometry_msgs/msg/WrenchStamped (frame_id = the link)",
     "contact force limits"),
    ("wrist force/torque", "topic wrist_ft", "geometry_msgs/msg/WrenchStamped", "grip force, carried weight"),
    ("head joint angles", "topic joint_states", "sensor_msgs/msg/JointState", "where the camera looks"),
    ("battery", "topic battery_state", "sensor_msgs/msg/BatteryState", "energy, charging"),
    ("temperatures and faults", "topic diagnostics", "diagnostic_msgs/msg/DiagnosticArray",
     "motor heat, faults (level ERROR)"),
    ("posture", "topic posture", "std_msgs/msg/String (standing|sitting|resting|fallen)", "the body felt"),
    ("resume button", "topic resume", "std_msgs/msg/Bool", "a person resets a latched emergency stop"),
)

TOPICS: Dict[str, str] = {
    "cmd_vel": "cmd_vel", "speed_limit": "speed_limit", "heartbeat": "brain/heartbeat", "estop": "estop",
    "resume": "resume", "odom": "odom", "color": "camera/color/image_raw",
    "camera_info": "camera/color/camera_info", "depth": "camera/aligned_depth_to_color/image_raw",
    "people": "people", "audio": "audio/in", "speech": "speech/text", "say": "say",
    "wrist": "wrist_ft", "joints": "joint_states", "battery": "battery_state",
    "diagnostics": "diagnostics", "posture": "posture", "detections": "",
}
ACTIONS: Dict[str, str] = {
    "navigate": "navigate_to_pose", "spin": "spin", "point_head": "head_controller/point_head",
    "gripper": "gripper_controller/gripper_cmd",
}
CONTACT_TOPICS = ("contacts/torso", "contacts/left_hand", "contacts/right_hand", "contacts/bumper")
#: Seconds ``connect`` waits for the e-stop topic's first message, and the most its newest
#: message may be old before the e-stop reads pressed (see the module).
ESTOP_WAIT = 5.0
ESTOP_TIMEOUT = 1.0


def available() -> bool:
    """Whether ROS 2's Python client (``rclpy``) is installed here."""
    import importlib.util

    return importlib.util.find_spec("rclpy") is not None


class Ros2Driver(RobotDriver):
    """A humanoid over ROS 2 (see the module's notes; built only where ROS 2 is)."""

    name = "ros2"
    simulated = False

    def __init__(self, namespace: str = "", topics: Optional[Dict[str, str]] = None,
                 actions: Optional[Dict[str, str]] = None, skills: Optional[Dict[str, Dict[str, Any]]] = None,
                 head_joints: Tuple[str, str] = ("head_yaw", "head_pitch"), map_frame: str = "map",
                 base_frame: str = "base_link", contact_topics: Tuple[str, ...] = CONTACT_TOPICS,
                 approach: float = 0.7, eye_height: float = 1.6, gripper_open: float = 0.08,
                 estop_wait: float = ESTOP_WAIT, estop_timeout: float = ESTOP_TIMEOUT,
                 clock=time.monotonic):
        if not available():
            raise RuntimeError(
                "ROS 2 is not available here (no rclpy). Run on the robot's ROS 2 computer or "
                "a machine on its network with ROS 2 (Humble or Jazzy) sourced and nav2_msgs, "
                "control_msgs, vision_msgs, audio_common_msgs and tf2_ros installed; "
                "docs/robot.md lists what the robot must provide.")
        self.namespace = namespace
        self.topics = {**TOPICS, **(topics or {})}
        self.actions = {**ACTIONS, **(actions or {})}
        self.skill_actions = dict(skills or {})
        self.head_joints = tuple(head_joints)
        self.map_frame, self.base_frame = map_frame, base_frame
        self.contact_topics = tuple(contact_topics)
        self.approach, self.eye_height, self.gripper_open = float(approach), float(eye_height), float(gripper_open)
        builtin = {"walk", "walk_to", "turn", "look_at", "say", "stop", "grasp", "release"}
        self.capabilities = tuple(s for s in SKILLS if s in builtin or s in self.skill_actions)
        self._lock = threading.RLock()
        self._latest: Dict[str, Any] = {}
        self._arrived: Dict[str, float] = {}                        # topic key -> when its newest came
        self.estop_wait, self.estop_timeout = float(estop_wait), float(estop_timeout)
        self.clock = clock
        self._base = 0                                              # commands to the base so far
        self._words: List[Heard] = []
        self._pcm = bytearray()
        self._goals: Dict[str, Tuple[Skill, Any, float]] = {}      # skill id -> (skill, goal handle, started)
        self._channel: Dict[str, str] = {}                          # channel -> skill id
        self._waiting: Dict[str, Any] = {}                          # skill id -> result future
        self._results: List[SkillResult] = []
        self._limits = (0.6, 0.8, 0.5, 20.0)
        self.node = None

    # -------------------------------------------------------------- lifecycle
    def connect(self, name: str = "robot") -> None:
        """Start the ROS 2 node: publishers for velocity, the speed limit, the heartbeat and speech; a
        subscription per configured sensor topic keeping its newest message; action clients for
        navigation, the head, the gripper and each configured skill; and a thread spinning them. A
        missing action server is warned about, not fatal: its skill fails when asked. ``name`` is not
        used (the node is ``hbp_robot_bridge``)."""
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        import tf2_ros
        from control_msgs.action import GripperCommand, PointHead
        from diagnostic_msgs.msg import DiagnosticArray
        from geometry_msgs.msg import PoseArray, Twist, WrenchStamped
        from nav2_msgs.action import NavigateToPose, Spin
        from nav2_msgs.msg import SpeedLimit
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import BatteryState, CameraInfo, Image, JointState
        from std_msgs.msg import Bool, Header, String

        if not rclpy.ok():
            rclpy.init()
        node = Node("hbp_robot_bridge", namespace=self.namespace)
        self.node = node
        topic = self.topics
        self._pub = {"cmd_vel": node.create_publisher(Twist, topic["cmd_vel"], 10),
                     "speed_limit": node.create_publisher(SpeedLimit, topic["speed_limit"], 10),
                     "heartbeat": node.create_publisher(Header, topic["heartbeat"], 10),
                     "say": node.create_publisher(String, topic["say"], 10)}
        self._types = {"Twist": Twist, "SpeedLimit": SpeedLimit, "Header": Header, "String": String}

        def keep(key):
            return lambda message: self._store(key, message)

        sensor = qos_profile_sensor_data
        for key, kind, qos in (("odom", Odometry, sensor), ("color", Image, sensor),
                               ("camera_info", CameraInfo, sensor), ("depth", Image, sensor),
                               ("people", PoseArray, 10), ("wrist", WrenchStamped, sensor),
                               ("joints", JointState, sensor), ("battery", BatteryState, 10),
                               ("diagnostics", DiagnosticArray, 10), ("posture", String, 10),
                               ("estop", Bool, 10), ("resume", Bool, 10)):
            if topic.get(key):
                node.create_subscription(kind, topic[key], keep(key), qos)
        for name_ in self.contact_topics:
            node.create_subscription(WrenchStamped, name_, keep(f"contact:{name_}"), sensor)
        if topic.get("speech"):
            node.create_subscription(String, topic["speech"], self._heard_text, 10)
        if topic.get("audio"):
            try:
                from audio_common_msgs.msg import AudioData

                node.create_subscription(AudioData, topic["audio"], self._heard_audio, sensor)
            except ImportError:
                node.get_logger().warn("audio_common_msgs is not installed: no raw sound")
        if topic.get("detections"):
            from vision_msgs.msg import Detection3DArray

            node.create_subscription(Detection3DArray, topic["detections"], keep("detections"), sensor)
        self._clients = {"navigate": ActionClient(node, NavigateToPose, self.actions["navigate"]),
                         "spin": ActionClient(node, Spin, self.actions["spin"]),
                         "point_head": ActionClient(node, PointHead, self.actions["point_head"]),
                         "gripper": ActionClient(node, GripperCommand, self.actions["gripper"])}
        self._action_types = {"navigate": NavigateToPose, "spin": Spin, "point_head": PointHead,
                              "gripper": GripperCommand}
        for skill, spec in self.skill_actions.items():
            from rosidl_runtime_py.utilities import get_action

            kind = get_action(spec["type"])
            self._clients[f"skill:{skill}"] = ActionClient(node, kind, spec["name"])
            self._action_types[f"skill:{skill}"] = kind
        self._tf = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf, node)
        self._executor = MultiThreadedExecutor()
        self._executor.add_node(node)
        self._spin = threading.Thread(target=self._executor.spin, name="ros2-driver", daemon=True)
        self._spin.start()
        for key, client in self._clients.items():
            if not client.wait_for_server(timeout_sec=5.0):
                node.get_logger().warn(f"no action server for {key}: that skill will fail")
        if not self.wait_for_estop():
            node.get_logger().error(f"no message on the e-stop topic {topic.get('estop')!r} within "
                                    f"{self.estop_wait:g} s: the e-stop reads pressed until one comes")

    def _store(self, key: str, message: Any) -> None:
        """Keep ``message`` as the newest of ``key``'s topic, and when it came."""
        with self._lock:
            self._latest[key] = message
            self._arrived[key] = self.clock()

    def wait_for_estop(self, timeout: Optional[float] = None) -> bool:
        """Wait up to ``timeout`` seconds (default ``estop_wait``) for the e-stop to be read;
        whether it is (``estop_known``)."""
        deadline = time.monotonic() + (self.estop_wait if timeout is None else float(timeout))
        while not self.estop_known():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def disconnect(self) -> None:
        """Stop the body, then shut the node down."""
        self.stop("disconnecting")
        if self.node is not None:
            self._executor.shutdown()
            self.node.destroy_node()
            self.node = None

    # -------------------------------------------------------------- senses
    def _heard_text(self, message) -> None:
        # The robot's own recogniser's words (speech/text): someone's voice, how sure unknown.
        with self._lock:
            self._words.append(Heard(speaker="", text=str(message.data), source="speech"))

    def _heard_audio(self, message) -> None:
        with self._lock:
            self._pcm.extend(bytes(message.data))

    def estop_known(self) -> bool:
        """Whether the e-stop is read now: its topic has a message no older than
        ``estop_timeout`` seconds."""
        with self._lock:
            at = self._arrived.get("estop")
            return self._latest.get("estop") is not None and at is not None and \
                self.clock() - at <= self.estop_timeout

    def estop(self) -> bool:
        """Whether the e-stop is pressed: what its topic last said, or pressed when it cannot be
        read (no message yet, or none for ``estop_timeout`` seconds: see the module)."""
        if not self.estop_known():
            return True
        with self._lock:
            return bool(self._latest["estop"].data)

    def sense(self) -> Sensing:
        """The newest message of each topic as one ``Sensing``: the pose from tf, the velocity from
        odometry, the head's joint angles, posture, the camera, the words and raw sound since the last
        call, people all round, the robot's own detections, contact forces, the wrist's load, battery,
        faults and temperatures (diagnostics), and the e-stop and resume buttons."""
        with self._lock:
            latest = dict(self._latest)
            words, self._words = self._words, []
            pcm, self._pcm = bytes(self._pcm), bytearray()
        sensing = Sensing(stamp=time.monotonic(), pose=self._pose())
        odom = latest.get("odom")
        if odom is not None:
            twist = odom.twist.twist
            sensing.velocity = (twist.linear.x, twist.linear.y, twist.angular.z)
        joints = latest.get("joints")
        if joints is not None:
            angles = dict(zip(joints.name, joints.position))
            sensing.head = (float(angles.get(self.head_joints[0], 0.0)), float(angles.get(self.head_joints[1], 0.0)))
        posture = latest.get("posture")
        if posture is not None:
            sensing.posture = str(posture.data) or "standing"
        sensing.camera = self._camera(latest, sensing.head)
        sensing.audio = AudioChunk(pcm=pcm or None, words=words)
        people = latest.get("people")
        if people is not None:
            sensing.people = [Person(math.atan2(p.position.y, p.position.x), math.hypot(p.position.x, p.position.y))
                              for p in people.poses]
        sensing.detections = self._detections(latest.get("detections"))
        contacts = []
        for name_ in self.contact_topics:
            wrench = latest.get(f"contact:{name_}")
            if wrench is not None:
                f = wrench.wrench.force
                contacts.append(Contact(wrench.header.frame_id or name_.split("/")[-1],
                                        math.sqrt(f.x * f.x + f.y * f.y + f.z * f.z)))
        sensing.contacts = contacts
        wrist = latest.get("wrist")
        if wrist is not None:
            # A load pulls the wrist down (-z): newtons over g are kilograms; past 50 g it holds something.
            sensing.payload = max(-wrist.wrench.force.z / 9.81, 0.0)
            sensing.holding = "held" if sensing.payload > 0.05 else None
        battery = latest.get("battery")
        if battery is not None:
            sensing.battery = float(battery.percentage)
            sensing.charging = int(battery.power_supply_status) == 1     # POWER_SUPPLY_STATUS_CHARGING
        diagnostics = latest.get("diagnostics")
        if diagnostics is not None:
            for status in diagnostics.status:
                level = status.level
                level = level[0] if isinstance(level, (bytes, bytearray)) else int(level)
                if level >= 2:                                       # DiagnosticStatus.ERROR
                    sensing.faults.append(status.name)
                for pair in status.values:
                    if "temperature" in pair.key.lower():
                        try:
                            sensing.temperatures[f"{status.name}:{pair.key}"] = float(pair.value)
                        except ValueError:
                            pass
        sensing.estop = self.estop()
        resume = latest.get("resume")
        sensing.reset = bool(resume.data) if resume is not None else False
        return sensing

    def _pose(self) -> Pose:
        try:
            from rclpy.time import Time

            t = self._tf.lookup_transform(self.map_frame, self.base_frame, Time())
            q = t.transform.rotation
            heading = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))   # yaw
            return Pose(t.transform.translation.x, t.transform.translation.y, heading)
        except Exception:  # noqa: BLE001 — not localised yet: the safety layer's area rules see (0, 0)
            return Pose()

    def _camera(self, latest: Dict[str, Any], head: Tuple[float, float]) -> Optional[CameraFrame]:
        """The newest colour image (``rgb8`` or ``bgr8``; another encoding gives no colour) and aligned
        depth (``16UC1`` millimetres or ``32FC1`` metres) as a ``CameraFrame``, its field of view from
        the camera's intrinsics when known; None before the first image."""
        image, info = latest.get("color"), latest.get("camera_info")
        if image is None:
            return None
        hfov = vfov = math.radians(69.0)          # until camera_info: a common RGB-D camera's width
        if info is not None and info.k[0] > 0:
            # k is the intrinsic matrix row by row: k[0] = fx, k[4] = fy (pixels).
            hfov = 2.0 * math.atan(info.width / (2.0 * info.k[0]))
            vfov = 2.0 * math.atan(info.height / (2.0 * info.k[4]))
        color = bytes(image.data) if image.encoding == "rgb8" else None
        if image.encoding == "bgr8":
            import numpy as np

            color = np.frombuffer(bytes(image.data), dtype=np.uint8).reshape(image.height, image.width, 3)[..., ::-1].tobytes()
        depth = None
        raw = latest.get("depth")
        if raw is not None:
            import numpy as np

            if raw.encoding == "16UC1":
                depth = np.frombuffer(bytes(raw.data), dtype=np.uint16).reshape(raw.height, raw.width) / 1000.0
            elif raw.encoding == "32FC1":
                depth = np.frombuffer(bytes(raw.data), dtype=np.float32).reshape(raw.height, raw.width)
        return CameraFrame(color=color, width=image.width, height=image.height, depth=depth, hfov=hfov, vfov=vfov,
                           head=head, stamp=time.monotonic())

    def _detections(self, message) -> Optional[List[Detection]]:
        """The robot's own detector's ``Detection3DArray`` as ``Detection``\\ s: each one's best
        hypothesis, placed by its box's centre in the camera's optical frame (x right, y down, z ahead);
        None when the robot runs no detector."""
        if message is None:
            return None
        out = []
        for detection in message.detections:
            if not detection.results:
                continue
            best = max(detection.results, key=lambda r: r.hypothesis.score)
            p = detection.bbox.center.position                       # camera optical frame
            distance = math.sqrt(p.x * p.x + p.y * p.y + p.z * p.z)
            out.append(Detection(kind=best.hypothesis.class_id, confidence=float(best.hypothesis.score),
                                 # bearing positive left, elevation positive up: against x and y
                                 bearing=math.atan2(-p.x, p.z), elevation=math.atan2(-p.y, math.hypot(p.x, p.z)),
                                 distance=distance, track=detection.id or None))
        return out

    # -------------------------------------------------------------- commands
    def limit(self, speed: float, turn: float, acceleration: float, grip: float) -> None:
        """Keep the limits for the skills' goals and send the speed limit to the navigation stack (in
        m/s, not a percentage)."""
        self._limits = (float(speed), float(turn), float(acceleration), float(grip))
        if self.node is not None:
            message = self._types["SpeedLimit"]()
            message.percentage = False
            message.speed_limit = float(speed)
            self._pub["speed_limit"].publish(message)

    def heartbeat(self, deadline: float) -> None:
        """Publish the heartbeat for the robot's own deadman, the deadline in its ``frame_id``
        (``deadline=0.600``)."""
        if self.node is None:
            return
        message = self._types["Header"]()
        message.stamp = self.node.get_clock().now().to_msg()
        message.frame_id = f"deadline={float(deadline):.3f}"
        self._pub["heartbeat"].publish(message)

    def start(self, skill: Skill) -> None:
        """Begin a skill: a stop stops everything; a walk is published as a velocity; words go to the
        speaker and succeed at once; any other replaces the skill on its channel and goes to its action
        server as a goal (and fails at once when no goal can be built for it)."""
        if skill.name == "stop":
            self.stop("asked to stop")
            return
        if skill.name == "walk":
            self._walk(skill)
            return
        if skill.channel == "base":
            with self._lock:
                self._base += 1                                     # a newer command: no walk lapses into it
        if skill.name == "say":
            message = self._types["String"]()
            message.data = skill.text
            self._pub["say"].publish(message)
            self._results.append(SkillResult(skill.id, skill.name, "succeeded"))
            return
        self.cancel(skill.channel, "replaced")
        try:
            key, goal = self._goal(skill)
        except (LookupError, ValueError) as error:
            self._results.append(SkillResult(skill.id, skill.name, "failed", str(error), _tid(skill)))
            return
        future = self._clients[key].send_goal_async(goal)
        with self._lock:
            self._goals[skill.id] = (skill, future, time.monotonic())
            self._channel[skill.channel] = skill.id

    def _walk(self, skill: Skill) -> None:
        """Publish a walk's velocity, and a zero velocity when its ``ttl`` has passed without a
        newer command for the base."""
        with self._lock:
            self._base += 1
            ident = self._base
        self._twist(*skill.velocity)
        if any(skill.velocity):
            timer = threading.Timer(max(float(skill.ttl), 0.0), self._lapse, args=(ident,))
            timer.daemon = True
            timer.start()

    def _lapse(self, ident: int) -> None:
        """A walk's time is up: stop it, unless a newer command for the base came since."""
        with self._lock:
            latest = self._base == ident
        if latest and self.node is not None:                        # not after the node is gone
            self._twist(0.0, 0.0, 0.0)

    def _goal(self, skill: Skill):
        """The action client's key and the goal for ``skill``: a configured skill action, its goal
        fields filled from the configuration's templates (``{native}``, ``{kind}``, ``{force}``,
        ``{text}``, ``{speed}``); else navigation for ``walk_to`` (stopping ``approach`` metres short of
        a thing), a spin for ``turn``, the head for ``look_at`` (a point 2 m away along a head angle)
        and the gripper for ``grasp`` and ``release``. Raises ``LookupError`` for a skill no server does
        or a target with no known place."""
        if f"skill:{skill.name}" in self._clients:
            spec = self.skill_actions[skill.name]
            goal = self._action_types[f"skill:{skill.name}"].Goal()
            values = {"native": (skill.target.native or skill.target.id) if skill.target else "",
                      "kind": skill.target.kind if skill.target else "", "force": skill.force,
                      "text": skill.text, "speed": skill.speed * self._limits[0]}
            for field_name, template in spec.get("goal", {}).items():
                value = template.format(**values) if isinstance(template, str) else template
                current = getattr(goal, field_name)
                setattr(goal, field_name, type(current)(value) if not isinstance(current, str) else str(value))
            if skill.target is not None and skill.target.position is not None and hasattr(goal, "target_pose"):
                goal.target_pose = self._stamped(skill.target.position)
            return f"skill:{skill.name}", goal
        if skill.name == "walk_to":
            goal = self._action_types["navigate"].Goal()
            if skill.pose is not None:
                goal.pose = self._stamped((skill.pose.x, skill.pose.y, 0.0), skill.pose.heading)
            elif skill.target is not None and skill.target.position is not None:
                here = self._pose()
                tx, ty = skill.target.position[:2]
                d = math.hypot(tx - here.x, ty - here.y)
                k = max(d - self.approach, 0.0) / d if d > 1e-6 else 0.0
                goal.pose = self._stamped((here.x + (tx - here.x) * k, here.y + (ty - here.y) * k, 0.0),
                                          math.atan2(ty - here.y, tx - here.x))
            else:
                raise LookupError("you do not know where that is")
            return "navigate", goal
        if skill.name == "turn":
            goal = self._action_types["spin"].Goal()
            goal.target_yaw = float(skill.angle)
            return "spin", goal
        if skill.name == "look_at":
            goal = self._action_types["point_head"].Goal()
            if skill.target is not None and skill.target.position is not None:
                point = skill.target.position
                goal.target.header.frame_id = self.map_frame
            else:
                yaw, pitch = skill.head or (0.0, 0.0)
                point = (2.0 * math.cos(yaw) * math.cos(pitch), 2.0 * math.sin(yaw) * math.cos(pitch),
                         self.eye_height + 2.0 * math.sin(pitch))
                goal.target.header.frame_id = self.base_frame
            goal.target.point.x, goal.target.point.y, goal.target.point.z = (float(v) for v in point)
            goal.max_velocity = 1.5
            return "point_head", goal
        if skill.name in ("grasp", "release"):
            goal = self._action_types["gripper"].Goal()
            goal.command.position = 0.0 if skill.name == "grasp" else self.gripper_open
            goal.command.max_effort = float(min(skill.force or self._limits[3], self._limits[3]))
            return "gripper", goal
        raise LookupError(f"this robot has no {skill.name} skill configured")

    def _stamped(self, position, heading: float = 0.0):
        from geometry_msgs.msg import PoseStamped

        pose = PoseStamped()
        pose.header.frame_id = self.map_frame
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = float(position[0]), float(position[1])
        pose.pose.position.z = float(position[2]) if len(position) > 2 else 0.0
        # A rotation by ``heading`` about z, as a quaternion.
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(heading / 2.0), math.cos(heading / 2.0)
        return pose

    def _twist(self, vx: float, vy: float, wz: float) -> None:
        message = self._types["Twist"]()
        message.linear.x, message.linear.y, message.angular.z = float(vx), float(vy), float(wz)
        self._pub["cmd_vel"].publish(message)

    def poll(self) -> List[SkillResult]:
        """Skills that ended since the last call: goals the robot refused, and those whose result came
        back, judged by ``_judge``."""
        with self._lock:
            for ident, (skill, future, started) in list(self._goals.items()):
                handle = future.result() if future.done() else None
                if handle is None:
                    continue
                if not getattr(handle, "accepted", True):
                    self._finish(ident, "refused", "the robot refused it")
                    continue
                waiting = self._waiting.get(ident)
                if waiting is None:
                    self._waiting[ident] = waiting = handle.get_result_async()
                if waiting.done():
                    response = waiting.result()
                    ok, why = self._judge(skill, response)
                    self._finish(ident, "succeeded" if ok else "failed", why,
                                 seconds=time.monotonic() - started)
            out, self._results = self._results, []
        return out

    def _judge(self, skill: Skill, response) -> Tuple[bool, str]:
        from action_msgs.msg import GoalStatus

        if response.status != GoalStatus.STATUS_SUCCEEDED:
            return False, {GoalStatus.STATUS_ABORTED: "it did not work",
                           GoalStatus.STATUS_CANCELED: "it was stopped"}.get(response.status, "it did not work")
        spec = self.skill_actions.get(skill.name)
        if spec and spec.get("success"):
            ok = bool(getattr(response.result, spec["success"], True))
            return ok, "" if ok else str(getattr(response.result, spec.get("message", ""), "") or "it did not work")
        return True, ""

    def _finish(self, ident: str, status: str, reason: str = "", seconds: float = 0.0) -> None:
        skill, _, _ = self._goals.pop(ident)
        self._waiting.pop(ident, None)
        if self._channel.get(skill.channel) == ident:
            del self._channel[skill.channel]
        self._results.append(SkillResult(ident, skill.name, status, reason, _tid(skill), seconds))

    def cancel(self, channel: str, reason: str = "") -> None:
        """Cancel the goals on ``channel`` (``all``: every one), each ending ``cancelled``; stopping the
        base also sends a zero velocity."""
        with self._lock:
            idents = [i for c, i in self._channel.items() if channel in (c, "all")]
            for ident in idents:
                skill, future, started = self._goals.get(ident, (None, None, 0.0))
                if future is not None and future.done() and future.result() is not None:
                    future.result().cancel_goal_async()
                if ident in self._goals:
                    self._finish(ident, "cancelled", reason, time.monotonic() - started)
        if channel in ("base", "all") and self.node is not None:
            self._twist(0.0, 0.0, 0.0)

    def stop(self, reason: str = "") -> None:
        """Send a zero velocity and cancel every goal."""
        if self.node is not None:
            self._twist(0.0, 0.0, 0.0)
        self.cancel("all", reason or "stopped")


def _tid(skill: Skill) -> Optional[str]:
    return skill.target.id if skill.target is not None else None
