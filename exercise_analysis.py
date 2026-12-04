"""Side-view repetition and form checks shared by the video entry points."""

from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite


@dataclass(frozen=True)
class Exercise:
    joints: tuple[str, ...]
    angle_label: str
    ready_angle: float
    target_angle: float
    setup: str


EXERCISES = {
    "Bicep Curl": Exercise(
        ("SHOULDER", "ELBOW", "WRIST", "HIP"), "Elbow", 160, 30,
        "Stand with your working arm lowered at your side.",
    ),
    "Air Squat": Exercise(
        ("SHOULDER", "HIP", "KNEE", "ANKLE", "HEEL", "FOOT_INDEX"), "Knee", 160, 100,
        "Stand tall with your feet flat before each squat.",
    ),
    "Push-up": Exercise(
        ("SHOULDER", "ELBOW", "WRIST", "HIP", "ANKLE"), "Elbow", 160, 90,
        "Start in a high plank with arms extended and knees off the floor.",
    ),
}


def angle(first, middle, last):
    """Measure a projected angle using coordinates in the same units."""
    ax, ay = first[0] - middle[0], first[1] - middle[1]
    bx, by = last[0] - middle[0], last[1] - middle[1]
    return degrees(atan2(abs(ax * by - ay * bx), ax * bx + ay * by))


@dataclass
class RepTracker:
    exercise: str
    side: str = "Right"
    curl_top: float = 30
    curl_extension: float = 160
    arm_tolerance: float = 20
    reps: int = 0
    clean_reps: int = 0
    short_reps: int = 0
    ready: bool = False
    moving: bool = False
    reached_target: bool = False
    fault: bool = False
    baseline: float = 0
    fault_frames: int = 0
    message: str = "Get into the start position"

    def update(self, landmarks, pose_landmark, width, height):
        """Consume one frame and return its measured joint angle, when visible."""
        spec = EXERCISES[self.exercise]
        points = {}
        if landmarks is not None:
            for name in spec.joints:
                point = landmarks[pose_landmark[f"{self.side.upper()}_{name}"].value]
                if (point.visibility < 0.6 or not isfinite(point.visibility)
                        or not (0 <= point.x <= 1 and 0 <= point.y <= 1)):
                    break
                points[name] = (point.x * width, point.y * height)

        if len(points) != len(spec.joints):
            self.ready = self.moving = self.reached_target = self.fault = False
            self.fault_frames = 0
            self.message = "Tracking lost - show your near side"
            return None

        shoulder, hip = points["SHOULDER"], points["HIP"]
        if self.exercise == "Air Squat":
            knee, ankle = points["KNEE"], points["ANKLE"]
            joint = angle(hip, knee, ankle)
            upright = angle(shoulder, hip, knee)
            at_start = joint >= spec.ready_angle and upright >= 155
            at_target = joint <= spec.target_angle and hip[1] >= knee[1]
            foot_length = hypot(*(a - b for a, b in zip(points["HEEL"], points["FOOT_INDEX"])))
            metric = (points["FOOT_INDEX"][1] - points["HEEL"][1]) / max(foot_length, 1)
            cue = "Keep your heel down" if metric - self.baseline > 0.18 else ""
            moved = joint < 145
        else:
            elbow, wrist = points["ELBOW"], points["WRIST"]
            joint = angle(shoulder, elbow, wrist)
            if self.exercise == "Bicep Curl":
                metric = angle(hip, shoulder, elbow)
                at_start = joint >= self.curl_extension
                at_target = joint <= self.curl_top
                cue = "Keep your upper arm still" if abs(metric - self.baseline) > self.arm_tolerance else ""
                moved = joint < self.curl_extension - 15
            else:
                metric = 0
                at_start = joint >= spec.ready_angle
                at_target = joint <= spec.target_angle
                alignment = angle(shoulder, hip, points["ANKLE"])
                cue = "Keep shoulders, hips and ankles aligned" if alignment < 160 else ""
                moved = joint < 145

        self.advance(at_start, at_target, moved, metric, cue)
        return joint

    def advance(self, at_start, at_target, moved, metric, cue):
        if not self.ready:
            if at_start:
                self.ready = True
                self.baseline = metric
                self.message = "Ready"
            else:
                self.message = "Get into the start position"
            return

        if self.moving or moved:
            self.moving = True
            self.reached_target |= at_target
            self.fault_frames = self.fault_frames + 1 if cue else 0
            if self.fault_frames >= 3:
                self.fault = True
            self.message = cue if self.fault_frames >= 3 else "Rep in progress"

            if at_start:
                if self.reached_target:
                    self.reps += 1
                    self.clean_reps += int(not self.fault)
                    self.message = "Rep with form flag" if self.fault else "Rep passed form check"
                else:
                    self.short_reps += 1
                    self.message = (
                        "Partial rep - curl farther" if self.exercise == "Bicep Curl"
                        else "Partial rep - lower farther"
                    )
                self.moving = self.reached_target = self.fault = False
                self.fault_frames = 0
        if at_start:
            self.baseline = metric
