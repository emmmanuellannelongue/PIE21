"""
Autonomous Car Algorithm — Refactored
Course: Voitures Autonomes

Architecture: explicit finite state machine (FSM) so every run_step() call
is non-blocking and the car never freezes mid-maneuver.
"""

import time
import numpy as np
from typing import Optional
from enum import Enum, auto

from interface_decl import (
    AbstractLidarInterface,
    UltrasonicInterface,
    SpeedInterface,
    BatteryInterface,
    CameraInterface,
    SteerInterface,
    AbstractMotorInterface,
)
from algorithm.constants import HITBOX_H1, HITBOX_H2, HITBOX_W
from algorithm.control_camera import extract_info, DetectionStatus
from algorithm.control_direction import compute_steer_from_lidar, shrink_space
from algorithm.control_speed import compute_speed
from config_loader import ConfigLoader, get_config
from log_manager import get_logger
from dashboard import (
    DECISION_FOLLOWING, DECISION_REVERSING, DECISION_UTURN, DECISION_EMERGENCY
)


# ---------------------------------------------------------------------------
# Car FSM states
# ---------------------------------------------------------------------------

class CarState(Enum):
    DRIVING     = auto()
    RECOVERING  = auto()   # short back-up after front-wall proximity
    REVERSING   = auto()   # back-up + steer after wheel-stall collision
    U_TURNING   = auto()   # 180° reversal


# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

FRONT_SAFE_DIST_M   = 0.40
STALL_SPEED_THRESH  = 0.02
STALL_MOTOR_MIN     = 0.2
STALL_TIME_S        = 0.3
STALL_COOLDOWN_S    = 3.0
REVERSE_SPEED       = -1.5
REVERSE_STEER       = 30
UTURN_DURATION_S    = 5.0
UTURN_COOLDOWN_S    = 8.0
RECOVER_DURATION_S  = 2.0
REVERSE_DURATION_S  = 0.6
BACK_DIST_CM        = 30

# LiDAR outlier filtering constants
LIDAR_ANGLE_RESOLUTION_DEG = 1.0   # adjust to your sensor (e.g., 1° for 360 points)
LIDAR_OUTLIER_THRESHOLD_M  = 2.0   # distance jump considered an outlier

# Nouvelle constante pour la zone morte de direction
STEER_DEADZONE_DEG = 5.0           # angle en dessous duquel on garde les roues droites


# ---------------------------------------------------------------------------
# Main algorithm class
# ---------------------------------------------------------------------------

class VoitureAlgorithm:
    """
    Single-step autonomous car controller.
    """

    def __init__(
        self,
        lidar:     AbstractLidarInterface,
        ultrasonic: UltrasonicInterface,
        speed:     SpeedInterface,
        battery:   BatteryInterface,
        camera:    CameraInterface,
        steer:     SteerInterface,
        motor:     AbstractMotorInterface,
        config_loader: ConfigLoader = None,
        back_distance: Optional[float] = None,
        dashboard_state=None,
        console=None,
    ):
        self.logger          = get_logger("VoitureAlgorithm")
        self.dashboard_state = dashboard_state
        self.console         = console

        self.config = config_loader or get_config()
        safety_cfg  = self.config.safety
        self.back_distance = back_distance or getattr(safety_cfg, "back_distance", BACK_DIST_CM)

        self.logger.info(f"Safety config: {safety_cfg}")

        # Hardware interfaces
        self.lidar      = lidar
        self.ultrasonic = ultrasonic
        self.speed      = speed
        self.battery    = battery
        self.camera     = camera
        self.steer      = steer
        self.motor      = motor

        # FSM State tracking
        self._state: CarState         = CarState.DRIVING
        self._state_entered_at: float = time.time()
        self._last_uturn_time: float  = 0.0
        self._stall_start_time: Optional[float] = None
        self._last_stall_trigger: float         = 0.0
        self._last_recovery_time: float         = 0.0

        self._log_initial_detection()

    # -----------------------------------------------------------------------
    # LiDAR outlier filtering
    # -----------------------------------------------------------------------
    def _filter_lidar_outliers(self, scan: np.ndarray) -> np.ndarray:
        """
        Remove isolated distance spikes by comparing each point to its
        angular neighbours. If a point is more than LIDAR_OUTLIER_THRESHOLD_M
        above the median of its neighbours, it is replaced by that median.
        """
        filtered = scan.copy()
        n = len(scan)
        # window size in number of indices (assuming regular angular spacing)
        window = max(1, int(2.0 / LIDAR_ANGLE_RESOLUTION_DEG))

        for i in range(n):
            # Ignore les valeurs nulles ou négatives (elles seront traitées plus tard)
            if scan[i] <= 0.01:
                continue

            # Collecter les distances valides dans le voisinage
            neighbours = []
            for j in range(max(0, i - window), min(n, i + window + 1)):
                if j != i and scan[j] > 0.01:
                    neighbours.append(scan[j])

            if not neighbours:
                continue

            median_neighbour = float(np.median(neighbours))

            # Si la distance est anormalement grande par rapport au voisinage
            if scan[i] > median_neighbour + LIDAR_OUTLIER_THRESHOLD_M:
                filtered[i] = median_neighbour

        return filtered

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------
    def run_step(self) -> None:
        """Execute one control cycle. Non-blocking."""
        t0 = time.time()

        raw_lidar       = self.lidar.get_lidar_data()
        # 🔥 Appliquer le filtre spatial anti‑outliers
        filtered_lidar  = self._filter_lidar_outliers(raw_lidar)

        ultrasonic_data = self.ultrasonic.get_ultrasonic_data()
        current_speed   = self.speed.get_speed()
        battery_level   = self.battery.get_battery_voltage()
        avg_r, avg_g, ratio_r, ratio_g, detection_status, proc = (
            self._safe_extract_info(self.camera.get_camera_frame())
        )

        # Utiliser les données filtrées pour toute la logique de conduite
        steer_cmd, speed_cmd = self._dispatch(
            filtered_lidar, detection_status, ratio_r, ratio_g,
            current_speed, avg_r, avg_g, ultrasonic_data,
        )

        self.steer.set_steering_angle(steer_cmd)
        self.motor.set_speed(speed_cmd)

        elapsed_ms = (time.time() - t0) * 1000
        self.logger.debug(
            f"[{self._state.name}] steer={steer_cmd:+.0f}° "
            f"speed={speed_cmd:+.2f} loop={elapsed_ms:.1f}ms "
            f"det={detection_status.name}"
        )

        # Envoyer les données brutes au dashboard pour le debug visuel
        self._update_dashboard(
            raw_lidar, current_speed, battery_level, ultrasonic_data,
            speed_cmd, steer_cmd, elapsed_ms,
            ratio_r, ratio_g, avg_r, avg_g, detection_status,
        )

    def cleanup(self) -> None:
        self.logger.info("Shutting down interfaces…")
        self.motor.stop()
        self.steer.stop()
        self.lidar.stop()

    def _dispatch(
        self,
        lidar_data, detection_status, ratio_r, ratio_g,
        current_speed, avg_r, avg_g, ultrasonic_data,
    ):
        now = time.time()
        time_in_state = now - self._state_entered_at

        # ── RECOVERING ─────────────────────
        if self._state == CarState.RECOVERING:
            if time_in_state >= RECOVER_DURATION_S or self._too_close_to_back_wall(ultrasonic_data):
                self._transition(CarState.DRIVING)
                return self._compute_driving_commands(lidar_data, detection_status)
            rev_steer = self._reverse_steer_for_wall(detection_status)
            return rev_steer, REVERSE_SPEED

        # ── REVERSING ──────────────────────
        if self._state == CarState.REVERSING:
            if time_in_state >= REVERSE_DURATION_S or self._too_close_to_back_wall(ultrasonic_data):
                self._transition(CarState.DRIVING)
                return self._compute_driving_commands(lidar_data, detection_status)
            rev_steer = self._reverse_steer_for_wall(detection_status)
            return rev_steer, REVERSE_SPEED

        # ── U_TURNING ──────────────────────
        if self._state == CarState.U_TURNING:
            uturn_steer = self._uturn_steer(lidar_data)
            at_wall = self._too_close_to_back_wall(ultrasonic_data)
            walls_corrected = detection_status == DetectionStatus.WALLS_ON_CORRECT_SIDE
            extended_timeout = time_in_state >= 6.0
            if at_wall or (time_in_state >= UTURN_DURATION_S and walls_corrected) or extended_timeout:
                self._last_uturn_time = now
                self._transition(CarState.DRIVING)
                self._log_console("&g[U-TURN] Completed, resuming normal driving")
                return 0, 0
            return uturn_steer, -2.0

        # ── DRIVING (default) ──────────────
        if self._check_stall(current_speed, now):
            self._log_console("&c[COLLISION] Wheel stall detected — reversing")
            self._transition(CarState.REVERSING)
            rev_steer = self._reverse_steer_for_wall(detection_status)
            return rev_steer, REVERSE_SPEED

        if self._too_close_to_front_wall(lidar_data):
            if (now - self._last_recovery_time) > 2.0:
                self._last_recovery_time = now
                self._log_console("&c[PROXIMITY] Front wall too close — recovering")
                self._transition(CarState.RECOVERING)
                rev_steer = self._reverse_steer_for_wall(detection_status)
                return rev_steer, REVERSE_SPEED

        return self._compute_driving_commands(lidar_data, detection_status)

    def _compute_driving_commands(self, lidar_data, detection_status):
        shrinked     = shrink_space(lidar_data)
        steer, angle = compute_steer_from_lidar(shrinked)
        speed        = compute_speed(shrinked, angle)

        # Ajustements optionnels selon les murs visibles
        if detection_status == DetectionStatus.LEFT_WALL_VISIBLE and angle < -10:
            steer = min(steer + 20, 30)
        elif detection_status == DetectionStatus.RIGHT_WALL_VISIBLE and angle > 10:
            steer = max(steer - 20, -30)

        # 🔥 Zone morte : si le braquage est petit, on le force à zéro
        if abs(steer) < STEER_DEADZONE_DEG:
            steer = 0.0

        return steer, speed

    def _reverse_steer_for_wall(self, detection_status: DetectionStatus) -> int:
        if detection_status == DetectionStatus.RIGHT_WALL_VISIBLE:
            return -REVERSE_STEER
        elif detection_status == DetectionStatus.LEFT_WALL_VISIBLE:
            return REVERSE_STEER
        return 0

    def _uturn_steer(self, lidar_data: np.ndarray) -> int:
        l_side = lidar_data[60:120]
        r_side = lidar_data[240:300]
        l_valid = l_side[l_side > 0]
        r_valid = r_side[r_side > 0]
        avg_left  = float(np.mean(l_valid)) if len(l_valid) > 0 else 0.0
        avg_right = float(np.mean(r_valid)) if len(r_valid) > 0 else 0.0
        return 30 if avg_left >= avg_right else -30

    def _too_close_to_front_wall(self, lidar_data: np.ndarray) -> bool:
        front_idx = list(range(340, 360)) + list(range(0, 21))
        front_vals = [lidar_data[i] for i in front_idx if lidar_data[i] > 0]
        if not front_vals:
            return False
        min_dist = min(front_vals)
        if min_dist < FRONT_SAFE_DIST_M:
            self._log_console(f"&e[PROXIMITY] Front dist: {min_dist:.2f} m")
            return True
        return False

    def _too_close_to_back_wall(self, ultrasonic_data: float) -> bool:
        if 0 < ultrasonic_data <= self.back_distance:
            self._log_console(f"&e[PROXIMITY] Back dist: {ultrasonic_data:.2f} cm")
            return True
        return False

    def _check_stall(self, current_speed: float, now: float) -> bool:
        motor_speed = self.motor.get_speed()
        wheels_stopped = current_speed < STALL_SPEED_THRESH
        motor_running  = motor_speed > STALL_MOTOR_MIN
        if wheels_stopped and motor_running:
            if self._stall_start_time is None:
                self._stall_start_time = now
            stall_duration = now - self._stall_start_time
            if stall_duration >= STALL_TIME_S:
                if (now - self._last_stall_trigger) > STALL_COOLDOWN_S:
                    self._last_stall_trigger = now
                    self._stall_start_time   = None
                    return True
        else:
            self._stall_start_time = None
        return False

    def _transition(self, new_state: CarState) -> None:
        self.logger.info(f"FSM: {self._state.name} → {new_state.name}")
        self._state            = new_state
        self._state_entered_at = time.time()

    def _safe_extract_info(self, frame):
        result = extract_info(frame, *self.camera.get_resolution())
        if len(result) == 5:
            avg_r, avg_g, ratio_r, ratio_g, detection_status = result
            return avg_r, avg_g, ratio_r, ratio_g, detection_status, {}
        return result

    def _front_lidar_dist(self, lidar_data: np.ndarray) -> float:
        front_idx = list(range(340, 360)) + list(range(0, 21))
        vals = [lidar_data[i] for i in front_idx if lidar_data[i] > 0]
        return min(vals) if vals else float("inf")

    def _log_console(self, msg: str) -> None:
        if self.console:
            self.console.print_to_console(msg)

    def _log_initial_detection(self) -> None:
        avg_r, avg_g, ratio_r, ratio_g, detection_status, _ = (
            self._safe_extract_info(self.camera.get_camera_frame())
        )
        if avg_r == -1 or avg_g == -1:
            return
        detected_left  = "RED" if avg_r < avg_g else "GREEN"
        expected_left  = self.config.camera.left_wall_color.upper()
        match_label    = "✓ CORRECT" if detected_left == expected_left else "✗ INVERTED"
        self.logger.info(
            f"Init color check | expected_left={expected_left} "
            f"detected_left={detected_left} {match_label} "
            f"avg_r={avg_r:.1f}px avg_g={avg_g:.1f}px "
            f"status={detection_status.name}"
        )

    def _update_dashboard(self, 
                         raw_lidar, current_speed, battery_level, ultrasonic_data,
                         speed_cmd, steer_cmd, elapsed_ms,
                         ratio_r, ratio_g, avg_r, avg_g, detection_status) -> None:
        if not self.dashboard_state:
            return
        state_to_decision = {
            CarState.DRIVING:    DECISION_FOLLOWING,
            CarState.RECOVERING: DECISION_EMERGENCY,
            CarState.REVERSING:  DECISION_REVERSING,
            CarState.U_TURNING:  DECISION_UTURN,
        }
        decision_id = state_to_decision.get(self._state, DECISION_FOLLOWING)
        det_status_id = list(DetectionStatus).index(detection_status)
        front_dist = self._front_lidar_dist(raw_lidar)
        self.dashboard_state.update(
            wheel_speed=current_speed,
            battery=battery_level,
            rear_dist=ultrasonic_data,
            motor_cmd=speed_cmd,
            steer_angle=steer_cmd,
            loop_ms=elapsed_ms,
            front_dist=front_dist,
            ratio_r=ratio_r,
            ratio_g=ratio_g,
            avg_r=avg_r,
            avg_g=avg_g,
            decision_id=decision_id,
            det_status_id=det_status_id,
        )
        self.dashboard_state.set_lidar_data(raw_lidar)