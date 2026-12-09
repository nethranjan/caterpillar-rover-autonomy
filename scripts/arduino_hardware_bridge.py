#!/usr/bin/env python3
"""
Algorithm 8: Real-World Arduino Mega 2560 Hardware Serial Bridge
File: arduino_hardware_bridge.py

Bridges Intel i3 Mini PC ROS 2 topics to the onboard Arduino Mega 2560 microcontroller:
  - Subscribes: `cmd_vel` (Twist), `hardware/wheel_cmd` (Float32MultiArray),
    `hardware/wheel_pwm_test` (Int32MultiArray), `hardware/reset_encoders` (Bool),
    `actuator/conveyor_cmd` (Float32), `actuator/hopper_dump` (Bool)
  - Sends UART packets: `CMD,<vx>,<wz>,<conv_duty>,<dump_flag>,<conv_angle>\n`,
    `WCMD,<fl>,<fr>,<rl>,<rr>\n`, `PWM,<fl>,<fr>,<rl>,<rr>\n`, `RST\n` (with 500ms deadman timeout)
  - Reads UART telemetry (`TEL,...` and `ENC,<dt_ms>,<c_fl>,<c_fr>,<c_rl>,<c_rr>,<v_fl>,<v_fr>,<v_rl>,<v_rr>,<estop>\n`)
    and publishes standard ROS 2 `odom`, `imu`, `sharp_ir/*`, `safety/estop`, `power/telemetry`,
    `encoder/wheel_counts`, `encoder/wheel_speeds`, and `hardware/serial_ok`.
"""

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from rclpy._rclpy_pybind11 import RCLError
except ImportError:
    RCLError = RuntimeError
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, Float32, Float32MultiArray, Int32MultiArray, Int64MultiArray, String

try:
    import serial
except ImportError:
    serial = None


def twist_to_d_packet(
    vx: float,
    wz: float,
    conveyor_duty: float = 0.0,
    conveyor_angle: float = 0.0,
    max_speed: float = 0.62,
    track_width: float = 0.570,
    servo_raised_deg: int = 90,
    servo_lowered_deg: int = 135,
    servo_min: int = 0,
    servo_max: int = 180,
    conveyor_speed_pwm: int = 80,
    conveyor_max_pwm: int = 160,
) -> str:
    """Convert ROS twist + conveyor/hinge commands into ``D,left,right,servo,conveyor``."""
    v_scale = max(0.05, float(max_speed))
    half_w = 0.5 * float(track_width)
    left_norm = (float(vx) - float(wz) * half_w) / v_scale
    right_norm = (float(vx) + float(wz) * half_w) / v_scale
    peak = max(1.0, abs(left_norm), abs(right_norm))
    left_pwm = int(round((left_norm / peak) * 255.0))
    right_pwm = int(round((right_norm / peak) * 255.0))
    left_pwm = max(-255, min(255, left_pwm))
    right_pwm = max(-255, min(255, right_pwm))

    h_pos = max(0.0, min(1.0, float(conveyor_angle)))
    srv_deg = int(round(servo_raised_deg + h_pos * (servo_lowered_deg - servo_raised_deg)))
    srv_deg = max(int(servo_min), min(int(servo_max), srv_deg))

    duty = max(0.0, min(1.0, float(conveyor_duty)))
    if duty <= 0.02:
        conv_val = 0
    elif duty >= 0.98:
        conv_val = int(conveyor_speed_pwm) if conveyor_speed_pwm > 1 else 1
    else:
        conv_val = max(int(conveyor_speed_pwm), int(round(duty * float(conveyor_max_pwm))))
    return f"D,{left_pwm},{right_pwm},{srv_deg},{conv_val}\n"


class ArduinoHardwareBridgeNode(Node):
    """Serial ROS 2 bridge for Arduino Mega + BTS7960B + Rhino IG32 + Sharp IR + IMU."""

    def __init__(self) -> None:
        super().__init__("arduino_hardware_bridge")

        self.declare_parameter("serial_port", "/dev/ttyACM0")
        self.declare_parameter("baud_rate", 19200)
        self.declare_parameter("protocol_mode", "ros_cmd")  # "ros_cmd" or "direct_d"
        self.declare_parameter("cmd_timeout_s", 0.35)
        self.declare_parameter("serial_timeout_s", 0.60)
        self.declare_parameter("publish_odom", True)
        self.declare_parameter("publish_legacy_sensors", True)
        self.declare_parameter("max_linear_speed", 0.62)
        self.declare_parameter("track_width_m", 0.570)
        self.declare_parameter("servo_raised_deg", 90)
        self.declare_parameter("servo_lowered_deg", 135)
        self.declare_parameter("conveyor_speed_pwm", 80)

        self.port_name = str(self.get_parameter("serial_port").value)
        self.baud = int(self.get_parameter("baud_rate").value)
        self.protocol_mode = str(self.get_parameter("protocol_mode").value).strip().lower()
        self.cmd_timeout = float(self.get_parameter("cmd_timeout_s").value)
        self.serial_timeout = float(self.get_parameter("serial_timeout_s").value)
        self.publish_odom = bool(self.get_parameter("publish_odom").value)
        self.publish_legacy_sensors = bool(self.get_parameter("publish_legacy_sensors").value)
        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.track_width_m = float(self.get_parameter("track_width_m").value)
        self.servo_raised_deg = int(self.get_parameter("servo_raised_deg").value)
        self.servo_lowered_deg = int(self.get_parameter("servo_lowered_deg").value)
        self.conveyor_speed_pwm = int(self.get_parameter("conveyor_speed_pwm").value)

        self.ser: Optional["serial.Serial"] = None
        if serial is not None:
            try:
                self.ser = serial.Serial(self.port_name, self.baud, timeout=0.02)
                self.get_logger().info(f"Connected Arduino Mega on {self.port_name} @ {self.baud}")
            except Exception as exc:
                self.get_logger().warn(f"Serial open failed ({exc}); running in dry-run hardware stub mode.")
        else:
            self.get_logger().warn("pyserial not installed; running hardware bridge in dry-run stub mode.")

        self.cmd_vx = 0.0
        self.cmd_wz = 0.0
        self.wheel_cmd = [0.0, 0.0, 0.0, 0.0]
        self.wheel_pwm = [0, 0, 0, 0]
        self.active_cmd_mode = "CMD"  # "CMD" | "WCMD" | "PWM"
        self.conveyor_duty = 0.0
        self.conveyor_angle = 0.0
        self.dump_open = False
        self.last_cmd_ns = 0
        self.hardware_fault = ""

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.last_tel_ns: Optional[int] = None
        self.last_enc_ns: Optional[int] = None
        self._boot_ns = self.get_clock().now().nanoseconds
        self._last_tel_warn_ns = 0

        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Float32MultiArray, "hardware/wheel_cmd", self._on_wheel_cmd, 10)
        self.create_subscription(Int32MultiArray, "hardware/wheel_pwm_test", self._on_wheel_pwm, 10)
        self.create_subscription(Bool, "hardware/reset_encoders", self._on_reset_encoders, 5)
        self.create_subscription(Bool, "hardware/clear_estop", self._on_clear_estop, 5)
        self.create_subscription(Float32, "actuator/conveyor_cmd", self._on_conveyor, 10)
        self.create_subscription(Float32, "actuator/conveyor_angle_cmd", self._on_conveyor_angle, 10)
        self.create_subscription(Bool, "actuator/hopper_dump", self._on_dump, 10)

        self.odom_pub = self.create_publisher(Odometry, "odom", 20)
        self.imu_pub = self.create_publisher(Imu, "imu", 50)
        self.estop_pub = self.create_publisher(Bool, "safety/estop", 10)
        self.serial_ok_pub = self.create_publisher(Bool, "hardware/serial_ok", 10)
        self.wheel_counts_pub = self.create_publisher(Int64MultiArray, "encoder/wheel_counts", 20)
        self.wheel_speeds_pub = self.create_publisher(Float32MultiArray, "encoder/wheel_speeds", 20)
        self.fault_pub = self.create_publisher(String, "hardware/fault", 10)
        self.power_pub = self.create_publisher(String, "power/telemetry", 5)
        self.ir_pubs = {
            "fl": self.create_publisher(LaserScan, "sharp_ir/front_left", 10),
            "fr": self.create_publisher(LaserScan, "sharp_ir/front_right", 10),
            "cl": self.create_publisher(LaserScan, "sharp_ir/crater_left", 10),
            "cr": self.create_publisher(LaserScan, "sharp_ir/crater_right", 10),
        }
        self.tof_pubs = {
            "fl": (self.create_publisher(LaserScan, "tof/front_left", 10), "tof_fl_link", 0.04, 4.00, 0.2356),
            "fr": (self.create_publisher(LaserScan, "tof/front_right", 10), "tof_fr_link", 0.04, 4.00, 0.2356),
            "left": (self.create_publisher(LaserScan, "tof/left", 10), "tof_left_link", 0.03, 2.00, 0.218),
            "right": (self.create_publisher(LaserScan, "tof/right", 10), "tof_right_link", 0.03, 2.00, 0.218),
            "rear": (self.create_publisher(LaserScan, "tof/rear", 10), "tof_rear_link", 0.03, 2.00, 0.218),
        }

        self.create_timer(0.04, self._io_tick)  # 25 Hz UART loop

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.cmd_vx = float(msg.linear.x)
        self.cmd_wz = float(msg.angular.z)
        self.active_cmd_mode = "CMD"
        self.last_cmd_ns = self.get_clock().now().nanoseconds

    def _on_wheel_cmd(self, msg: Float32MultiArray) -> None:
        if len(msg.data) >= 4:
            self.wheel_cmd = [float(msg.data[i]) for i in range(4)]
            self.active_cmd_mode = "WCMD"
            self.last_cmd_ns = self.get_clock().now().nanoseconds

    def _on_wheel_pwm(self, msg: Int32MultiArray) -> None:
        if len(msg.data) >= 4:
            self.wheel_pwm = [int(msg.data[i]) for i in range(4)]
            self.active_cmd_mode = "PWM"
            self.last_cmd_ns = self.get_clock().now().nanoseconds

    def _on_reset_encoders(self, msg: Bool) -> None:
        if msg.data and self.ser is not None:
            try:
                self.ser.write(b"RST\n")
            except Exception as exc:
                self.get_logger().warn(f"Serial RST failed: {exc}")

    def _on_clear_estop(self, msg: Bool) -> None:
        if msg.data and self.ser is not None:
            try:
                self.ser.write(b"ESTOP_CLR\n")
            except Exception as exc:
                self.get_logger().warn(f"Serial ESTOP_CLR failed: {exc}")

    def _on_conveyor(self, msg: Float32) -> None:
        self.conveyor_duty = max(-1.0, min(1.0, float(msg.data)))

    def _on_conveyor_angle(self, msg: Float32) -> None:
        self.conveyor_angle = max(0.0, min(1.0, float(msg.data)))

    def _on_dump(self, msg: Bool) -> None:
        self.dump_open = bool(msg.data)

    def _pub_ir(self, key: str, dist_m: float, stamp) -> None:
        sc = LaserScan()
        sc.header.stamp = stamp
        sc.header.frame_id = f"sharp_{key}_link"
        sc.angle_min = -0.02
        sc.angle_max = 0.02
        sc.angle_increment = 0.04
        sc.range_min = 0.10
        sc.range_max = 0.80
        sc.ranges = [float(max(0.10, min(0.80, dist_m)))]
        self.ir_pubs[key].publish(sc)

    def _pub_tof(self, key: str, dist_m: float, stamp) -> None:
        if not math.isfinite(dist_m) or dist_m <= 0.0:
            return
        pub, fid, r_min, r_max, half_fov = self.tof_pubs[key]
        sc = LaserScan()
        sc.header.stamp = stamp
        sc.header.frame_id = fid
        sc.angle_min = -half_fov
        sc.angle_max = half_fov
        sc.angle_increment = 2.0 * half_fov
        sc.range_min = r_min
        sc.range_max = r_max
        val = float("inf") if dist_m >= r_max else max(r_min, float(dist_m))
        sc.ranges = [val]
        pub.publish(sc)

    def _on_firmware_error(self, line: str) -> None:
        """Latch faults until restart; normal telemetry must not clear them."""
        self.hardware_fault = line
        self.cmd_vx = self.cmd_wz = self.conveyor_duty = self.conveyor_angle = 0.0
        self.dump_open = False
        self.fault_pub.publish(String(data=line))
        self.ser.write(b"CMD,0.000,0.000,0.00,0,0.00\n")
        self.get_logger().error(f"Hardware fault latched: {line}; repair and restart before resuming")

    def _io_tick(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if self.hardware_fault:
            self.fault_pub.publish(String(data=self.hardware_fault))
        cmd_stale = (now_ns - self.last_cmd_ns) * 1e-9 > self.cmd_timeout

        if self.ser is None:
            sok = Bool()
            sok.data = False
            self.serial_ok_pub.publish(sok)
            return

        last_rx_ns = max(self.last_tel_ns or 0, self.last_enc_ns or 0)
        tel_ref_ns = last_rx_ns if last_rx_ns > 0 else self._boot_ns
        tel_age_s = (now_ns - tel_ref_ns) * 1e-9
        serial_healthy = tel_age_s <= self.serial_timeout
        if not serial_healthy:
            es = Bool()
            es.data = True
            self.estop_pub.publish(es)
            if (now_ns - self._last_tel_warn_ns) * 1e-9 > 2.0:
                self._last_tel_warn_ns = now_ns
                self.get_logger().warn(
                    f"Arduino telemetry stale ({tel_age_s:.2f}s > {self.serial_timeout:.2f}s); stopping motors & asserting E-stop."
                )

        if cmd_stale or not serial_healthy or self.hardware_fault:
            if getattr(self, "protocol_mode", "ros_cmd") == "direct_d":
                pkt = twist_to_d_packet(
                    0.0, 0.0, 0.0, self.conveyor_angle,
                    servo_raised_deg=getattr(self, "servo_raised_deg", 90),
                    servo_lowered_deg=getattr(self, "servo_lowered_deg", 135),
                )
            else:
                pkt = "CMD,0.000,0.000,0.00,0,0.00\n"
        elif self.active_cmd_mode == "WCMD":
            pkt = f"WCMD,{self.wheel_cmd[0]:.3f},{self.wheel_cmd[1]:.3f},{self.wheel_cmd[2]:.3f},{self.wheel_cmd[3]:.3f}\n"
        elif self.active_cmd_mode == "PWM":
            pkt = f"PWM,{self.wheel_pwm[0]},{self.wheel_pwm[1]},{self.wheel_pwm[2]},{self.wheel_pwm[3]}\n"
        elif getattr(self, "protocol_mode", "ros_cmd") == "direct_d":
            pkt = twist_to_d_packet(
                self.cmd_vx, self.cmd_wz, self.conveyor_duty, self.conveyor_angle,
                max_speed=getattr(self, "max_linear_speed", 0.62),
                track_width=getattr(self, "track_width_m", 0.570),
                servo_raised_deg=getattr(self, "servo_raised_deg", 90),
                servo_lowered_deg=getattr(self, "servo_lowered_deg", 135),
                conveyor_speed_pwm=getattr(self, "conveyor_speed_pwm", 80),
            )
        else:
            pkt = f"CMD,{self.cmd_vx:.3f},{self.cmd_wz:.3f},{self.conveyor_duty:.2f},{int(self.dump_open)},{self.conveyor_angle:.2f}\n"

        try:
            self.ser.write(pkt.encode("ascii"))
            while self.ser.in_waiting > 0:
                line = self.ser.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("ENC,"):
                    self._parse_encoders(line, now_ns)
                elif line.startswith("TEL,"):
                    self._parse_telemetry(line, now_ns)
                elif line.startswith("TOF,"):
                    self._parse_tof(line, now_ns)
                elif line.startswith("ERR,"):
                    self._on_firmware_error(line)
                elif line.startswith("IMU,"):
                    self._parse_imu(line, now_ns)
        except Exception as exc:
            serial_healthy = False
            es = Bool()
            es.data = True
            self.estop_pub.publish(es)
            self.get_logger().warn(f"Serial I/O error: {exc}")

        sok = Bool()
        sok.data = bool(serial_healthy)
        self.serial_ok_pub.publish(sok)

    def _parse_encoders(self, line: str, now_ns: int) -> None:
        parts = line.split(",")
        if len(parts) < 11:
            return
        try:
            c_fl, c_fr, c_rl, c_rr = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
            v_fl, v_fr, v_rl, v_rr = float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])
            estop = bool(int(parts[10]))
        except ValueError:
            return
        self.last_enc_ns = now_ns

        c_msg = Int64MultiArray()
        c_msg.data = [c_fl, c_fr, c_rl, c_rr]
        self.wheel_counts_pub.publish(c_msg)

        s_msg = Float32MultiArray()
        s_msg.data = [v_fl, v_fr, v_rl, v_rr]
        self.wheel_speeds_pub.publish(s_msg)

        es = Bool()
        es.data = estop
        self.estop_pub.publish(es)

        if self.publish_odom and (self.last_tel_ns is None or (now_ns - self.last_tel_ns) > 200_000_000):
            if self.last_enc_ns is not None and len(parts) >= 11:
                try:
                    dt_ms = float(parts[1])
                    dt = max(0.0, min(0.5, dt_ms * 1e-3))
                    v_l = 0.5 * (v_fl + v_rl)
                    v_r = 0.5 * (v_fr + v_rr)
                    v_enc = 0.5 * (v_l + v_r)
                    w_enc = (v_r - v_l) / 0.570
                    if dt > 0.0:
                        self.yaw = math.atan2(math.sin(self.yaw + w_enc * dt), math.cos(self.yaw + w_enc * dt))
                        self.x += v_enc * math.cos(self.yaw) * dt
                        self.y += v_enc * math.sin(self.yaw) * dt
                    stamp = self.get_clock().now().to_msg()
                    odom = Odometry()
                    odom.header.stamp = stamp
                    odom.header.frame_id = "odom"
                    odom.child_frame_id = "base_footprint"
                    odom.pose.pose.position.x = self.x
                    odom.pose.pose.position.y = self.y
                    odom.pose.pose.orientation.z = math.sin(0.5 * self.yaw)
                    odom.pose.pose.orientation.w = math.cos(0.5 * self.yaw)
                    odom.twist.twist.linear.x = v_enc
                    odom.twist.twist.angular.z = w_enc
                    self.odom_pub.publish(odom)
                except ValueError:
                    pass

    def _parse_imu(self, line: str, now_ns: int) -> None:
        parts = line.split(",")
        if len(parts) < 7:
            return
        try:
            ax, ay, az = float(parts[1]), float(parts[2]), float(parts[3])
            gx, gy, gz = float(parts[4]), float(parts[5]), float(parts[6])
        except ValueError:
            return
        if not all(math.isfinite(v) for v in (ax, ay, az, gx, gy, gz)):
            return
        self.last_tel_ns = now_ns
        imu = Imu()
        imu.header.stamp = self.get_clock().now().to_msg()
        imu.header.frame_id = "imu_link"
        imu.linear_acceleration.x = ax
        imu.linear_acceleration.y = ay
        imu.linear_acceleration.z = az
        imu.angular_velocity.x = gx
        imu.angular_velocity.y = gy
        imu.angular_velocity.z = gz
        imu.orientation_covariance[0] = -1.0
        self.imu_pub.publish(imu)

    def _parse_tof(self, line: str, now_ns: int) -> None:
        parts = line.split(",")
        if len(parts) < 6:
            return
        try:
            vals = [float(parts[i]) for i in range(1, 6)]
        except ValueError:
            return
        self.last_tel_ns = now_ns
        stamp = self.get_clock().now().to_msg()
        for key, dist_m in zip(("fl", "fr", "left", "right", "rear"), vals):
            self._pub_tof(key, dist_m, stamp)

    def _parse_telemetry(self, line: str, now_ns: int) -> None:
        parts = line.split(",")
        if len(parts) < 16:
            return
        try:
            v_enc = float(parts[1])
            w_enc = float(parts[2])
            ir_fl, ir_fr, ir_cl, ir_cr = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
            ax, ay, az = float(parts[7]), float(parts[8]), float(parts[9])
            gx, gy, gz = float(parts[10]), float(parts[11]), float(parts[12])
            estop = bool(int(parts[13]))
            volts = float(parts[14])
            amps = float(parts[15])
        except ValueError:
            return

        stamp = self.get_clock().now().to_msg()
        if self.last_tel_ns is not None:
            dt = (now_ns - self.last_tel_ns) * 1e-9
            if 0.0 < dt < 0.5:
                self.yaw = math.atan2(math.sin(self.yaw + w_enc * dt), math.cos(self.yaw + w_enc * dt))
                self.x += v_enc * math.cos(self.yaw) * dt
                self.y += v_enc * math.sin(self.yaw) * dt
        self.last_tel_ns = now_ns

        if self.publish_odom:
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = "odom"
            odom.child_frame_id = "base_footprint"
            odom.pose.pose.position.x = self.x
            odom.pose.pose.position.y = self.y
            odom.pose.pose.orientation.z = math.sin(0.5 * self.yaw)
            odom.pose.pose.orientation.w = math.cos(0.5 * self.yaw)
            odom.twist.twist.linear.x = v_enc
            odom.twist.twist.angular.z = w_enc
            self.odom_pub.publish(odom)

        if self.publish_legacy_sensors:
            if all(math.isfinite(v) for v in (ax, ay, az, gx, gy, gz)):
                imu = Imu()
                imu.header.stamp = stamp
                imu.header.frame_id = "imu_link"
                imu.linear_acceleration.x = ax
                imu.linear_acceleration.y = ay
                imu.linear_acceleration.z = az
                imu.angular_velocity.x = gx
                imu.angular_velocity.y = gy
                imu.angular_velocity.z = gz
                # Raw accelerometer/gyro has no fused orientation. Let the estimator fuse it.
                imu.orientation_covariance[0] = -1.0
                self.imu_pub.publish(imu)

            for ir_key, ir_val in (("fl", ir_fl), ("fr", ir_fr), ("cl", ir_cl), ("cr", ir_cr)):
                if math.isfinite(ir_val):
                    self._pub_ir(ir_key, ir_val, stamp)

            if math.isfinite(volts) and math.isfinite(amps):
                pw = String()
                pw.data = f'{{"voltage_v":{volts:.2f},"current_a":{amps:.2f},"power_w":{volts*amps:.1f}}}'
                self.power_pub.publish(pw)

        es = Bool()
        es.data = estop
        self.estop_pub.publish(es)

    def destroy_node(self) -> None:
        if self.ser is not None:
            try:
                self.ser.write(b"CMD,0.000,0.000,0.00,0,0.00\n")
                self.ser.close()
            except Exception:
                pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ArduinoHardwareBridgeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, RCLError):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
