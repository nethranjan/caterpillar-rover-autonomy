#!/usr/bin/env python3
"""
Algorithm 8: Real-World Arduino Mega 2560 Hardware Serial Bridge
File: arduino_hardware_bridge.py

Bridges Intel i5 Mini PC ROS 2 topics to the onboard Arduino Mega 2560 microcontroller:
  - Subscribes: `cmd_vel` (Twist), `actuator/conveyor_cmd` (Float32), `actuator/hopper_dump` (Bool)
  - Sends UART packets: `CMD,<vx>,<wz>,<conv_duty>,<dump_flag>\n` (with 500ms deadman timeout)
  - Reads UART telemetry (`TEL,<v_enc>,<w_enc>,<ir_fl>,<ir_fr>,<ir_cl>,<ir_cr>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>,<estop>,<volts>,<amps>\n`)
    and publishes standard ROS 2 `odom`, `imu`, `sharp_ir/*`, `safety/estop`, and `power/telemetry`.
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
from std_msgs.msg import Bool, Float32, String

try:
    import serial
except ImportError:
    serial = None


class ArduinoHardwareBridgeNode(Node):
    """Serial ROS 2 bridge for Arduino Mega + BTS7960B + Rhino IG32 + Sharp IR + IMU."""

    def __init__(self) -> None:
        super().__init__("arduino_hardware_bridge")

        self.declare_parameter("serial_port", "/dev/ttyACM0")
        self.declare_parameter("baud_rate", 115200)
        self.declare_parameter("cmd_timeout_s", 0.50)

        self.port_name = str(self.get_parameter("serial_port").value)
        self.baud = int(self.get_parameter("baud_rate").value)
        self.cmd_timeout = float(self.get_parameter("cmd_timeout_s").value)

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
        self.conveyor_duty = 0.0
        self.conveyor_angle = 0.0
        self.dump_open = False
        self.last_cmd_ns = 0

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.last_tel_ns: Optional[int] = None
        self._boot_ns = self.get_clock().now().nanoseconds
        self._last_tel_warn_ns = 0

        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Float32, "actuator/conveyor_cmd", self._on_conveyor, 10)
        self.create_subscription(Float32, "actuator/conveyor_angle_cmd", self._on_conveyor_angle, 10)
        self.create_subscription(Bool, "actuator/hopper_dump", self._on_dump, 10)

        self.odom_pub = self.create_publisher(Odometry, "odom", 20)
        self.imu_pub = self.create_publisher(Imu, "imu", 50)
        self.estop_pub = self.create_publisher(Bool, "safety/estop", 10)
        self.power_pub = self.create_publisher(String, "power/telemetry", 5)
        self.ir_pubs = {
            "fl": self.create_publisher(LaserScan, "sharp_ir/front_left", 10),
            "fr": self.create_publisher(LaserScan, "sharp_ir/front_right", 10),
            "cl": self.create_publisher(LaserScan, "sharp_ir/crater_left", 10),
            "cr": self.create_publisher(LaserScan, "sharp_ir/crater_right", 10),
        }

        self.create_timer(0.04, self._io_tick)  # 25 Hz UART loop

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.cmd_vx = float(msg.linear.x)
        self.cmd_wz = float(msg.angular.z)
        self.last_cmd_ns = self.get_clock().now().nanoseconds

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

    def _io_tick(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        # Watchdog: zero motion if cmd_vel hasn't arrived within cmd_timeout
        if (now_ns - self.last_cmd_ns) * 1e-9 > self.cmd_timeout:
            vx_out, wz_out = 0.0, 0.0
        else:
            vx_out, wz_out = self.cmd_vx, self.cmd_wz

        if self.ser is None:
            return

        tel_ref_ns = self.last_tel_ns if self.last_tel_ns is not None else self._boot_ns
        tel_age_s = (now_ns - tel_ref_ns) * 1e-9
        if tel_age_s > 0.60:
            vx_out, wz_out = 0.0, 0.0
            es = Bool()
            es.data = True
            self.estop_pub.publish(es)
            if (now_ns - self._last_tel_warn_ns) * 1e-9 > 2.0:
                self._last_tel_warn_ns = now_ns
                self.get_logger().warn(f"Arduino telemetry stale ({tel_age_s:.2f}s > 0.60s); asserting fail-safe E-stop.")

        pkt = f"CMD,{vx_out:.3f},{wz_out:.3f},{self.conveyor_duty:.2f},{int(self.dump_open)},{self.conveyor_angle:.2f}\n"
        try:
            self.ser.write(pkt.encode("ascii"))
            while self.ser.in_waiting > 0:
                line = self.ser.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("TEL,"):
                    self._parse_telemetry(line, now_ns)
        except Exception as exc:
            self.get_logger().warn(f"Serial I/O error: {exc}")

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

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        imu.linear_acceleration.x = ax
        imu.linear_acceleration.y = ay
        imu.linear_acceleration.z = az
        imu.angular_velocity.x = gx
        imu.angular_velocity.y = gy
        imu.angular_velocity.z = gz
        roll = math.atan2(ay, math.sqrt(ax * ax + az * az))
        pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        imu.orientation.w = cr * cp
        imu.orientation.x = sr * cp
        imu.orientation.y = cr * sp
        imu.orientation.z = -sr * sp
        self.imu_pub.publish(imu)

        self._pub_ir("fl", ir_fl, stamp)
        self._pub_ir("fr", ir_fr, stamp)
        self._pub_ir("cl", ir_cl, stamp)
        self._pub_ir("cr", ir_cr, stamp)

        es = Bool()
        es.data = estop
        self.estop_pub.publish(es)

        pw = String()
        pw.data = f'{{"voltage_v":{volts:.2f},"current_a":{amps:.2f},"power_w":{volts*amps:.1f}}}'
        self.power_pub.publish(pw)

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
