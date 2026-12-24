#!/usr/bin/env python3
"""Integrated-webcam (index 0) ArUco ID 0 demo controller for Arduino MEGA 2560.

Pairs with: firmware/aruco_demo_mega/aruco_demo_mega.ino

How it works:
  - Reads frames from your laptop webcam (index 0 by default).
  - Detects DICT_4X4_50 ArUco marker ID 0 (raw grayscale + CLAHE fallback).
  - Maps marker screen position & pixel size to simple bench motor commands:
      * No ID 0 seen                 -> 'S' (STOP)
      * Marker left of center        -> 'L' (turn left toward marker)
      * Marker right of center       -> 'R' (turn right toward marker)
      * Marker centered & far        -> 'F' (drive forward toward marker)
      * Marker centered & close      -> 'S' (HOLD / ARRIVED)
  - Sends single-letter command + newline at ~10 Hz over USB serial (115200 baud).
    If the script closes or freezes, the Mega's 500 ms watchdog stops all motors.

Run with Arduino connected:
    python3 scripts/aruco_webcam_demo.py --port /dev/ttyACM0

Run webcam-only preview (no Arduino needed):
    python3 scripts/aruco_webcam_demo.py --no-serial

Controls inside the preview window:
    m       -> pause / resume sending motor commands (safety toggle)
    q / Esc -> stop motors and quit
"""
from __future__ import annotations

import argparse
import time
from typing import Optional

import cv2
import numpy as np


def make_aruco(dict_name: str):
    aruco = cv2.aruco
    if hasattr(aruco, "Dictionary_get"):
        adict = aruco.Dictionary_get(getattr(aruco, dict_name))
        params = aruco.DetectorParameters_create()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        return aruco, adict, params, None
    # OpenCV 4.7+ API fallback
    adict = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return aruco, adict, params, aruco.ArucoDetector(adict, params)


def detect_id(gray: np.ndarray, aruco, adict, params, detector, target_id: int, clahe) -> Optional[np.ndarray]:
    for img in (gray, clahe.apply(gray)):
        if detector is not None:
            corners, ids, _ = detector.detectMarkers(img)
        else:
            corners, ids, _ = aruco.detectMarkers(img, adict, parameters=params)
        if ids is None:
            continue
        for c, mid in zip(corners, ids.flatten()):
            if int(mid) == int(target_id):
                return c.reshape(4, 2).astype(np.float32)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Webcam index 0 ArUco ID 0 demo for Arduino MEGA 2560")
    ap.add_argument("--camera", type=int, default=0, help="OpenCV webcam index (default: 0)")
    ap.add_argument("--port", default="/dev/ttyACM0", help="Arduino serial port (default: /dev/ttyACM0)")
    ap.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    ap.add_argument("--marker-id", type=int, default=0, help="ArUco ID to track (default: 0)")
    ap.add_argument("--dict", dest="dict_name", default="DICT_4X4_50", help="ArUco dictionary (default: DICT_4X4_50)")
    ap.add_argument("--deadzone-px", type=int, default=80, help="Horizontal center deadzone in pixels (default: 80)")
    ap.add_argument("--close-px", type=int, default=190, help="Marker width in pixels to stop/hold (default: 190)")
    ap.add_argument("--no-serial", action="store_true", help="Webcam preview only (do not open serial port)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    ser = None
    if not args.no_serial:
        import serial
        print(f"Opening serial {args.port} @ {args.baud} ...", flush=True)
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
        time.sleep(2.2)  # allow Arduino Mega USB-reset bootloader to finish
        ser.reset_input_buffer()
        print("Connected to Arduino Mega.", flush=True)
    else:
        print("Running in NO-SERIAL preview mode.", flush=True)

    aruco, adict, params, detector = make_aruco(args.dict_name)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    motors_enabled = True
    mega_stat = "waiting..."
    last_tx = 0.0
    t_fps = time.monotonic()
    frames = 0
    fps = 0.0
    win = f"ArUco ID {args.marker_id} Webcam Demo (index {args.camera})"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: failed to read frame from webcam", flush=True)
                break

            h, w = frame.shape[:2]
            cx_img = w // 2
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = detect_id(gray, aruco, adict, params, detector, args.marker_id, clahe)

            cmd = "S"
            reason = f"Searching for ID {args.marker_id}"
            dx = 0
            box_w = 0

            # Draw center deadzone guides
            cv2.line(frame, (cx_img - args.deadzone_px, 0), (cx_img - args.deadzone_px, h), (90, 90, 90), 1)
            cv2.line(frame, (cx_img + args.deadzone_px, 0), (cx_img + args.deadzone_px, h), (90, 90, 90), 1)
            cv2.line(frame, (cx_img, 0), (cx_img, h), (130, 130, 130), 1)

            if corners is not None:
                pts = corners.astype(np.int32)
                cv2.polylines(frame, [pts], True, (0, 255, 0), 3)
                mcx = int(round(float(np.mean(corners[:, 0]))))
                mcy = int(round(float(np.mean(corners[:, 1]))))
                cv2.circle(frame, (mcx, mcy), 6, (0, 0, 255), -1)
                box_w = int(round(float(np.max(corners[:, 0]) - np.min(corners[:, 0]))))
                dx = mcx - cx_img

                if dx < -args.deadzone_px:
                    cmd = "L"
                    reason = f"LEFT (dx={dx:+d}px)"
                elif dx > args.deadzone_px:
                    cmd = "R"
                    reason = f"RIGHT (dx={dx:+d}px)"
                elif box_w >= args.close_px:
                    cmd = "S"
                    reason = f"CLOSE/HOLD (w={box_w}px)"
                else:
                    cmd = "F"
                    reason = f"FORWARD (w={box_w}px)"

                cv2.putText(frame, f"ID {args.marker_id}  w={box_w}px  dx={dx:+d}px", (mcx - 70, max(24, mcy - 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            tx_cmd = cmd if motors_enabled else "S"
            now = time.monotonic()
            if ser is not None and (now - last_tx) >= 0.10:
                ser.write(f"{tx_cmd}\n".encode("ascii"))
                last_tx = now
                while ser.in_waiting > 0:
                    line = ser.readline().decode("ascii", errors="ignore").strip()
                    if line:
                        mega_stat = line

            frames += 1
            if (now - t_fps) >= 1.0:
                fps = frames / (now - t_fps)
                frames = 0
                t_fps = now

            # Top HUD bar
            cv2.rectangle(frame, (0, 0), (w, 64), (20, 20, 20), -1)
            mode_txt = "MOTORS ON" if motors_enabled else "PAUSED (S)"
            cmd_col = (0, 230, 100) if tx_cmd != "S" else (180, 200, 255)
            cv2.putText(frame, f"CMD: {tx_cmd}  |  {reason}  |  {mode_txt}  |  {fps:.1f} FPS",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, cmd_col, 2)
            ser_txt = f"Mega: {mega_stat}" if ser is not None else "NO-SERIAL PREVIEW"
            cv2.putText(frame, f"{ser_txt}   |   [m] Pause/Resume   [q/Esc] Stop & Quit",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                motors_enabled = not motors_enabled

    finally:
        if ser is not None:
            try:
                ser.write(b"S\n")
                ser.close()
            except Exception:
                pass
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
