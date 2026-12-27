#!/usr/bin/env python3
"""Press Enter in this terminal to save a ROS 2 color camera frame."""

import argparse
import os
import select
import sys
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class PhotoRecorder(Node):
    def __init__(self, topic, session):
        super().__init__("yolo_photo_recorder")
        self.session = session
        self.bridge = CvBridge()
        self.latest = None
        self.latest_time = 0.0
        self.saved_count = 0
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, topic, self.receive_image, qos)
        self.get_logger().info(f"Listening on {topic}. Saving photos in {session}")

    def receive_image(self, msg):
        self.latest = msg
        self.latest_time = monotonic()

    def save_latest(self):
        msg = self.latest
        if msg is None or monotonic() - self.latest_time > 1.0:
            self.get_logger().warning("No recent camera frame. Press Enter again when the camera is streaming.")
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as error:
            self.get_logger().warning(f"Skipping frame: {error}")
            return

        number = self.saved_count + 1
        path = self.session / f"{self.session.name}_{number:06d}.jpg"
        # Publish the final filename only after OpenCV finishes writing the JPEG.
        pending = self.session / ".pending.jpg"
        try:
            if not cv2.imwrite(str(pending), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write image in {self.session}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        self.saved_count = number
        self.get_logger().info(f"Saved {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/depth_cam/rgb/image_raw")
    parser.add_argument("--output", type=Path, default=Path.home() / "yolo_captures",
                        help="Parent directory for capture sessions (default: ~/yolo_captures)")
    args = parser.parse_args()
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().strftime("session_%Y%m%d_%H%M%S_")
    session = Path(mkdtemp(prefix=prefix, dir=root))
    rclpy.init(args=[])
    node = PhotoRecorder(args.topic, session)
    try:
        print("Press Enter here to save a photo. Press Ctrl+C to stop.", flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            readable, _, _ = select.select([sys.stdin], [], [], 0)
            if readable:
                keys = os.read(sys.stdin.fileno(), 4096)
                if not keys:  # Terminal closed or Ctrl+D.
                    break
                for _ in range(keys.count(b"\n")):
                    node.save_latest()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print(f"Saved {node.saved_count} photos in {session}")


if __name__ == "__main__":
    main()
