#!/usr/bin/python3
"""Synthetic organized scene input for the ROS 2 dummy plant (meters, world)."""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


def surface(center, size):
    axes = [np.linspace(-s / 2, s / 2, int(np.ceil(s / 0.024)) + 1) for s in size]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    mask = np.ones(mesh.shape[:-1], dtype=bool)
    mask[1:-1, 1:-1, 1:-1] = False
    return mesh[mask] + center


class Demo(Node):
    def __init__(self):
        super().__init__("demo_environment_cloud")
        self.pub = self.create_publisher(
            PointCloud2,
            self.declare_parameter("cloud_topic", "/environment/points").value,
            qos_profile_sensor_data,
        )
        self.post = surface([0.85, 0.24, 0.35], [0.22, 0.22, 0.70])
        self.box = surface([0, 0, 0], [0.18, 0.18, 0.18])
        self.start = self.get_clock().now()
        self.create_timer(0.15, self.tick)

    def tick(self):
        now = self.get_clock().now()
        elapsed = (now - self.start).nanoseconds * 1.0e-9
        center = [0.15 + 0.35 * np.sin(0.9 * elapsed), -0.94, 0.64]
        xyz = np.vstack([self.post, self.box + center]).astype("<f4")
        fields = [
            PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate("xyz")
        ]
        self.pub.publish(
            PointCloud2(
                header=Header(stamp=now.to_msg(), frame_id="world"),
                height=1,
                width=len(xyz),
                fields=fields,
                is_bigendian=False,
                point_step=12,
                row_step=12 * len(xyz),
                data=xyz.tobytes(),
                is_dense=True,
            )
        )


if __name__ == "__main__":
    rclpy.init()
    node = Demo()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
