#!/usr/bin/python3
"""Publish the furnished kitchen and turn RViz cart drags into environment clouds."""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import (
    InteractiveMarker,
    InteractiveMarkerControl,
    InteractiveMarkerFeedback,
    Marker,
    MarkerArray,
)

from kitchen_geometry import CART_START, HANDLE_Z, cart, cart_drag_obstacles, kitchen, limit_cart_drag


def marker(part, index, z_offset=0.0):
    x, y, z = part.center
    sx, sy, sz = part.size
    red, green, blue = part.color
    return Marker(
        id=index,
        ns=part.name,
        type=Marker.CYLINDER if part.cylinder else Marker.CUBE,
        pose=Pose(position=Point(x=float(x), y=float(y), z=z - z_offset), orientation=Quaternion(w=1.0)),
        scale=Vector3(x=sx, y=sy, z=sz),
        color=ColorRGBA(r=red, g=green, b=blue, a=1.0),
    )


def cart_pose(xy):
    return Pose(position=Point(x=float(xy[0]), y=float(xy[1]), z=HANDLE_Z), orientation=Quaternion(w=1.0))


def cart_samples(parts):
    # Sample the solid volumes so that the ESDF also represents the cart interior.
    solids = []
    for part in parts:
        half = np.asarray(part.size) / 2
        axes = [np.linspace(-h, h, int(np.ceil(2 * h / 0.024)) + 1) for h in half]
        solids.append(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3) + part.center)
    return np.concatenate(solids).astype("<f4")


class KitchenScene(Node):
    def __init__(self):
        super().__init__("kitchen_scene")
        static = self.create_publisher(
            MarkerArray,
            "mobile_manipulator/kitchen",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        fixed_parts = kitchen()
        furniture = [marker(part, index) for index, part in enumerate(fixed_parts)]
        for piece in furniture:
            piece.header.frame_id = "world"
        static.publish(MarkerArray(markers=furniture))
        self.cloud = self.create_publisher(
            PointCloud2,
            self.declare_parameter("cloud_topic", "/environment/points").value,
            qos_profile_sensor_data,
        )
        self.fields = [
            PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate("xyz")
        ]
        self.xy = np.array(CART_START)
        parts = cart()
        self.drag_obstacles = cart_drag_obstacles(fixed_parts, parts)
        self.samples = cart_samples(parts)
        self.server = InteractiveMarkerServer(self, "mobile_manipulator/kitchen_obstacle")
        handle = InteractiveMarker(
            header=Header(frame_id="world"),
            name="kitchen_cart",
            description="Kitchen cart",
            scale=0.46,
            pose=cart_pose(self.xy),
        )
        s = math.sqrt(0.5)
        slide = InteractiveMarkerControl(
            name="slide_on_floor",
            orientation=Quaternion(w=s, y=-s),
            interaction_mode=InteractiveMarkerControl.MOVE_PLANE,
            always_visible=True,
            markers=[marker(part, i, HANDLE_Z) for i, part in enumerate(parts)],
        )
        handle.controls.append(slide)
        for name, orientation in (("move_x", Quaternion(w=1.0)), ("move_y", Quaternion(w=s, z=s))):
            handle.controls.append(
                InteractiveMarkerControl(
                    name=name, orientation=orientation, interaction_mode=InteractiveMarkerControl.MOVE_AXIS
                )
            )
        self.server.insert(handle, feedback_callback=self.move)
        self.server.applyChanges()
        self.create_timer(0.15, self.publish_cloud)

    def move(self, feedback):
        if feedback.event_type not in (
            InteractiveMarkerFeedback.POSE_UPDATE,
            InteractiveMarkerFeedback.MOUSE_UP,
        ):
            return
        pos = feedback.pose.position
        if feedback.header.frame_id == "world" and np.isfinite([pos.x, pos.y]).all():
            self.xy = limit_cart_drag(self.xy, [pos.x, pos.y], self.drag_obstacles)
        self.server.setPose("kitchen_cart", cart_pose(self.xy), Header(frame_id="world"))
        # The server applies pending changes after this callback. The periodic
        # point cloud uses the same accepted pose, including after mouse release.

    def publish_cloud(self):
        xyz = self.samples.copy()
        xyz[:, :2] += self.xy
        self.cloud.publish(
            PointCloud2(
                header=Header(frame_id="world", stamp=self.get_clock().now().to_msg()),
                height=1,
                width=len(xyz),
                fields=self.fields,
                point_step=12,
                row_step=len(xyz) * 12,
                is_dense=True,
                data=xyz.tobytes(),
            )
        )


if __name__ == "__main__":
    rclpy.init()
    node = KitchenScene()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.server.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
