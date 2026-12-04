#!/usr/bin/python3
"""Build a bounded world-frame ESDF from timestamped environment points."""
from array import array
import math

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener, TransformException
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from ocs2_msgs.msg import LocalEsdf, MovingObstacle


def unpack_xyz(cloud):
    """Respect organized-cloud row padding, endianness and named field offsets."""
    fields = {f.name: f for f in cloud.fields}
    endian = ">" if cloud.is_bigendian else "<"
    types = {PointField.FLOAT32: "f4", PointField.FLOAT64: "f8"}
    dtype = []
    for name in ("x", "y", "z"):
        field = fields.get(name)
        if field is None or field.count != 1 or field.datatype not in types:
            raise ValueError("cloud requires scalar floating-point x, y and z")
        precision = np.dtype(endian + types[field.datatype])
        if field.offset + precision.itemsize > cloud.point_step:
            raise ValueError("invalid coordinate field offset")
        dtype.append((field.offset, precision))
    if cloud.row_step < cloud.width * cloud.point_step or len(cloud.data) != cloud.height * cloud.row_step:
        raise ValueError("invalid PointCloud2 row layout")
    if cloud.width * cloud.height == 0:
        return np.empty((0, 3))
    xyz = np.column_stack(
        [
            np.ndarray(
                (cloud.height, cloud.width), fmt, cloud.data, offset, (cloud.row_step, cloud.point_step)
            ).ravel()
            for offset, fmt in dtype
        ]
    )
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if not len(xyz):
        raise ValueError("all points invalid")
    return xyz


class LocalGrid:
    def __init__(self, minimum, shape, resolution, mode):
        self.minimum = np.asarray(minimum, dtype=float)
        self.shape = np.asarray(shape, dtype=int)
        if (
            self.minimum.shape != (3,)
            or not np.isfinite(self.minimum).all()
            or self.shape.shape != (3,)
            or min(self.shape) < 2
            or math.prod(map(int, self.shape)) > 4_000_000
            or not np.isfinite(resolution)
            or resolution <= 0
            or mode not in ("snapshot", "raycast")
        ):
            raise ValueError("invalid ESDF grid geometry or update mode")
        self.resolution = resolution
        self.mode = mode
        self.occupied = np.zeros(tuple(self.shape), dtype=bool)
        self.static = None
        self.previous = []
        self.stamp = None

    def centers(self, indices):
        return self.minimum + (np.asarray(indices) + 0.5) * self.resolution

    def update(self, points, origin, stamp):
        if self.stamp is not None and stamp <= self.stamp:
            raise ValueError("out-of-order cloud")
        cells = np.floor((points - self.minimum) / self.resolution)
        inside = ((cells >= 0) & (cells < self.shape)).all(axis=1)
        hits = np.unique(cells[inside].astype(int), axis=0)
        visible = np.zeros_like(self.occupied)
        visible[tuple(hits.T)] = True
        if self.mode == "snapshot":
            self.occupied[:] = visible
        else:
            # Clear previously observed cells only along measured rays. Never
            # carve behind a return or erase an object just because it is occluded.
            if np.any(origin < self.minimum) or np.any(origin >= self.minimum + self.resolution * self.shape):
                raise ValueError("raycast sensor origin must be inside ESDF volume")
            # Clip rays returning outside the volume at the volume boundary.
            vectors = points - origin
            upper = self.minimum + self.shape * self.resolution
            with np.errstate(divide="ignore", invalid="ignore"):
                limits = np.where(
                    vectors > 0,
                    (upper - origin) / vectors,
                    np.where(vectors < 0, (self.minimum - origin) / vectors, np.inf),
                )
            ends = origin + vectors * np.minimum(1.0, limits.min(axis=1))[:, None]
            ends = np.clip(np.floor((ends - self.minimum) / self.resolution), 0, self.shape - 1)
            end_cells = np.unique(ends.astype(int), axis=0)
            for start in range(0, len(end_cells), 512):
                chunk = end_cells[start : start + 512]
                rays = self.centers(chunk) - origin
                steps = max(1, int(np.ceil(2 * np.max(np.abs(rays)) / self.resolution)))
                samples = origin + np.linspace(0, 1, steps + 1)[:, None, None] * rays
                indices = np.floor((samples - self.minimum) / self.resolution).astype(int)
                indices = np.clip(indices, 0, self.shape - 1)
                self.occupied[tuple(indices.reshape(-1, 3).T)] = False
            self.occupied |= visible

        # Distances to occupied/free cell centers with a half-voxel surface offset.
        occupied = self.occupied if self.static is None else self.occupied | self.static
        if occupied.any() and not occupied.all():
            field = ndimage.distance_transform_edt(~occupied) - 0.5
            interior = ndimage.distance_transform_edt(occupied) - 0.5
            field[occupied] = -interior[occupied]
            field *= self.resolution
        else:
            sign = -1 if occupied.all() else 1
            field = np.full(self.shape, sign * np.linalg.norm(self.shape) * self.resolution)
        tracks = self.track(visible, stamp)
        self.stamp = stamp
        return field.astype(np.float32), tracks

    def track(self, visible, stamp):
        # Track spatially connected returns, omitting tiny clusters and walls.
        labels, _ = ndimage.label(visible, structure=np.ones((3, 3, 3)))
        counts = np.bincount(labels.ravel())
        clusters = []
        for label, region in enumerate(ndimage.find_objects(labels), 1):
            if counts[label] < 3 or counts[label] > 10000:
                continue
            spans = np.array([s.stop - s.start for s in region]) * self.resolution
            if np.linalg.norm(spans) > 1.6:
                continue
            indices = np.argwhere(labels[region] == label) + [s.start for s in region]
            points = self.centers(indices)
            center = points.mean(axis=0)
            radius = np.linalg.norm(points - center, axis=1).max() + math.sqrt(3) * self.resolution / 2
            clusters.append((center, radius))
        tracks = []
        dt = 0 if self.stamp is None else (stamp - self.stamp) * 1.0e-9
        if len(clusters) <= 256 and self.previous and clusters and 0.01 <= dt <= 1.0:
            centers = np.array([c for c, _ in clusters])
            offsets = centers[:, None, :] - np.array([c for c, _ in self.previous])
            distances = np.linalg.norm(offsets, axis=2)
            for i, j in zip(*linear_sum_assignment(distances)):
                velocity = offsets[i, j] / dt
                speed = np.linalg.norm(velocity)
                if (
                    0.06 <= speed <= 2.0
                    and distances[i, j] <= 0.5
                    and abs(clusters[i][1] - self.previous[j][1]) <= 2 * self.resolution
                ):
                    tracks.append((*clusters[i], velocity))
        self.previous = clusters if len(clusters) <= 256 else []
        return tracks


def point(values):
    return Point(x=float(values[0]), y=float(values[1]), z=float(values[2]))


class Mapper(Node):
    def __init__(self):
        super().__init__("local_esdf_mapper")
        param = lambda name, default: self.declare_parameter(name, default).value
        self.grid = LocalGrid(
            param("grid_min", [-2.0, -2.0, -0.5]),
            param("grid_size", [80, 80, 52]),
            param("resolution", 0.05),
            param("update_mode", "snapshot"),
        )
        if param("kitchen_scene", False):
            from kitchen_geometry import static_voxels

            self.grid.static = static_voxels(self.grid)
        self.max_age = param("max_cloud_age", 1.0)
        if not math.isfinite(self.max_age) or self.max_age <= 0:
            raise ValueError("max_cloud_age must be finite and positive")
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.maps = self.create_publisher(LocalEsdf, "mobile_manipulator/esdf", retained)
        self.markers = self.create_publisher(MarkerArray, "mobile_manipulator/online_obstacles", retained)
        self.create_subscription(
            PointCloud2, param("cloud_topic", "/environment/points"), self.cloud, qos_profile_sensor_data
        )

    def cloud(self, msg):
        try:
            stamp = Time.from_msg(msg.header.stamp)
            age = (self.get_clock().now().nanoseconds - stamp.nanoseconds) * 1.0e-9
            if not msg.header.frame_id or stamp.nanoseconds == 0 or not -0.05 <= age <= self.max_age:
                raise ValueError("missing frame or invalid/stale timestamp")
            points = unpack_xyz(msg)
            origin = np.zeros(3)
            if msg.header.frame_id != "world":
                transform = self.tf.lookup_transform("world", msg.header.frame_id, stamp).transform
                q, t = transform.rotation, transform.translation
                origin = np.array([t.x, t.y, t.z])
                points = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply(points) + origin
            # Begin a new map epoch on a ROS clock rewind. Out-of-order
            # messages during a monotonic epoch are rejected by LocalGrid.
            if self.grid.stamp is not None and self.grid.stamp > self.get_clock().now().nanoseconds + 50_000_000:
                self.grid.previous = []
                self.grid.stamp = None
                self.grid.occupied.fill(False)
            field, tracks = self.grid.update(points, origin, stamp.nanoseconds)
        except (ValueError, TransformException) as error:
            self.get_logger().warning(f"Dropped environment cloud: {error}", throttle_duration_sec=2.0)
            return
        m = LocalEsdf()
        m.header.frame_id = "world"
        m.header.stamp = msg.header.stamp
        m.origin = point(self.grid.centers([0, 0, 0]))
        m.resolution = self.grid.resolution
        m.size = self.grid.shape.tolist()
        m.distances = array("f", field.ravel().tobytes())
        for center, radius, velocity in tracks:
            obstacle = MovingObstacle(center=point(center), radius=float(radius))
            obstacle.velocity.x, obstacle.velocity.y, obstacle.velocity.z = map(float, velocity)
            m.moving_obstacles.append(obstacle)
        self.maps.publish(m)
        cube = Marker(header=m.header, ns="occupied", id=0, type=Marker.CUBE_LIST)
        cube.pose.orientation.w = 1.0
        cube.scale.x = cube.scale.y = cube.scale.z = m.resolution
        cube.color.r, cube.color.g, cube.color.a = 0.85, 0.36, 0.8
        cells = np.argwhere(self.grid.occupied)
        # Bound visualization bandwidth independently of the map used for MPC.
        cube.points = [point(p) for p in self.grid.centers(cells[:: max(1, math.ceil(len(cells) / 4000))])]
        arrows = Marker(header=m.header, ns="velocities", id=1, type=Marker.LINE_LIST)
        arrows.pose.orientation.w = 1.0
        arrows.scale.x, arrows.color.b, arrows.color.a = 0.025, 1.0, 1.0
        for center, _, velocity in tracks:
            arrows.points.extend([point(center), point(center + velocity)])
        if not cube.points:
            cube.action = Marker.DELETE
        if not arrows.points:
            arrows.action = Marker.DELETE
        self.markers.publish(MarkerArray(markers=[cube, arrows]))


def main():
    rclpy.init()
    node = Mapper()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
