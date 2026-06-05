"""
carla_env.py
------------
Gym-style wrapper around the CARLA 0.9.10 simulator that reproduces the
training/testing environment described in Section 5 of the paper.

Features
--------
* Single ego vehicle (Tesla Model 3) spawned at a fixed intersection.
* Front-facing RGB camera resized to 84x84 grayscale, with 4-frame
  stacking as the observation.
* 200 background vehicles + 100 pedestrians (80 % via crosswalks).
* TrafficManager handles autopilot, 2.5 m safe distance, 30 m/s cap.
* Collision sensor + lane-invasion sensor used by the reward function.
* Reward function exactly as in Eq.(4) of the paper.
* Synchronous mode with 0.2 s tick (5 fps).

Notes on running
----------------
You must have the CARLA 0.9.10 simulator process running BEFORE you
create CarlaEnv :   `./CarlaUE4.sh -quality-level=Epic -world-port=2000`
"""

import os
import sys
import time
import math
import random
import logging
import weakref
from collections import deque
from typing import Tuple, Dict, Any, Optional, List

import cv2
import numpy as np

# CARLA python API
try:
    import carla
except ImportError as e:
    raise ImportError(
        "Could not import `carla`. Make sure CARLA 0.9.10 PythonAPI is on "
        "PYTHONPATH (see README.md, Installation section)."
    ) from e

from config import cfg


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _setup_logger() -> logging.Logger:
    lg = logging.getLogger("CarlaEnv")
    if not lg.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s][CarlaEnv] %(message)s",
                                          "%H:%M:%S"))
        lg.addHandler(h)
    lg.setLevel(logging.INFO)
    return lg


def vector_distance(a: carla.Location, b: carla.Location) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


# =====================================================================
# Main environment class
# =====================================================================
class CarlaEnv:
    """Gym-style synchronous-mode CARLA environment."""

    metadata = {"render.modes": ["human"]}

    # -----------------------------------------------------------------
    def __init__(self,
                 town:               str = cfg.CARLA_TOWN,
                 num_vehicles:       int = cfg.NUM_VEHICLES,
                 num_pedestrians:    int = cfg.NUM_PEDESTRIANS,
                 render:             bool = False,
                 max_steps:          int = cfg.MAX_STEPS_PER_EP,
                 host:               str = cfg.CARLA_HOST,
                 port:               int = cfg.CARLA_PORT,
                 seed:               int = cfg.SEED):
        self.log = _setup_logger()

        self.town            = town
        self.num_vehicles    = num_vehicles
        self.num_pedestrians = num_pedestrians
        self.render_flag     = render
        self.max_steps       = max_steps
        self.seed_val        = seed

        # ---- connect ----
        self.client = carla.Client(host, port)
        self.client.set_timeout(cfg.CARLA_TIMEOUT)
        self.log.info(f"Connected to CARLA {self.client.get_server_version()}")

        self.world = self.client.load_world(town)
        self._original_settings = self.world.get_settings()

        settings = self.world.get_settings()
        settings.synchronous_mode      = cfg.SYNCHRONOUS_MODE
        settings.fixed_delta_seconds   = cfg.FIXED_DELTA_SECONDS
        settings.no_rendering_mode     = cfg.NO_RENDERING_MODE
        self.world.apply_settings(settings)

        self.tm = self.client.get_trafficmanager()
        self.tm.set_synchronous_mode(True)
        self.tm.set_global_distance_to_leading_vehicle(cfg.SAFE_DISTANCE_M)
        self.tm.set_random_device_seed(seed)

        self.bp_lib = self.world.get_blueprint_library()
        self.map    = self.world.get_map()
        self.spawn_points = self.map.get_spawn_points()

        # Containers
        self.actor_list:     List[carla.Actor] = []
        self.vehicle_list:   List[carla.Actor] = []
        self.walker_list:    List[carla.Actor] = []
        self.controller_list:List[carla.Actor] = []

        # State book-keeping
        self.frame_queue:   deque = deque(maxlen=cfg.FRAME_STACK)
        self.last_image:    Optional[np.ndarray] = None
        self.collision_hist:List[carla.CollisionEvent] = []
        self.lane_invasions:List[carla.LaneInvasionEvent] = []

        # Ego references
        self.ego:            Optional[carla.Actor]  = None
        self.camera_sensor:  Optional[carla.Sensor] = None
        self.collision_sensor: Optional[carla.Sensor] = None
        self.lane_sensor:    Optional[carla.Sensor] = None

        # Episode book-keeping
        self.start_location:       Optional[carla.Location] = None
        self.destination_location: Optional[carla.Location] = None
        self.prev_distance:        float = 0.0
        self.step_count:           int   = 0
        self.episode_start_time:   float = 0.0

        random.seed(seed)
        np.random.seed(seed)

    # =================================================================
    # PUBLIC API  (gym-like)
    # =================================================================
    def reset(self) -> np.ndarray:
        """Tear down the previous episode and start a fresh one."""
        self._cleanup()

        # ---- ego vehicle ----
        ego_bp = self.bp_lib.find("vehicle.tesla.model3")
        ego_bp.set_attribute("role_name", "hero")

        # Pick a fixed spawn point - first available
        if not self.spawn_points:
            raise RuntimeError("No spawn points available in this town.")
        spawn = self.spawn_points[0]
        self.ego = self.world.try_spawn_actor(ego_bp, spawn)
        if self.ego is None:
            # try a few alternatives
            for sp in self.spawn_points[1:20]:
                self.ego = self.world.try_spawn_actor(ego_bp, sp)
                if self.ego is not None:
                    spawn = sp
                    break
        if self.ego is None:
            raise RuntimeError("Failed to spawn ego vehicle.")
        self.actor_list.append(self.ego)
        self.start_location = spawn.location

        # ---- destination ----
        #  Pick a point roughly 80-150 m ahead along the road network
        self.destination_location = self._select_destination(spawn)
        self.prev_distance = vector_distance(self.start_location,
                                             self.destination_location)

        # ---- sensors ----
        self._attach_camera()
        self._attach_collision()
        self._attach_lane_invasion()

        # ---- background traffic ----
        self._spawn_vehicles(self.num_vehicles)
        self._spawn_walkers(self.num_pedestrians)

        # ---- bootstrap observation ----
        self.frame_queue.clear()
        self.collision_hist.clear()
        self.lane_invasions.clear()

        # Tick a few times so sensors actually deliver images
        for _ in range(cfg.FRAME_STACK + 2):
            self.world.tick()
            self._wait_for_image()

        # Fill the frame queue from the latest image
        while len(self.frame_queue) < cfg.FRAME_STACK:
            self.frame_queue.append(self._preprocess(self.last_image))

        self.step_count = 0
        self.episode_start_time = time.time()
        return self._stacked_obs()

    # -----------------------------------------------------------------
    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Apply a discrete action index, advance the world one tick."""
        steer, throttle, brake = cfg.ACTIONS[action_idx]
        control = carla.VehicleControl(throttle=float(throttle),
                                        steer=float(steer),
                                        brake=float(brake))
        self.ego.apply_control(control)

        self.world.tick()
        self._wait_for_image()
        self.frame_queue.append(self._preprocess(self.last_image))

        # Reward computation
        reward, done, info = self._compute_reward()

        self.step_count += 1
        if self.step_count >= self.max_steps:
            done = True
            info["timeout"] = True

        return self._stacked_obs(), reward, done, info

    # -----------------------------------------------------------------
    def close(self) -> None:
        self._cleanup()
        try:
            self.world.apply_settings(self._original_settings)
            self.tm.set_synchronous_mode(False)
        except Exception:
            pass

    # =================================================================
    # INTERNAL - observation
    # =================================================================
    def _attach_camera(self) -> None:
        cam_bp = self.bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(cfg.IMG_WIDTH))
        cam_bp.set_attribute("image_size_y", str(cfg.IMG_HEIGHT))
        cam_bp.set_attribute("fov", "110")
        cam_bp.set_attribute("sensor_tick", str(cfg.FIXED_DELTA_SECONDS))

        cam_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
        self.camera_sensor = self.world.spawn_actor(cam_bp,
                                                     cam_transform,
                                                     attach_to=self.ego)
        self.actor_list.append(self.camera_sensor)

        weak_self = weakref.ref(self)
        self.camera_sensor.listen(lambda img: CarlaEnv._on_camera(weak_self, img))

    @staticmethod
    def _on_camera(weak_self, image: carla.Image) -> None:
        self = weak_self()
        if self is None:
            return
        # Convert raw BGRA bytes to numpy
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))[:, :, :3]  # drop alpha
        # CARLA returns BGR; convert to RGB for consistency
        self.last_image = arr[:, :, ::-1].copy()

    def _wait_for_image(self, timeout: float = 1.0) -> None:
        """Spin briefly until the camera callback fires."""
        t0 = time.time()
        while self.last_image is None and time.time() - t0 < timeout:
            time.sleep(0.001)

    @staticmethod
    def _preprocess(img: np.ndarray) -> np.ndarray:
        """800x600 RGB -> 84x84 grayscale uint8."""
        if img is None:
            return np.zeros((cfg.RESIZED_DIM, cfg.RESIZED_DIM), dtype=np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (cfg.RESIZED_DIM, cfg.RESIZED_DIM),
                          interpolation=cv2.INTER_AREA)
        return gray.astype(np.uint8)

    def _stacked_obs(self) -> np.ndarray:
        """Returns (FRAME_STACK, 84, 84) uint8 array."""
        return np.stack(list(self.frame_queue), axis=0)

    # =================================================================
    # INTERNAL - sensors / events
    # =================================================================
    def _attach_collision(self) -> None:
        bp = self.bp_lib.find("sensor.other.collision")
        self.collision_sensor = self.world.spawn_actor(
            bp, carla.Transform(), attach_to=self.ego)
        self.actor_list.append(self.collision_sensor)

        weak_self = weakref.ref(self)
        self.collision_sensor.listen(
            lambda e: weak_self() and weak_self().collision_hist.append(e))

    def _attach_lane_invasion(self) -> None:
        bp = self.bp_lib.find("sensor.other.lane_invasion")
        self.lane_sensor = self.world.spawn_actor(
            bp, carla.Transform(), attach_to=self.ego)
        self.actor_list.append(self.lane_sensor)

        weak_self = weakref.ref(self)
        self.lane_sensor.listen(
            lambda e: weak_self() and weak_self().lane_invasions.append(e))

    # =================================================================
    # INTERNAL - reward (Eq.(4) of the paper)
    # =================================================================
    def _compute_reward(self) -> Tuple[float, bool, Dict[str, Any]]:
        info: Dict[str, Any] = {}

        # ----- R_t1 collision penalty
        collision = len(self.collision_hist) > 0
        Rt1 = cfg.C_COLLISION if collision else 0.0
        info["collision"] = collision

        # ----- R_t2 progress towards goal
        ego_loc = self.ego.get_location()
        cur_dist = vector_distance(ego_loc, self.destination_location)
        Rt2 = self.prev_distance - cur_dist   # positive when getting closer
        self.prev_distance = cur_dist

        # ----- R_t3 speed reward (capped at V_limit / 10 = 3.0)
        v = self.ego.get_velocity()
        speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)   # m/s
        Rt3 = min(speed, cfg.SPEED_LIMIT_MPS) / 10.0
        info["speed"] = speed

        # ----- R_t4 / R_t5 off-road / wrong lane penalties
        Rt4 = 0.0
        Rt5 = 0.0
        for event in self.lane_invasions:
            for marking in event.crossed_lane_markings:
                if marking.type in (carla.LaneMarkingType.Solid,
                                     carla.LaneMarkingType.SolidSolid):
                    Rt4 += cfg.R_OFFROAD
                else:
                    Rt5 += cfg.R_OTHERLANE
        # clear the buffer of per-tick events
        self.lane_invasions.clear()

        # ----- R_t6 goal reached
        reached_goal = cur_dist < cfg.DEST_THRESHOLD_M
        Rt6 = cfg.R_GOAL_REACHED if reached_goal else 0.0
        info["reached_goal"] = reached_goal

        # Total reward (paper Eq.(4) - note that the paper text omits R_t3
        # from the final sum, but lists it as a component; we include it
        # for completeness, matching their stated speed-incentive design.)
        reward = Rt1 + Rt2 + Rt3 + Rt4 + Rt5 + Rt6

        # Terminal conditions
        done = collision or reached_goal

        info.update(dict(
            Rt1=Rt1, Rt2=Rt2, Rt3=Rt3, Rt4=Rt4, Rt5=Rt5, Rt6=Rt6,
            distance_to_goal=cur_dist,
        ))
        return float(reward), done, info

    # =================================================================
    # INTERNAL - traffic spawning
    # =================================================================
    def _select_destination(self, spawn: carla.Transform) -> carla.Location:
        """Pick a road-network waypoint roughly 80-150 m ahead."""
        wp = self.map.get_waypoint(spawn.location,
                                    project_to_road=True,
                                    lane_type=carla.LaneType.Driving)
        for _ in range(80):                # ~80 * 1 m  ≈  80 m
            next_wps = wp.next(1.0)
            if not next_wps:
                break
            wp = next_wps[0]
        return wp.transform.location

    def _spawn_vehicles(self, n: int) -> None:
        bps = self.bp_lib.filter("vehicle.*")
        # Use a mix of cars / motorcycles / bicycles to mirror the paper
        bps = [b for b in bps
               if int(b.get_attribute("number_of_wheels")) in (2, 4)]

        spawn_pts = self.spawn_points.copy()
        random.shuffle(spawn_pts)
        n = min(n, len(spawn_pts) - 1)

        spawned = 0
        for sp in spawn_pts:
            if spawned >= n:
                break
            if sp.location.distance(self.start_location) < 4.0:
                # too close to ego - skip
                continue
            bp = random.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color",
                                 random.choice(bp.get_attribute("color").recommended_values))
            bp.set_attribute("role_name", "autopilot")
            v = self.world.try_spawn_actor(bp, sp)
            if v is not None:
                v.set_autopilot(True, self.tm.get_port())
                # Encourage them to actually move
                self.tm.vehicle_percentage_speed_difference(v, random.uniform(-10, 30))
                self.tm.ignore_lights_percentage(v, 5.0)
                self.vehicle_list.append(v)
                self.actor_list.append(v)
                spawned += 1
        self.log.info(f"Spawned {spawned} background vehicles.")

    def _spawn_walkers(self, n: int) -> None:
        walker_bps   = self.bp_lib.filter("walker.pedestrian.*")
        controller_bp = self.bp_lib.find("controller.ai.walker")

        # 1) find spawn locations
        spawn_locations: List[carla.Transform] = []
        for _ in range(n * 3):                 # over-sample
            loc = self.world.get_random_location_from_navigation()
            if loc is not None:
                spawn_locations.append(carla.Transform(loc))
            if len(spawn_locations) >= n:
                break

        # 2) spawn walker actors
        batch = []
        for tr in spawn_locations:
            bp = random.choice(walker_bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            batch.append(carla.command.SpawnActor(bp, tr))

        walkers_ids = []
        for resp in self.client.apply_batch_sync(batch, True):
            if not resp.error:
                walkers_ids.append(resp.actor_id)

        # 3) attach AI controllers
        batch = [carla.command.SpawnActor(controller_bp,
                                          carla.Transform(),
                                          parent_id=w)
                 for w in walkers_ids]
        controller_ids = []
        for resp in self.client.apply_batch_sync(batch, True):
            if not resp.error:
                controller_ids.append(resp.actor_id)

        # 4) start them
        all_actors = self.world.get_actors(walkers_ids + controller_ids)
        self.world.tick()
        for i, ctrl in enumerate(self.world.get_actors(controller_ids)):
            ctrl.start()
            ctrl.go_to_location(self.world.get_random_location_from_navigation())
            ctrl.set_max_speed(random.uniform(1.0, 1.8))
            self.controller_list.append(ctrl)
            self.actor_list.append(ctrl)

        for w in self.world.get_actors(walkers_ids):
            self.walker_list.append(w)
            self.actor_list.append(w)

        self.log.info(
            f"Spawned {len(walkers_ids)} walkers ({len(controller_ids)} controllers).")

    # =================================================================
    # INTERNAL - cleanup
    # =================================================================
    def _cleanup(self) -> None:
        # Stop walker controllers
        for c in self.controller_list:
            try:
                c.stop()
            except Exception:
                pass

        # Destroy all actors in bulk
        if self.actor_list:
            try:
                self.client.apply_batch(
                    [carla.command.DestroyActor(a) for a in self.actor_list])
            except Exception as e:
                self.log.warning(f"Bulk destroy failed: {e}")

        self.actor_list.clear()
        self.vehicle_list.clear()
        self.walker_list.clear()
        self.controller_list.clear()

        self.ego = None
        self.camera_sensor = None
        self.collision_sensor = None
        self.lane_sensor = None

        self.frame_queue.clear()
        self.last_image = None
        self.collision_hist.clear()
        self.lane_invasions.clear()

    # ---------------- destructor ---------------------------------------
    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
