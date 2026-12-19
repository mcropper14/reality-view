"""Record driving episodes from CARLA: front RGB camera + applied controls, in synchronous mode.

The ego drives on Traffic Manager autopilot, but every so often we take over with a noisy control for
a second or so. Without that, autopilot data contains almost no "unusual" actions and the world model
learns to ignore the action input.

Start CARLA first, e.g.:   ~/CARLA_0.9.16/CarlaUE4.sh -RenderOffScreen
Then:                      python collect.py
"""
import argparse
import random
import shutil

import carla
import cv2
import numpy as np

from carla_utils import (attach_camera, destroy, get_image, image_to_bgr, load_town, set_async, set_sync,
                         spawn_ego, spawn_npcs, speed_of, weathers)
from common import load_config, resolve


def next_episode_index(out_dir):
    idx = [int(p.name.split("_")[1]) for p in out_dir.glob("ep_*")]
    return max(idx) + 1 if idx else 0


def run_episode(client, world, tm, tm_port, cfg, ep_dir, rng):
    c, cc = cfg["carla"], cfg["collect"]
    sensors, npc_ids, ego = [], [], None
    try:
        wname, weather = rng.choice(weathers())
        world.set_weather(weather)

        ego = spawn_ego(world, c["ego_blueprint"], rng)
        cam, q = attach_camera(world, ego, c["image_size"], c["fov"], c["camera_pos"])
        col = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"),
                                carla.Transform(), attach_to=ego)
        collisions = []
        col.listen(lambda e: collisions.append((e.frame, e.other_actor.type_id)))
        sensors = [cam, col]

        npc_ids = spawn_npcs(client, world, cc["num_npc_vehicles"], tm_port, rng)
        ego.set_autopilot(True, tm_port)
        tm.vehicle_percentage_speed_difference(ego, rng.uniform(-20, 30))  # negative = faster than limit
        tm.auto_lane_change(ego, True)

        for _ in range(cc["warmup_ticks"]):
            get_image(q, world.tick())
        collisions.clear()

        frames_dir = ep_dir / "frames"
        frames_dir.mkdir(parents=True)
        ctrls, speeds, locs, rots = [], [], [], []
        perturb_left, perturb_ctrl, idle = 0, None, 0

        for i in range(cc["frames_per_episode"]):
            if perturb_left == 0 and rng.random() < cc["perturb_prob"]:
                base = ego.get_control()
                ego.set_autopilot(False, tm_port)
                if rng.random() < 0.25:
                    throttle, brake = 0.0, rng.uniform(0.3, 1.0)
                else:
                    throttle, brake = rng.uniform(0.2, 0.8), 0.0
                steer = float(np.clip(base.steer + rng.uniform(-0.3, 0.3), -1, 1))
                perturb_ctrl = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
                perturb_left = rng.randint(*cc["perturb_ticks"])

            if perturb_left > 0:
                ego.apply_control(perturb_ctrl)

            frame = world.tick()
            img = get_image(q, frame)

            # control that produced this frame
            perturbing = perturb_left > 0
            if perturbing:
                applied = perturb_ctrl
                perturb_left -= 1
                if perturb_left == 0:
                    ego.set_autopilot(True, tm_port)
            else:
                applied = ego.get_control()

            cv2.imwrite(str(frames_dir / f"{i:06d}.jpg"), image_to_bgr(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
            tf = ego.get_transform()
            sp = speed_of(ego)
            ctrls.append([applied.steer, applied.throttle, applied.brake])
            speeds.append(sp)
            locs.append([tf.location.x, tf.location.y, tf.location.z])
            rots.append([tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll])

            if collisions:
                print(f"  collision at frame {i} with {collisions[-1][1]}"
                      f"{' during a random takeover' if perturbing else ''}, ending episode")
                break
            idle = idle + 1 if sp < 0.5 else 0
            if idle > cc["max_idle_frames"]:
                print(f"  idle too long at frame {i}, ending episode")
                break

        n = len(ctrls)
        if n < cc["min_frames"]:
            print(f"  only {n} frames, discarding")
            shutil.rmtree(ep_dir)
            return 0
        np.savez(ep_dir / "meta.npz", ctrl=np.array(ctrls, np.float32), speed=np.array(speeds, np.float32),
                 loc=np.array(locs, np.float32), rot=np.array(rots, np.float32),
                 town=world.get_map().name.split("/")[-1], weather=wname, fps=c["fps"])
        return n
    except BaseException:
        if ep_dir.exists():
            shutil.rmtree(ep_dir)
        raise
    finally:
        for s in sensors:
            s.stop()
            s.destroy()
        destroy(client, npc_ids + ([ego.id] if ego is not None else []))
        world.tick()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--towns", nargs="*", help="override town list")
    ap.add_argument("--episodes-per-town", type=int)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", default=None, help="override collect.out_dir (e.g. data/test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    c, cc = cfg["carla"], cfg["collect"]
    towns = args.towns or cc["towns"]
    per_town = args.episodes_per_town or cc["episodes_per_town"]
    rng = random.Random(args.seed)
    out_dir = resolve(args.out_dir or cc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    client = carla.Client(c["host"], c["port"])
    client.set_timeout(c["timeout"])
    world = client.get_world()
    tm = None
    total = 0
    try:
        for ti, town in enumerate(towns):
            set_async(world)
            print(f"Loading {town} ...")
            try:
                world = load_town(client, town)
            except ValueError as e:
                print(f"  skipping: {e}")
                continue
            set_sync(world, c["fps"])
            for _ in range(10):  # let the freshly loaded map settle
                world.tick()
            # A Traffic Manager keeps the road network of the map it was created on, and asking for the
            # same port again returns that same stale instance. So each town gets a fresh TM on its own port,
            # created after the map load; otherwise the ego drives into poles and walls.
            if tm is not None:
                tm.set_synchronous_mode(False)
            tm_port = c["tm_port"] + ti
            tm = client.get_trafficmanager(tm_port)
            tm.set_synchronous_mode(True)
            tm.set_global_distance_to_leading_vehicle(2.5)
            if args.seed is not None:
                tm.set_random_device_seed(args.seed)
            for _ in range(per_town):
                ep_dir = out_dir / f"ep_{next_episode_index(out_dir):05d}_{town}"
                print(f"Recording {ep_dir.name}")
                n = run_episode(client, world, tm, tm_port, cfg, ep_dir, rng)
                total += n
                print(f"  saved {n} frames (total {total})")
    finally:
        if tm is not None:
            tm.set_synchronous_mode(False)
        set_async(world)
    print(f"Done. {total} frames recorded into {out_dir}")


if __name__ == "__main__":
    main()
