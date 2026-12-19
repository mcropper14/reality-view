"""Small CARLA helpers shared by collect.py and live_view.py."""
import queue
import random

import carla
import numpy as np

WEATHER_NAMES = [
    "ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon", "SoftRainNoon", "MidRainyNoon", "HardRainNoon",
    "ClearSunset", "CloudySunset", "WetSunset", "SoftRainSunset", "ClearNight", "CloudyNight",
]


def weathers():
    return [(n, getattr(carla.WeatherParameters, n)) for n in WEATHER_NAMES if hasattr(carla.WeatherParameters, n)]


def set_sync(world, fps):
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = 1.0 / fps
    world.apply_settings(s)


def set_async(world):
    s = world.get_settings()
    s.synchronous_mode = False
    s.fixed_delta_seconds = None
    world.apply_settings(s)


def load_town(client, name):
    available = {m.split("/")[-1]: m for m in client.get_available_maps()}
    if name not in available:
        raise ValueError(f"{name} not available. Have: {sorted(available)}")
    current = client.get_world().get_map().name.split("/")[-1]
    if current == name:
        return client.get_world()
    return client.load_world(name)


def spawn_ego(world, bp_name, rng=random):
    lib = world.get_blueprint_library()
    try:
        bp = lib.find(bp_name)
    except (IndexError, RuntimeError):
        bp = lib.find("vehicle.lincoln.mkz")
    bp.set_attribute("role_name", "hero")
    sps = world.get_map().get_spawn_points()
    rng.shuffle(sps)
    for sp in sps:
        ego = world.try_spawn_actor(bp, sp)
        if ego is not None:
            return ego
    raise RuntimeError("could not spawn ego vehicle")


def attach_camera(world, ego, size, fov, pos):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(size))
    bp.set_attribute("image_size_y", str(size))
    bp.set_attribute("fov", str(fov))
    tf = carla.Transform(carla.Location(x=pos[0], y=pos[1], z=pos[2]))
    cam = world.spawn_actor(bp, tf, attach_to=ego)
    q = queue.Queue()
    cam.listen(q.put)
    return cam, q


def get_image(q, frame, timeout=10.0):
    """Return the camera image for `frame`, discarding stale ones."""
    while True:
        img = q.get(timeout=timeout)
        if img.frame >= frame:
            return img


def image_to_bgr(img):
    return np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()


def spawn_npcs(client, world, n, tm_port, rng=random):
    # Cars/vans/trucks only: CARLA's autopilot often fails to see motorcycles and bicycles and drives into them.
    lib = [bp for bp in world.get_blueprint_library().filter("vehicle.*")
           if int(bp.get_attribute("number_of_wheels")) == 4]
    sps = world.get_map().get_spawn_points()
    rng.shuffle(sps)
    batch = []
    for sp in sps[:n]:
        bp = rng.choice(lib)
        if bp.has_attribute("color"):
            bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
        bp.set_attribute("role_name", "autopilot")
        batch.append(
            carla.command.SpawnActor(bp, sp).then(carla.command.SetAutopilot(carla.command.FutureActor, True, tm_port))
        )
    return [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]


def destroy(client, actor_ids):
    if actor_ids:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in actor_ids], True)


def speed_of(vehicle):
    v = vehicle.get_velocity()
    return float(np.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2))
