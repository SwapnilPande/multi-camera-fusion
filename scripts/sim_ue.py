"""Editor-side half of scripts/sim_capture.py: runs inside the RAMMS editor over Python remote execution.

sim_capture.py imports this file into the editor once (sys.modules keeps its state between calls) and calls:
  regenerate(preset, seed)        editor world: switch the WorldGen preset / seed (optional)
  spawn_and_play(cams, exposure)  editor world: one SceneCapture2D per render camera, then start PIE
  setup()                         PIE: pause the game, drop the crowd (the rider stays), measure the robot
  place(rel)                      PIE: attach the captures to the robot at their mounts (UE cm, actor frame)
  run(job)                        PIE: render job["frames"] one per editor tick into job["out"]/raw/<k>/

The game stays paused: the chair is moved kinematically (teleported onto the floor under each path pose),
its arm and gripper (physics-simulated, so not carried by a teleport) are put back at the pose they settled
in. Every capture of a frame happens inside one Python call, so all see the same world state.
Colour: SCS_SCENE_COLOR_HDR (linear, before post) into RGBA16F -> <name>_hdr.exr; the host exposes and tonemaps
(without a persistent view state UE applies no exposure, and 32 view states cost > 12 GB VRAM).
Depth: SCS_SCENE_DEPTH (z-depth, cm) into RGBA32F -> EXR (float32).
"""

import json
import math
import time
import traceback
from pathlib import Path

import unreal as u

TAG = "MCFCap"
S = {}


def _ed():
    return u.get_editor_subsystem(u.UnrealEditorSubsystem)


def _tag(a):
    return next((str(t)[len(TAG) + 1:] for t in a.tags if str(t).startswith(TAG + ":")), None)


def _generator(world=None):
    if world is None:
        actors = u.get_editor_subsystem(u.EditorActorSubsystem).get_all_level_actors()
    else:
        actors = u.GameplayStatics.get_all_actors_of_class(world, u.RammsWorldGenerator)
    return next((a for a in actors if isinstance(a, u.RammsWorldGenerator)), None)  # None: not a WorldGen level


def load():
    """No-op: sim_capture.ue("load") re-imports this file."""


def open_level(path):
    if not _ed().get_editor_world().get_path_name().startswith(path + "."):
        u.EditorLoadingAndSavingUtils.load_map(path)


def regenerate(preset=None, seed=None):
    gen = _generator()
    if gen is None:
        return
    if preset:
        gen.set_editor_property("preset", u.load_asset(f"/RammsWorldGen/Presets/{preset}.{preset}"))
    if seed is not None:
        gen.set_editor_property("seed", int(seed))
    gen.set_editor_property("generate_on_begin_play", False)
    gen.regenerate()


def status():
    gw = _ed().get_game_world()
    gen = _generator(gw)
    return {"generating": bool(gen is not None and gen.is_generating()), "pie": gw is not None,
            "frame": S.get("next"), "error": S.get("error")}


def _post(exposure):
    p = u.PostProcessSettings()
    for k, v in dict(auto_exposure_method=u.AutoExposureMethod.AEM_MANUAL,
                     auto_exposure_apply_physical_camera_exposure=False, auto_exposure_bias=float(exposure),
                     motion_blur_amount=0.0).items():
        p.set_editor_property("override_" + k, True)
        p.set_editor_property(k, v)
    return p


def spawn_and_play(cams, exposure, persist=False):
    """cams: [{name, w, h, fov}] (fov horizontal, deg). persist: keep a view state per capture (temporal
    history, Lumen caches); 32 of them took the restaurant to 23 GB VRAM, so off by default."""
    actors = u.get_editor_subsystem(u.EditorActorSubsystem)
    for a in actors.get_all_level_actors():
        if _tag(a) is not None:
            actors.destroy_actor(a)
    flags = [u.EngineShowFlagsSetting(show_flag_name=n, enabled=False) for n in ("TemporalAA", "MotionBlur")]
    for c in cams:
        a = actors.spawn_actor_from_class(u.SceneCapture2D, u.Vector(0, 0, -10000))
        a.tags = [u.Name(f"{TAG}:{c['name']}")]
        comp = a.get_component_by_class(u.SceneCaptureComponent2D)
        for k, v in dict(capture_every_frame=False, capture_on_movement=False, always_persist_rendering_state=persist,
                         fov_angle=float(c["fov"]), post_process_settings=_post(exposure),
                         post_process_blend_weight=1.0, show_flag_settings=flags).items():
            comp.set_editor_property(k, v)
    u.get_editor_subsystem(u.LevelEditorSubsystem).editor_request_begin_play()


def _axes(rot):
    return [[v.x, v.y, v.z] for v in (rot.get_forward_vector(), rot.get_right_vector(), rot.get_up_vector())]


def _floor(x, y, z0):
    """Floor height (cm) under (x, y), tracing down from z0 + 60, ignoring the robot."""
    hit = u.SystemLibrary.line_trace_single(S["world"], u.Vector(x, y, z0 + 60), u.Vector(x, y, z0 - 300),
                                            u.TraceTypeQuery.TRACE_TYPE_QUERY1, True, S["ignore"],
                                            u.DrawDebugTrace.NONE, True)
    if hit is None:
        return None
    t = hit.to_tuple()  # break_hit_result order
    return t[5].z if t[0] else None  # blocking hit -> impact point


def setup():
    gw = _ed().get_game_world()
    u.GameplayStatics.set_game_paused(gw, True)
    S.clear()
    S["world"] = gw
    for a in u.GameplayStatics.get_all_actors_of_class(gw, u.Actor):
        n = a.get_class().get_name()
        if "CrowdPerson" in n or "CrowdSpawner" in n:
            a.destroy_actor()
    robot = next(p for p in u.GameplayStatics.get_all_actors_of_class(gw, u.Pawn)
                 if p.get_component_by_class(u.KinovaGen3ControllerComponent))
    S["robot"] = robot
    S["caps"] = {_tag(a): a for a in u.GameplayStatics.get_all_actors_of_class(gw, u.SceneCapture2D) if _tag(a)}
    # what rides along (the seated user, BP_CrowdCharacter): part of the chair for the self mask
    S["body"] = [robot] + [a for a in u.GameplayStatics.get_all_actors_of_class(gw, u.Actor)
                           if a.get_attach_parent_actor() == robot and _tag(a) is None
                           and not isinstance(a, (u.Controller, u.PlayerCameraManager))]
    S["ignore"] = S["body"] + list(S["caps"].values())
    T = robot.get_actor_transform()
    Ti = T.inverse()
    S["fix"] = [(c, c.get_world_transform().multiply(Ti)) for c in robot.get_components_by_class(u.SkeletalMeshComponent)
                if c != robot.root_component]
    loc = robot.get_actor_location()
    floor = _floor(loc.x, loc.y, loc.z)
    wrist = next(c for c in robot.get_components_by_class(u.SceneCaptureComponent2D) if c.get_name() == "Gripper_CaptureCamera")
    w = wrist.get_world_transform().multiply(Ti)
    gen = _generator(gw)
    import ramms_worldgen._helpers as H
    info = dict(root=[loc.x, loc.y, loc.z], rot=_axes(robot.get_actor_rotation()), floor=floor,
                height=loc.z - floor if floor is not None else None,
                wrist=dict(loc=[w.translation.x, w.translation.y, w.translation.z], axes=_axes(w.rotation.rotator())),
                arm_joints=list(robot.get_component_by_class(u.KinovaGen3ControllerComponent).get_current_joint_angles()),
                manifest=H.manifest_to_dict(gen) if gen is not None else None, caps=sorted(S["caps"]),
                body=[a.get_class().get_name() for a in S["body"]])
    S["height"] = info["height"]
    return info


def place(rel):
    """rel: name -> {loc: [x,y,z] cm, axes: [F, R, U]} in the robot actor's frame; w, h of each render target."""
    robot = S["robot"]
    S["rts"] = {}
    for name, r in rel.items():
        a = S["caps"][name]
        a.attach_to_actor(robot, "", u.AttachmentRule.KEEP_RELATIVE, u.AttachmentRule.KEEP_RELATIVE,
                          u.AttachmentRule.KEEP_RELATIVE, False)
        F, R, U = (u.Vector(*v) for v in r["axes"])
        a.root_component.set_relative_location_and_rotation(u.Vector(*r["loc"]), u.MathLibrary.make_rotation_from_axes(F, R, U),
                                                            False, True)
        S["rts"][name] = (u.RenderingLibrary.create_render_target2d(S["world"], r["w"], r["h"], u.TextureRenderTargetFormat.RTF_RGBA16F),
                          u.RenderingLibrary.create_render_target2d(S["world"], r["w"], r["h"], u.TextureRenderTargetFormat.RTF_RGBA32F))


def _capture(name, folder, warmup, self_only=False):
    a = S["caps"][name]
    comp = a.get_component_by_class(u.SceneCaptureComponent2D)
    rgb, dep = S["rts"][name]
    if self_only:
        comp.set_editor_property("show_only_actors", S["body"])
        comp.set_editor_property("primitive_render_mode", u.SceneCapturePrimitiveRenderMode.PRM_USE_SHOW_ONLY_LIST)
        comp.set_editor_property("texture_target", dep)
        comp.set_editor_property("capture_source", u.SceneCaptureSource.SCS_SCENE_DEPTH)
        comp.capture_scene()
        u.RenderingLibrary.export_render_target(S["world"], dep, folder, name + "_self.exr")
        comp.set_editor_property("primitive_render_mode", u.SceneCapturePrimitiveRenderMode.PRM_RENDER_SCENE_PRIMITIVES)
        comp.set_editor_property("show_only_actors", [])
        return
    comp.set_editor_property("texture_target", rgb)
    comp.set_editor_property("capture_source", u.SceneCaptureSource.SCS_SCENE_COLOR_HDR)
    for _ in range(1 + warmup):
        comp.capture_scene()
    u.RenderingLibrary.export_render_target(S["world"], rgb, folder, name + "_hdr.exr")
    comp.set_editor_property("texture_target", dep)
    comp.set_editor_property("capture_source", u.SceneCaptureSource.SCS_SCENE_DEPTH)
    comp.capture_scene()
    u.RenderingLibrary.export_render_target(S["world"], dep, folder, name + ".exr")


def _move(x, y, yaw):
    """Put the chair on the floor at (x, y) cm heading yaw deg (UE), tilted to the floor; arm and gripper back on."""
    robot = S["robot"]
    z0 = robot.get_actor_location().z
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    pts = {k: _floor(x + dx * c - dy * s, y + dx * s + dy * c, z0)
           for k, (dx, dy) in dict(f=(40, 0), b=(-40, 0), l=(0, -30), r=(0, 30), c=(0, 0)).items()}
    zc = pts["c"] if pts["c"] is not None else z0 - S["height"]
    p = {k: (v if v is not None else zc) for k, v in pts.items()}
    F = u.Vector(80 * c, 80 * s, p["f"] - p["b"])
    R = u.Vector(-60 * s, 60 * c, p["r"] - p["l"])
    rot = u.MathLibrary.make_rot_from_xy(F, R)
    robot.set_actor_location_and_rotation(u.Vector(x, y, zc + S["height"]), rot, False, True)
    T = robot.get_actor_transform()
    for comp, rel in S["fix"]:
        comp.set_world_transform(rel.multiply(T), False, True)
    return pts


def run(job):
    """job: {out, frames: [[x, y, yaw], ...] (UE cm / deg), warmup, self_frames: [k...], self_cams: [name...]}."""
    S.update(job=job, next=0, error=None)
    if "tick" in S:
        u.unregister_slate_post_tick_callback(S["tick"])
    S["tick"] = u.register_slate_post_tick_callback(_tick)


def _tick(_):
    job, k = S["job"], S["next"]
    if k is None or S.get("busy"):
        return
    if k >= len(job["frames"]):
        u.unregister_slate_post_tick_callback(S.pop("tick"))
        S["next"] = None
        return
    S["busy"] = True
    try:
        t0 = time.time()
        folder = Path(job["out"]) / "raw" / f"{k:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        floor = _move(*job["frames"][k])
        for name in S["caps"]:
            _capture(name, str(folder), job.get("warmup", 1))
        if k in job.get("self_frames", []):
            for name in job.get("self_cams", []):
                _capture(name, str(folder), 0, self_only=True)
        robot = S["robot"]
        loc = robot.get_actor_location()
        cams = {}
        for name, a in S["caps"].items():
            c = a.get_component_by_class(u.SceneCaptureComponent2D)
            cams[name] = dict(loc=[c.get_world_location().x, c.get_world_location().y, c.get_world_location().z],
                              axes=_axes(c.get_world_rotation()))
        rec = dict(k=k, root=[loc.x, loc.y, loc.z], axes=_axes(robot.get_actor_rotation()), floor=floor,
                   cams=cams, seconds=time.time() - t0)
        (folder.parent / f"{k:06d}.json").write_text(json.dumps(rec))
        S["next"] = k + 1
    except Exception:
        S["error"] = traceback.format_exc()
        u.log_error(S["error"])
        u.unregister_slate_post_tick_callback(S.pop("tick"))
        S["next"] = None
    finally:
        S["busy"] = False


def stop():
    if "tick" in S:
        u.unregister_slate_post_tick_callback(S.pop("tick"))
    if _ed().get_game_world() is not None:
        u.get_editor_subsystem(u.LevelEditorSubsystem).editor_request_end_play()
