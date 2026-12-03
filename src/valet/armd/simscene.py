"""The simulated SO-101 (MuJoCo Menagerie's model) on a table with up to three boxes and a target square, built
with MjSpec so every quantity a sim-to-real fit may change lives in one dataclass. The boxes, their sizes and
colours and the square are set per episode (simtask.py) without rebuilding the model."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if os.uname().sysname == "Darwin" else "egl")

import mujoco


ROOT = Path(__file__).resolve().parents[3]
ARM_XML = ROOT / "sim" / "model" / "so101.xml"
DESK_TEXTURE = ROOT / "SO101" / "textures" / "desk.png"
WRIST_CAMERA = "wrist_cam"
SIDE_CAMERA = "side_cam"
CAMERA_PARTS = ("wrist_camera_lens", "wrist_camera_pcb")
BOXES = 3
FOODS = ("bread", "ham")
TEXTURES = ROOT / "runs" / "sim-textures"
# Spoons taped to the jaws (SceneSpec.spoon_m past the fixed jaw's tip): a flat plate on each.
SPOON_HALF_WIDTH_M = 0.012
SPOON_OVERLAP_M = 0.01
SPOON_RGBA = (0.78, 0.78, 0.8, 1.0)
NEAR_CLIP_M = 0.004
PARKED_XY = (2.0, 2.0)
WHITE = (0.96, 0.96, 0.97, 1.0)


def box_name(i: int) -> str:
    return f"box{i}"


@dataclass(frozen=True)
class BoxSpec:
    x: float = 0.28
    y: float = 0.0
    w: float = 0.06
    d: float = 0.06
    h: float = 0.09
    yaw_deg: float = 0.0
    rgba: tuple[float, float, float, float] = WHITE
    mass_kg: float = 0.03
    friction: float = 0.8
    # A surface from FOODS ("bread", "ham") instead of a plain colour.
    food: str = ""


@dataclass(frozen=True)
class Look:
    """Everything about how the scene renders that a sim-to-real fit may adjust. The wrist camera is
    `python -m valet.armd.simfit`'s fit to the real fixed jaw's outline (jaw IoU 0.16 -> 0.64 over Menagerie's
    mount), held level at roll -90° and looking along the jaws; Menagerie's mount looks 33° below them."""

    arm_rgba: tuple[float, float, float, float] = (0.93, 0.93, 0.91, 1.0)
    arm_glow: float = 0.3
    desk_rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    target_rgba: tuple[float, float, float, float] = (0.15, 0.35, 0.85, 1.0)
    wrist_fovy_deg: float = 83.6
    wrist_pos: tuple[float, float, float] = (0.00831, 0.05303, -0.03891)
    wrist_quat: tuple[float, float, float, float] = (0.977626, -0.203913, -0.044585, -0.026063)
    headlight: float = 0.35
    ambient: float = 0.4
    ceiling_light: float = 0.45


@dataclass(frozen=True)
class SceneSpec:
    """The boxes the model is built with; an episode resizes, recolours and moves them. Boxes past the episode's
    count are parked off the table, out of view. The largest box an episode uses must fit the built size."""

    boxes: tuple[BoxSpec, ...] = (BoxSpec(),)
    target_xy: tuple[float, float] | None = None
    target_size_m: float = 0.07
    look: Look = field(default_factory=Look)
    table_z: float = 0.0
    # Spoons taped to the jaws reach this far past the fixed jaw's tip; 0: none.
    spoon_m: float = 0.0


def build(scene: SceneSpec = SceneSpec()) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    look = scene.look
    for mat in spec.materials:
        if mat.rgba[0] > 0.9 and mat.rgba[2] < 0.2:
            mat.rgba = list(look.arm_rgba)
            mat.emission = look.arm_glow
    for g in spec.geoms:
        if g.name in CAMERA_PARTS:
            g.rgba = [0, 0, 0, 0]
    cam = next(c for c in spec.cameras if c.name == WRIST_CAMERA)
    cam.fovy = look.wrist_fovy_deg
    cam.pos = list(look.wrist_pos)
    cam.quat = list(look.wrist_quat)

    spec.visual.headlight.diffuse = [look.headlight] * 3
    spec.visual.headlight.ambient = [look.ambient] * 3
    spec.visual.headlight.specular = [0, 0, 0]
    spec.visual.quality.shadowsize = 2048

    world = spec.worldbody
    tz = scene.table_z
    if DESK_TEXTURE.is_file():
        spec.add_texture(name="desk", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(DESK_TEXTURE))
        desk = spec.add_material(name="desk", rgba=list(look.desk_rgba), texrepeat=[6, 6], texuniform=True)
        desk.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "desk"
        world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.05], pos=[0, 0, tz], material="desk")
    else:
        world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.05], pos=[0, 0, tz], rgba=[0.59, 0.58, 0.54, 1])
    world.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 1.5, 0.6], pos=[0.9, 0, tz + 0.6],
                   rgba=[0.75, 0.75, 0.73, 1], contype=0, conaffinity=0)
    world.add_light(name="ceiling", pos=[0.3, 0.1, 1.2], dir=[0, 0, -1], diffuse=[look.ceiling_light] * 3, castshadow=True)
    world.add_light(name="window", pos=[-0.4, 0.6, 0.8], dir=[0.5, -0.6, -0.6], diffuse=[look.ceiling_light * 0.5] * 3, castshadow=False)

    s = scene.target_size_m / 2
    target_xy = scene.target_xy or PARKED_XY
    world.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_BOX, size=[s, s, 0.0005], pos=[*target_xy, tz + 0.0005],
                   rgba=list(look.target_rgba), contype=0, conaffinity=0)

    for food in FOODS:
        spec.add_texture(name=food, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(_food_texture(food)))
        mat = spec.add_material(name=food, rgba=[1, 1, 1, 1])
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = food

    for i in range(BOXES):
        b = scene.boxes[i] if i < len(scene.boxes) else BoxSpec(x=PARKED_XY[0] + 0.2 * i, y=PARKED_XY[1])
        yaw = math.radians(b.yaw_deg)
        body = world.add_body(name=box_name(i), pos=[b.x, b.y, tz + b.h / 2], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        body.add_freejoint(name=box_name(i))
        body.add_geom(name=box_name(i), type=mujoco.mjtGeom.mjGEOM_BOX, size=[b.w / 2, b.d / 2, b.h / 2], mass=b.mass_kg,
                      rgba=list(b.rgba), friction=[b.friction, 0.01, 0.001], condim=4, solref=[0.01, 1], **({"material": b.food} if b.food else {}))

    if scene.spoon_m > 0:
        _add_spoons(spec, scene.spoon_m)

    world.add_camera(name=SIDE_CAMERA, pos=[0.28, -0.55, tz + 0.18], xyaxes=[1, 0, 0, 0, 0.3, 1], fovy=55)
    model = spec.compile()
    model.vis.map.znear = NEAR_CLIP_M / model.stat.extent
    return model


def _add_spoons(spec: mujoco.MjSpec, spoon_m: float) -> None:
    """A thin plate on each jaw, in line with it, from SPOON_OVERLAP_M back from its tip to `spoon_m` past it. The fixed
    jaw (body `gripper`) runs along its -z, the moving jaw along its -y; both close along their x."""
    like = spec.geom("fixed_jaw_box4")
    half_len = (spoon_m + SPOON_OVERLAP_M) / 2

    def plate(body: str, name: str, pos: list[float], size: list[float]) -> None:
        g = spec.body(body).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=list(SPOON_RGBA))
        g.friction, g.condim, g.priority, g.solref, g.solimp = like.friction, like.condim, like.priority, like.solref, like.solimp
        g.contype, g.conaffinity, g.group, g.mass = like.contype, like.conaffinity, 0, 0.004

    plate("gripper", "fixed_spoon", [-0.0081, 0.0, -0.101 + SPOON_OVERLAP_M - half_len], [0.001, SPOON_HALF_WIDTH_M, half_len])
    plate("moving_jaw_so101_v1", "moving_spoon", [-0.012, -0.078 + SPOON_OVERLAP_M - half_len, 0.019], [0.001, half_len, SPOON_HALF_WIDTH_M])


def _food_texture(food: str) -> Path:
    """A top-down look for a sandwich layer, drawn once with a fixed seed: bread is pale crumb with darker pores inside a
    brown crust; ham is pink with paler streaks of fat and a darker rim. SAM 3 does not take a flat coloured square
    for bread or ham."""
    path = TEXTURES / f"{food}.png"
    if path.is_file():
        return path
    import numpy as np
    from PIL import Image, ImageFilter

    n = 256
    rng = np.random.default_rng(7 if food == "bread" else 11)
    yy, xx = np.mgrid[0:n, 0:n] / n
    edge = np.minimum.reduce([xx, yy, 1 - xx, 1 - yy])
    noise = np.asarray(Image.fromarray((rng.random((n // 8, n // 8)) * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), float) / 255
    fine = rng.random((n, n))
    if food == "bread":
        crumb = np.array([232, 205, 160]) * (0.9 + 0.12 * noise[..., None]) - 40 * (fine[..., None] > 0.93)
        crust = np.array([150, 95, 45]) * (0.85 + 0.2 * noise[..., None])
        k = np.clip((edge - 0.05) / 0.03, 0, 1)[..., None]
    else:
        streak = (np.sin(18 * (xx + 0.3 * noise)) > 0.92)[..., None]
        crumb = np.where(streak, np.array([248, 210, 212]), np.array([222, 120, 132]) * (0.92 + 0.1 * noise[..., None]))
        crust = np.array([190, 85, 100])
        k = np.clip((edge - 0.02) / 0.02, 0, 1)[..., None]
    img = Image.fromarray(np.clip(k * crumb + (1 - k) * crust, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    TEXTURES.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
