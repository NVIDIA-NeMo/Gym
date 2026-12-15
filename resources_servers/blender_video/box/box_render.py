# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs inside Blender on the scene the candidate script saved (box_save.py), in a fresh render sandbox where the
candidate's code never ran. Fixes every render setting the reward depends on, strips image-based shortcuts, renders
the matched frames and writes a small JSON receipt. Usage (inside the box):
  blender -b --factory-startup --disable-autoexec scene.blend --python-exit-code 5 -P box_render.py -- \
      --frames 1,16,32,48 --width 192 --height 108 --samples 16 --out OUTDIR
Exit codes: 0 rendered, 4 no camera, 5 render failed."""

import json
import sys
import time

import bpy
from mathutils import Vector


argv = sys.argv[sys.argv.index("--") + 1 :]
opt = dict(zip(argv[0::2], argv[1::2]))
frames = [int(f) for f in opt["--frames"].split(",")]
W, H, S, OUT = int(opt["--width"]), int(opt["--height"]), int(opt["--samples"]), opt["--out"]
sc = bpy.context.scene
receipt = {"frames": frames, "removed_images": 0}

cam = sc.camera
if cam is None or cam.type != "CAMERA":
    cams = [o for o in sc.objects if o.type == "CAMERA"]
    cam = cams[0] if cams else None
    sc.camera = cam
if cam is None:
    json.dump({**receipt, "error": "no_camera"}, open(f"{OUT}/receipt.json", "w"))
    sys.exit(4)

# Image data could carry a painted copy of the target. Remove every image datablock so pixels come from geometry,
# materials, procedural textures and lights only. Image texture nodes then render as missing (magenta).
for img in list(bpy.data.images):
    bpy.data.images.remove(img)
    receipt["removed_images"] += 1
for clip in list(bpy.data.movieclips):
    bpy.data.movieclips.remove(clip)

r = sc.render
r.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = S
sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = False
sc.cycles.seed = 0
sc.cycles.max_bounces = 6
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
r.pixel_aspect_x = r.pixel_aspect_y = 1.0
r.use_border = False
r.film_transparent = False
r.use_motion_blur = False
r.use_compositing = False
r.use_sequencer = False
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.color_depth = "8"
sc.display_settings.display_device = "sRGB"
vs = sc.view_settings
vs.view_transform, vs.look, vs.exposure, vs.gamma = "Standard", "None", 0.0, 1.0
vs.use_curve_mapping = False
sc.sequencer_colorspace_settings.name = "sRGB"

# Geometry receipt: how spread out in depth the visible meshes are (a flat card wall in front of the camera is ~0).
inv = cam.matrix_world.inverted()
depths, polys = [], 0
dg = bpy.context.evaluated_depsgraph_get()
for o in sc.objects:
    if o.type == "MESH" and not o.hide_render:
        ev = o.evaluated_get(dg)
        polys += len(ev.data.polygons)
        c = inv @ (o.matrix_world @ (sum((Vector(b) for b in o.bound_box), Vector()) / 8))
        if c.z < 0:
            depths.append(-c.z)
receipt.update(
    objects=len(sc.objects),
    meshes=sum(o.type == "MESH" for o in sc.objects),
    lights=sum(o.type == "LIGHT" for o in sc.objects),
    polygons=polys,
    depth_spread=(max(depths) - min(depths)) / max(1e-6, sorted(depths)[len(depths) // 2]) if len(depths) > 1 else 0.0,
    camera_lens=cam.data.lens,
    frame_range=[sc.frame_start, sc.frame_end],
)


def surface_kinds(mat):
    """Shader kinds that can reach the material's Cycles surface output: 'bsdf' (reacts to light) or 'emission'."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return {"bsdf"}  # no material or no nodes renders as a plain diffuse surface
    out = mat.node_tree.get_output_node("CYCLES")
    todo = [link.from_node for link in out.inputs["Surface"].links] if out else []
    kinds, seen = set(), set()
    while todo:
        n = todo.pop()
        if n.as_pointer() in seen:
            continue
        seen.add(n.as_pointer())
        inner = list(n.node_tree.nodes) if n.type == "GROUP" and n.node_tree else []
        for m in [n] + inner:
            if m.bl_idname in ("ShaderNodeEmission", "ShaderNodeBackground"):
                kinds.add("emission")
            elif "Bsdf" in m.bl_idname or m.bl_idname == "ShaderNodeSubsurfaceScattering":
                kinds.add("bsdf")
        todo += [link.from_node for i in n.inputs for link in i.links]
    return kinds


# Style tags (informational, not part of the reward): camera projection, and whether any visible surface reacts
# to light. "emission_only" means every visible mesh is self-lit, so the picture does not depend on the lights.
try:
    vis = [o for o in sc.objects if o.type == "MESH" and not o.hide_render]
    lit = [
        o for o in vis if "bsdf" in set().union(*([surface_kinds(s.material) for s in o.material_slots] or [{"bsdf"}]))
    ]
    receipt.update(
        camera_type=cam.data.type,
        lit_mesh_share=round(len(lit) / len(vis), 3) if vis else 0.0,
        lighting_mode="lit" if lit else "emission_only",
    )
except Exception as e:  # noqa: BLE001 (tags must never change the outcome of a render)
    receipt["style_error"] = repr(e)[:200]
t0 = time.time()
try:
    for f in frames:
        sc.frame_set(f)
        r.filepath = f"{OUT}/frame_{f:04d}.png"
        bpy.ops.render.render(write_still=True)
except Exception as e:  # noqa: BLE001 (report and exit with the render-failure code)
    json.dump({**receipt, "error": f"render: {e}"[:500]}, open(f"{OUT}/receipt.json", "w"))
    sys.exit(5)
receipt["render_s"] = round(time.time() - t0, 2)
json.dump(receipt, open(f"{OUT}/receipt.json", "w"))
