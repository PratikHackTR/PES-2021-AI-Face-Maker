# -*- coding: utf-8 -*-
"""
Headless Blender 2.79b pipeline script (Python 3.5 compatible).

Usage:
  blender.exe --background --python build_face_pipeline.py -- --job <job.json> --step export_base
  blender.exe --background --python build_face_pipeline.py -- --job <job.json> --step apply_bake_export
"""
import argparse
import json
import os
import sys
import bpy
import bmesh

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import fmdl_helpers as fh


def _parse_args():
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--step', required=True, choices=['export_base', 'apply_bake_export', 'apply_edits_export'])
    return parser.parse_args(argv)


def _load_job(path):
    with open(path, 'r', encoding='utf-8') as fp:
        return json.load(fp)


def _save_job(path, data):
    with open(path, 'w', encoding='utf-8') as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)


def _get_fpk_dir(job):
    fpk_path = job['extracted_fpk_path']
    return os.path.splitext(fpk_path)[0] + '_fpk'


def _import_player_fmdls(fpk_dir):
    face_fmdl = os.path.join(fpk_dir, 'face_high.fmdl')
    hair_fmdl = os.path.join(fpk_dir, 'hair_high.fmdl')
    oral_fmdl = os.path.join(fpk_dir, 'oral.fmdl')

    if os.path.isfile(face_fmdl):
        fh.import_fmdl(face_fmdl, 'Skeleton_Face', 'mesh_id_face', 'face_high', load_textures=False)
        print("Imported face_high.fmdl")
    if os.path.isfile(hair_fmdl):
        fh.import_fmdl(hair_fmdl, 'Skeleton_Hair', 'mesh_id_hair', 'hair_high', load_textures=False)
        print("Imported hair_high.fmdl")
    if os.path.isfile(oral_fmdl):
        fh.import_fmdl(oral_fmdl, 'Skeleton_Oral', 'mesh_id_oral', 'oral_high', load_textures=False)
        print("Imported oral.fmdl")


def _render_ortho_front(face_ob, out_png, size=512):
    """
    Render a clean 512x512 clay-shaded orthographic front view of the PES face mesh
    so face_alignment ALWAYS detects 68 accurate landmarks regardless of UV/beard/mask.
    Returns dict with exact camera bounds and triangulated vertex indices for raycasting.
    """
    import math
    import mathutils

    mw = face_ob.matrix_world
    pts = [mw * v.co for v in face_ob.data.vertices]
    # Focus tightly on the head/face region (exclude very low shoulder/neck flare if present)
    z_all_min = min(p.z for p in pts)
    z_all_max = max(p.z for p in pts)
    # Use upper ~78% of mesh when neck drops way down (e.g. 44849/4522)
    z_span_all = z_all_max - z_all_min
    if z_span_all > 0.28:
        z_focus_min = z_all_max - 0.28
        f_pts = [p for p in pts if p.z >= z_focus_min]
        if len(f_pts) < 100:
            f_pts = pts
    else:
        f_pts = pts

    x_min = min(p.x for p in f_pts)
    x_max = max(p.x for p in f_pts)
    y_min = min(p.y for p in f_pts)
    z_min = min(p.z for p in f_pts)
    z_max = max(p.z for p in f_pts)

    cx = 0.5 * (x_min + x_max)
    cz = 0.5 * (z_min + z_max)
    ortho_scale = max(x_max - x_min, z_max - z_min) * 1.22

    # Build triangulated vertex index list for exact numpy raycasting in core/mesh_fitting.py
    tris_v = []
    for poly in face_ob.data.polygons:
        vs = list(poly.vertices)
        for k in range(1, len(vs) - 1):
            tris_v.append([int(vs[0]), int(vs[k]), int(vs[k + 1])])

    scene = bpy.context.scene
    prev_engine = scene.render.engine
    prev_cam = scene.camera
    prev_res = (scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage)
    prev_hide = [(o, o.hide_render) for o in scene.objects]
    prev_mats = [s.material for s in face_ob.material_slots]

    # Hide everything except primary face mesh so hair/beard/eye occlusion don't confuse detector
    for o in scene.objects:
        o.hide_render = (o != face_ob)

    clay_mat = bpy.data.materials.new(name='__PES_Ortho_Clay__')
    clay_mat.diffuse_color = (0.86, 0.72, 0.62)
    clay_mat.diffuse_intensity = 0.85
    clay_mat.specular_intensity = 0.08
    clay_mat.ambient = 0.25
    clay_mat.use_shadeless = False

    if len(face_ob.material_slots) == 0:
        face_ob.data.materials.append(clay_mat)
    else:
        for s in face_ob.material_slots:
            s.material = clay_mat

    cam_data = bpy.data.cameras.new(name='__PES_Ortho_Cam__')
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.05
    cam_data.clip_end = 5.0
    cam_ob = bpy.data.objects.new(name='__PES_Ortho_Cam__', object_data=cam_data)
    scene.objects.link(cam_ob)
    cam_ob.location = (cx, y_min - 0.80, cz)
    cam_ob.rotation_euler = (math.pi * 0.5, 0.0, 0.0)
    scene.camera = cam_ob

    # Clean 3-point soft front lighting so nose bridge, eyes, lips, and chin read clearly
    lamps = []
    lamp_specs = [
        ('__Ortho_Key__',  (cx + 0.18, y_min - 0.75, cz + 0.22), 1.4, (1.0, 0.98, 0.95)),
        ('__Ortho_Fill__', (cx - 0.22, y_min - 0.70, cz + 0.05), 0.75, (0.94, 0.96, 1.0)),
        ('__Ortho_Bot__',  (cx,        y_min - 0.65, cz - 0.25), 0.35, (1.0, 0.95, 0.92)),
    ]
    for lname, lpos, lenergy, lcol in lamp_specs:
        ld = bpy.data.lights.new(name=lname, type='POINT') if hasattr(bpy.data, 'lights') else bpy.data.lamps.new(name=lname, type='POINT')
        ld.energy = lenergy
        ld.color = lcol
        ld.distance = 2.0
        lo = bpy.data.objects.new(name=lname, object_data=ld)
        scene.objects.link(lo)
        lo.location = lpos
        lo.hide_render = False
        lamps.append((lo, ld))

    scene.render.engine = 'BLENDER_RENDER'
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.alpha_mode = 'SKY'
    if scene.world is None:
        scene.world = bpy.data.worlds.new('__Ortho_World__')
    scene.world.horizon_color = (0.18, 0.18, 0.20)
    scene.render.filepath = out_png

    bpy.ops.render.render(write_still=True)
    print("Rendered ortho front view (%dx%d, scale=%.4f) -> %s" % (size, size, ortho_scale, out_png))

    # Restore scene & clean up temp camera/lamps/material
    scene.camera = prev_cam
    scene.render.engine = prev_engine
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = prev_res
    for o, h in prev_hide:
        o.hide_render = h
    for s, m in zip(face_ob.material_slots, prev_mats):
        s.material = m
    for lo, ld in lamps:
        bpy.data.objects.remove(lo, do_unlink=True)
        bpy.data.lamps.remove(ld)
    bpy.data.objects.remove(cam_ob, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    bpy.data.materials.remove(clay_mat)

    return {
        'image_path': out_png,
        'size': int(size),
        'cx': float(cx),
        'cz': float(cz),
        'ortho_scale': float(ortho_scale),
        'x_min': float(cx - ortho_scale * 0.5),
        'x_max': float(cx + ortho_scale * 0.5),
        'z_min': float(cz - ortho_scale * 0.5),
        'z_max': float(cz + ortho_scale * 0.5),
        'tris_v': tris_v,
    }


def _detect_3d_beard_overlays(face_ob):
    """Detect separate 3D beard/stubble/brow overlay meshes covering the lower face (e.g. 47287 Harry Kane)."""
    detected = []
    mw_f = face_ob.matrix_world
    f_pts = [mw_f * v.co for v in face_ob.data.vertices]
    z_min = min(p.z for p in f_pts)
    z_max = max(p.z for p in f_pts)
    y_front = min(p.y for p in f_pts)

    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob == face_ob or ob.data is None:
            continue
        if len(ob.data.vertices) < 30:
            continue
        mat_names = ' '.join([(s.material.name.lower() if s.material else '') for s in ob.material_slots])
        name_l = ob.name.lower()
        kw_hit = any(k in name_l or k in mat_names for k in ('beard', 'stubble', 'facialhair', 'mustache', 'moustache'))
        mw_o = ob.matrix_world
        pts = [mw_o * v.co for v in ob.data.vertices]
        oy_min = min(p.y for p in pts)
        oz_min = min(p.z for p in pts)
        oz_max = max(p.z for p in pts)
        # Separate overlay mesh sitting directly on lower-front face (chin..nose area)
        overlaps_lower = (oy_min < y_front + 0.065) and (oz_min < z_min + (z_max - z_min) * 0.45) and (oz_max > z_min + (z_max - z_min) * 0.25)
        if kw_hit or (overlaps_lower and 'eye' not in name_l and 'oral' not in name_l and 'hair' not in name_l and len(ob.data.vertices) >= 120):
            detected.append({
                'name': ob.name,
                'verts': int(len(ob.data.vertices)),
                'keyword_match': bool(kw_hit),
            })
            print("[3D_BEARD_WARNING] Detected possible separate 3D beard/overlay mesh: '%s' (%d verts)" % (
                ob.name, len(ob.data.vertices)
            ))
    return detected


def step_export_base(job_path, job):
    fh.clear_scene()
    fpk_dir = _get_fpk_dir(job)
    # Save a pristine backup of base FMDLs once so apply_edits_export NEVER double-deforms
    backup_dir = os.path.join(job['job_dir'], 'base_fmdl_backup')
    if not os.path.isdir(backup_dir):
        import shutil
        os.makedirs(backup_dir)
        for fn in ('face_high.fmdl', 'hair_high.fmdl', 'oral.fmdl', 'face_diff.bin'):
            src = os.path.join(fpk_dir, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(backup_dir, fn))
        print("Saved pristine base FMDL backup -> %s" % backup_dir)

    _import_player_fmdls(fpk_dir)

    face_ob = fh.find_primary_face_mesh()
    mesh = face_ob.data
    mw = face_ob.matrix_world

    # Use world-space coordinates for clean alignment against HRN OBJ
    verts = []
    for v in mesh.vertices:
        wco = mw * v.co
        verts.append([wco.x, wco.y, wco.z])

    edges = [[e.vertices[0], e.vertices[1]] for e in mesh.edges]

    # Detect open boundary vertices (neck/eye/mouth loops) using bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    boundary = [v.index for v in bm.verts if v.is_boundary]
    bm.free()

    # Read TRUE 3D left/right eye centers & vertex indices directly from PES eyelid vertex groups!
    eyelid_left_names = ('skf_eyelid_t_l', 'skf_eyelid_b_l', 'skf_orbicularisoculi_t_l', 'skf_orbicularisoculi_b_l')
    eyelid_right_names = ('skf_eyelid_t_r', 'skf_eyelid_b_r', 'skf_orbicularisoculi_t_r', 'skf_orbicularisoculi_b_r')
    eyelid_l_core_names = ('skf_eyelid_t_l', 'skf_eyelid_b_l')
    eyelid_r_core_names = ('skf_eyelid_t_r', 'skf_eyelid_b_r')

    def _collect_vgroup_indices(ob, names, min_weight=0.15):
        vg_map = {vg.name.lower(): vg.index for vg in ob.vertex_groups}
        target_idxs = set(vg_map[n] for n in names if n in vg_map)
        if not target_idxs:
            return []
        found = []
        for v in ob.data.vertices:
            for g in v.groups:
                if g.group in target_idxs and g.weight >= min_weight:
                    found.append((v.index, g.weight))
                    break
        return found

    l_core = _collect_vgroup_indices(face_ob, eyelid_l_core_names, 0.25)
    r_core = _collect_vgroup_indices(face_ob, eyelid_r_core_names, 0.25)
    l_all = _collect_vgroup_indices(face_ob, eyelid_left_names, 0.10)
    r_all = _collect_vgroup_indices(face_ob, eyelid_right_names, 0.10)

    def _weighted_center(pairs):
        if not pairs:
            return None
        wsum = 0.0
        acc = [0.0, 0.0, 0.0]
        for vi, wt in pairs:
            p = mw * mesh.vertices[vi].co
            acc[0] += p.x * wt
            acc[1] += p.y * wt
            acc[2] += p.z * wt
            wsum += wt
        if wsum <= 1e-8:
            return None
        return [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]

    eyelid_centers_3d = {}
    cl = _weighted_center(l_core if l_core else l_all)
    cr = _weighted_center(r_core if r_core else r_all)
    if cl is not None:
        eyelid_centers_3d['eyeL'] = cl
    if cr is not None:
        eyelid_centers_3d['eyeR'] = cr
    eyelid_vertex_indices = {
        'left': sorted(set(vi for vi, _ in (l_core if l_core else l_all))),
        'right': sorted(set(vi for vi, _ in (r_core if r_core else r_all))),
        'all': sorted(set(vi for vi, _ in (l_all + r_all))),
    }
    print("PES eyelid vertex groups -> L:%d verts, R:%d verts, All:%d verts, centers=%s" % (
        len(eyelid_vertex_indices['left']),
        len(eyelid_vertex_indices['right']),
        len(eyelid_vertex_indices['all']),
        eyelid_centers_3d,
    ))

    # Export triangulated UV->3D mapping data so Python 3.11 can map exact 68 UV landmarks onto 3D verts
    uv_layer = mesh.uv_layers['UVMap'] if 'UVMap' in mesh.uv_layers else (mesh.uv_layers[0] if len(mesh.uv_layers) > 0 else None)
    uv_tris = []
    if uv_layer is not None:
        uv_data = uv_layer.data
        for poly in mesh.polygons:
            n_loop = len(poly.loop_indices)
            if n_loop < 3:
                continue
            li0 = poly.loop_indices[0]
            v0 = mesh.loops[li0].vertex_index
            uv0 = [float(uv_data[li0].uv.x), float(uv_data[li0].uv.y)]
            for k in range(1, n_loop - 1):
                li1 = poly.loop_indices[k]
                li2 = poly.loop_indices[k + 1]
                v1 = mesh.loops[li1].vertex_index
                v2 = mesh.loops[li2].vertex_index
                uv1 = [float(uv_data[li1].uv.x), float(uv_data[li1].uv.y)]
                uv2 = [float(uv_data[li2].uv.x), float(uv_data[li2].uv.y)]
                uv_tris.append({
                    'v': [int(v0), int(v1), int(v2)],
                    'uv': [uv0, uv1, uv2],
                })

    # Render clean orthographic front view for reliable 68-landmark detection on ALL CPK players
    ortho_png = os.path.join(job['job_dir'], 'pes_ortho_front.png')
    ortho_front = _render_ortho_front(face_ob, ortho_png, size=512)
    beard_meshes = _detect_3d_beard_overlays(face_ob)

    payload = {
        'mesh_name': face_ob.name,
        'vertex_count': len(verts),
        'vertices': verts,
        'edges': edges,
        'boundary_vertices': boundary,
        'eyelid_centers_3d': eyelid_centers_3d,
        'eyelid_vertex_indices': eyelid_vertex_indices,
        'uv_tris': uv_tris,
        'ortho_front': ortho_front,
        'detected_3d_beard_meshes': beard_meshes,
    }

    face_diff_path = os.path.join(fpk_dir, 'face_diff.bin')
    centers = fh.read_face_diff_centers(face_diff_path)
    payload.update(centers)

    out_json = os.path.join(job['job_dir'], 'pes_base_export.json')
    with open(out_json, 'w', encoding='utf-8') as fp:
        json.dump(payload, fp)

    job['pes_base_export_json'] = out_json
    _save_job(job_path, job)
    print("Exported base face mesh '%s' (%d verts, %d boundary)" % (face_ob.name, len(verts), len(boundary)))


def _apply_shrinkwrap_to_hrn(face_ob, aligned_hrn_obj_path, shrinkwrap_weights, base_world_coords):
    """
    Import hrn_aligned.obj and apply a masked SHRINKWRAP modifier (NEAREST_SURFACEPOINT)
    onto the PES face mesh so nose, cheeks, brow and jawline truly adopt the HRN shape.
    Removes the temporary vertex group afterward so FMDL bone/weight groups stay untouched.
    """
    import mathutils
    bpy.ops.import_scene.obj(filepath=aligned_hrn_obj_path, axis_forward='Y', axis_up='Z')
    hrn_objs = [o for o in bpy.context.selected_objects if o.type == 'MESH']
    if not hrn_objs:
        raise RuntimeError("Failed to import aligned HRN OBJ: %s" % aligned_hrn_obj_path)
    hrn_ob = hrn_objs[0]

    # Strict guard: never silently bake a black texture from a UV-less mesh
    if len(hrn_ob.data.uv_layers) == 0:
        raise RuntimeError(
            "Imported HRN mesh '%s' has NO UV layers (uv_layers=0)! "
            "Use the UV-mapped hrn_mid_mesh.obj instead of hrn_high_mesh.obj." % aligned_hrn_obj_path
        )
    hrn_ob.data.uv_layers.active_index = 0

    vg_name = '__HRN_Shrinkwrap_Mask__'
    if vg_name in face_ob.vertex_groups:
        face_ob.vertex_groups.remove(face_ob.vertex_groups[vg_name])
    vg = face_ob.vertex_groups.new(name=vg_name)
    for idx, w in enumerate(shrinkwrap_weights):
        if w > 1e-4:
            vg.add([idx], float(w), 'REPLACE')

    scene = bpy.context.scene
    bpy.ops.object.select_all(action='DESELECT')
    face_ob.select = True
    scene.objects.active = face_ob

    mod = face_ob.modifiers.new(name='__HRN_Shrinkwrap__', type='SHRINKWRAP')
    mod.target = hrn_ob
    # Use normal-direction PROJECT (positive+negative, tight limit) instead of NEAREST_SURFACEPOINT
    # so nostril-rim and crease vertices never snap sideways and pile up!
    mod.wrap_method = 'PROJECT'
    mod.use_project_x = False
    mod.use_project_y = False
    mod.use_project_z = False
    mod.use_positive_direction = True
    mod.use_negative_direction = True
    mod.project_limit = 0.018
    mod.vertex_group = vg_name
    mod.use_keep_above_surface = False
    mod.offset = 0.0

    bpy.ops.object.modifier_apply(modifier=mod.name)

    # Gentle masked SMOOTH right after Shrinkwrap removes nostril-rim notch/pinching
    sm_mod = face_ob.modifiers.new(name='__HRN_PostSmooth__', type='SMOOTH')
    sm_mod.factor = 0.45
    sm_mod.iterations = 3
    sm_mod.vertex_group = vg_name
    bpy.ops.object.modifier_apply(modifier=sm_mod.name)

    face_ob.vertex_groups.remove(vg)

    # Outlier spike protection (fixes chin-tip / silhouette single-vertex spikes like 44849 Berghuis!)
    mw = face_ob.matrix_world
    mw_inv = mw.inverted()
    n_v = len(face_ob.data.vertices)
    adj = [[] for _ in range(n_v)]
    for e in face_ob.data.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    clamped_total = 0
    for _pass in range(2):
        dvecs = [mw * face_ob.data.vertices[i].co - mathutils.Vector(base_world_coords[i]) for i in range(n_v)]
        mags = [dv.length for dv in dvecs]
        updates = []
        for i in range(n_v):
            nbs = adj[i]
            if not nbs:
                continue
            avg_dv = mathutils.Vector((0.0, 0.0, 0.0))
            avg_m = 0.0
            for nb in nbs:
                avg_dv += dvecs[nb]
                avg_m += mags[nb]
            inv_n = 1.0 / float(len(nbs))
            avg_dv *= inv_n
            avg_m *= inv_n
            jump = (dvecs[i] - avg_dv).length
            if jump > 0.006 or (avg_m > 1e-4 and mags[i] > 2.5 * avg_m and jump > 0.002):
                updates.append((i, mathutils.Vector(base_world_coords[i]) + avg_dv))
        for i, new_w in updates:
            face_ob.data.vertices[i].co = mw_inv * new_w
        clamped_total += len(updates)
        if not updates:
            break
    if clamped_total > 0:
        face_ob.data.update()
        print("[SPIKE_CLAMP] Clamped %d outlier spike vertex updates after Shrinkwrap." % clamped_total)

    # Measure true final displacement against original base PES vertices
    deltas = []
    delta_vecs = []
    for i, base_co in enumerate(base_world_coords):
        cur_w = mw * face_ob.data.vertices[i].co
        dvec = cur_w - mathutils.Vector(base_co)
        delta_vecs.append(dvec)
        deltas.append(dvec.length)
    mean_d = sum(deltas) / max(len(deltas), 1)
    max_d = max(deltas) if deltas else 0.0
    print("Applied PROJECT SHRINKWRAP + SMOOTH(0.45x3) to '%s' -> true mean_delta=%.5f, max_delta=%.5f" % (
        face_ob.name, mean_d, max_d
    ))
    return hrn_ob, mean_d, max_d, delta_vecs


def _transfer_delta_via_eyelid_mean(
    face_ob,
    base_world_coords,
    delta_vecs,
    eyelid_indices=None,
    k=10,
    eye_left_offset=(0.0, 0.0, 0.0),
    eye_right_offset=(0.0, 0.0, 0.0),
):
    """
    Move eye helper meshes (mesh_id_face_0) rigidly by the EXACT mean displacement vector
    of the corresponding PES eyelid vertex group (skf_eyelid_t_l/b_l for L, skf_eyelid_t_r/b_r for R)
    so eye occlusion/lashes follow the TPS-shifted sockets with ZERO burial or popping!
    Falls back to pure IDW (k=10) for any non-eye helper mesh.
    """
    import mathutils
    kd = mathutils.kdtree.KDTree(len(base_world_coords))
    for i, co in enumerate(base_world_coords):
        kd.insert(mathutils.Vector(co), i)
    kd.balance()

    def _idw_delta(world_pt):
        neighbors = kd.find_n(world_pt, k)
        w_sum = 0.0
        acc = mathutils.Vector((0.0, 0.0, 0.0))
        for _co, idx, dist in neighbors:
            w = 1.0 / max(dist * dist, 1e-8)
            acc += delta_vecs[idx] * w
            w_sum += w
        if w_sum > 0.0:
            return acc / w_sum
        return mathutils.Vector((0.0, 0.0, 0.0))

    def _mean_delta_for_indices(idxs):
        valid = [i for i in idxs if 0 <= i < len(delta_vecs)]
        if not valid:
            return None
        acc = mathutils.Vector((0.0, 0.0, 0.0))
        for i in valid:
            acc += delta_vecs[i]
        return acc / float(len(valid))

    mean_l = None
    mean_r = None
    if eyelid_indices:
        mean_l = _mean_delta_for_indices(eyelid_indices.get('left', []))
        mean_r = _mean_delta_for_indices(eyelid_indices.get('right', []))

    off_l = mathutils.Vector((float(eye_left_offset[0]), float(eye_left_offset[1]), float(eye_left_offset[2])))
    off_r = mathutils.Vector((float(eye_right_offset[0]), float(eye_right_offset[1]), float(eye_right_offset[2])))

    targets = []
    for parent_name in ('MESH_face_parts', 'MESH_face_high'):
        parent = bpy.data.objects.get(parent_name)
        if parent is None:
            continue
        for child in parent.children:
            if child.type == 'MESH' and child.data is not None and child != face_ob:
                if child not in targets:
                    targets.append(child)

    moved_info = []
    for part_ob in targets:
        mw = part_ob.matrix_world
        mw_inv = mw.inverted()
        p_deltas = []
        is_eye = (part_ob.name == 'mesh_id_face_0' or 'eye' in part_ob.name.lower())
        for v in part_ob.data.vertices:
            w_orig = mw * v.co
            if is_eye and (w_orig.x >= 0.0 and mean_l is not None):
                d = mean_l
                nw = w_orig + d + off_l
            elif is_eye and (w_orig.x < 0.0 and mean_r is not None):
                d = mean_r
                nw = w_orig + d + off_r
            else:
                d = _idw_delta(w_orig)
                nw = w_orig + d + ((off_l if w_orig.x >= 0.0 else off_r) if is_eye else mathutils.Vector((0.0, 0.0, 0.0)))
            v.co = mw_inv * nw
            p_deltas.append(d.length)
        part_ob.data.update()
        avg_d = sum(p_deltas) / max(len(p_deltas), 1)
        max_d = max(p_deltas) if p_deltas else 0.0
        mode_lbl = "RIGID EYELID MEAN DELTA" if (is_eye and mean_l is not None and mean_r is not None) else "PURE IDW"
        print("Transferred %s to '%s' (%d verts, mean=%.5f, max=%.5f)" % (
            mode_lbl, part_ob.name, len(p_deltas), avg_d, max_d
        ))
        moved_info.append((part_ob.name, len(p_deltas), avg_d, max_d))

    return _idw_delta, mean_l, mean_r, moved_info


def _replace_and_align_hair_fmdl(donor_hair_fmdl, face_ob):
    """
    Phase 3: Replace current hair_high with a donor player's hair_high.fmdl and gently
    align/scale it to match the deformed head's width & crown height — preserving
    donor vertex order, armature/weight groups, UV layers, and FMDL enums!
    """
    if not donor_hair_fmdl or not os.path.isfile(donor_hair_fmdl):
        return False

    import mathutils
    # Measure current head bounds before swapping hair
    mw_f = face_ob.matrix_world
    f_pts = [mw_f * v.co for v in face_ob.data.vertices]
    f_min_x = min(p.x for p in f_pts)
    f_max_x = max(p.x for p in f_pts)
    f_max_z = max(p.z for p in f_pts)
    f_cx = 0.5 * (f_min_x + f_max_x)
    f_w = max(f_max_x - f_min_x, 1e-4)

    # Remove existing hair_high hierarchy cleanly
    old_hair_root = bpy.data.objects.get('hair_high')
    old_hair_bounds = None
    if old_hair_root is not None:
        to_del = []
        stack = [old_hair_root]
        while stack:
            cur = stack.pop()
            to_del.append(cur)
            for ch in cur.children:
                stack.append(ch)
        h_pts = []
        for ob in to_del:
            if ob.type == 'MESH' and ob.data is not None:
                mw_o = ob.matrix_world
                h_pts.extend([mw_o * v.co for v in ob.data.vertices])
        if h_pts:
            old_hair_bounds = (
                0.5 * (min(p.x for p in h_pts) + max(p.x for p in h_pts)),
                max(p.x for p in h_pts) - min(p.x for p in h_pts),
                max(p.z for p in h_pts),
            )
        for ob in to_del:
            bpy.data.objects.remove(ob, do_unlink=True)

    # Import donor hair_high.fmdl
    fh.import_fmdl(donor_hair_fmdl, 'Skeleton_Hair', 'mesh_id_hair', 'hair_high', load_textures=False)
    new_hair_root = bpy.data.objects.get('hair_high')
    if new_hair_root is None:
        print("WARNING: Failed to import donor hair_high.fmdl: %s" % donor_hair_fmdl)
        return False

    # Collect donor hair vertices to compute gentle proportional fit
    donor_meshes = []
    stack = [new_hair_root]
    while stack:
        cur = stack.pop()
        if cur.type == 'MESH' and cur.data is not None:
            donor_meshes.append(cur)
        for ch in cur.children:
            stack.append(ch)

    if donor_meshes and old_hair_bounds is not None:
        d_pts = []
        for ob in donor_meshes:
            mw_o = ob.matrix_world
            d_pts.extend([mw_o * v.co for v in ob.data.vertices])
        if d_pts:
            d_cx = 0.5 * (min(p.x for p in d_pts) + max(p.x for p in d_pts))
            d_w = max(max(p.x for p in d_pts) - min(p.x for p in d_pts), 1e-4)
            d_top = max(p.z for p in d_pts)
            o_cx, o_w, o_top = old_hair_bounds
            sx = max(0.85, min(1.18, o_w / d_w))
            dz = max(-0.025, min(0.025, (o_top - d_top)))
            dx = (o_cx - d_cx) if abs(o_cx - d_cx) < 0.02 else (f_cx - d_cx)
            for ob in donor_meshes:
                mw_o = ob.matrix_world
                mw_inv = mw_o.inverted()
                for v in ob.data.vertices:
                    wp = mw_o * v.co
                    nx = f_cx + (wp.x - d_cx) * sx + (dx * 0.5)
                    ny = wp.y
                    nz = wp.z + dz
                    v.co = mw_inv * mathutils.Vector((nx, ny, nz))
                ob.data.update()
            print("Transferred & aligned donor hair_high.fmdl (scale_x=%.3f, dz=%.4f, head_w=%.4f)" % (sx, dz, f_w))
    return True


def _export_preview_objs(job_dir, face_ob):
    """Export lightweight preview OBJs for the GUI 3D Preview & Mini Editor."""
    preview_dir = os.path.join(job_dir, 'preview_3d')
    if not os.path.isdir(preview_dir):
        os.makedirs(preview_dir)

    def _dump(ob, fname):
        if ob is None or ob.type != 'MESH':
            return
        bpy.ops.object.select_all(action='DESELECT')
        ob.select = True
        bpy.context.scene.objects.active = ob
        out_p = os.path.join(preview_dir, fname)
        bpy.ops.export_scene.obj(
            filepath=out_p,
            use_selection=True,
            use_materials=False,
            use_uvs=True,
            use_normals=True,
            use_vertex_groups=False,
            keep_vertex_order=True,
            axis_forward='Y',
            axis_up='Z',
        )

    _dump(face_ob, 'preview_head.obj')
    eye_part = bpy.data.objects.get('mesh_id_face_0')
    if eye_part is not None and eye_part != face_ob:
        _dump(eye_part, 'preview_eye_parts.obj')
    hair_parent = bpy.data.objects.get('MESH_hair_high')
    if hair_parent is not None:
        hair_meshes = [c for c in hair_parent.children if c.type == 'MESH' and c.data is not None]
        if hair_meshes:
            bpy.ops.object.select_all(action='DESELECT')
            for hm in hair_meshes:
                hm.select = True
            bpy.context.scene.objects.active = hair_meshes[0]
            bpy.ops.export_scene.obj(
                filepath=os.path.join(preview_dir, 'preview_hair.obj'),
                use_selection=True,
                use_materials=False,
                use_uvs=True,
                use_normals=True,
                axis_forward='Y',
                axis_up='Z',
            )
    print("Exported 3D preview OBJs -> %s" % preview_dir)


def _bake_hrn_texture_to_pes_uv(face_ob, hrn_ob, hrn_tex_path, out_bake_png, size=1024):
    """
    Selected-to-Active unlit albedo + tangent-space normal transfer from already-imported
    hrn_ob onto PES face UVMap using Cycles bake.
    """
    hrn_ob.data.uv_layers.active_index = 0
    hrn_uv_name = hrn_ob.data.uv_layers[0].name
    print("Verified HRN mesh UV layer: '%s' (%d verts, %d polys)" % (
        hrn_uv_name, len(hrn_ob.data.vertices), len(hrn_ob.data.polygons)
    ))

    scene = bpy.context.scene
    # Ensure hrn_ob normals point consistently outward for clean ray hits
    bpy.ops.object.select_all(action='DESELECT')
    hrn_ob.select = True
    scene.objects.active = hrn_ob
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')

    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 1
    scene.cycles.use_adaptive_sampling = False
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.use_cage = False
    scene.render.bake.use_clear = True
    scene.render.bake.margin = 16
    scene.render.bake.cage_extrusion = 0.045

    hrn_img = bpy.data.images.load(hrn_tex_path, check_existing=True)

    # Source material: UV Map -> Image Texture -> Emission -> Material Output
    hrn_mat = bpy.data.materials.new(name='HRN_Bake_Source_Mat')
    hrn_mat.use_nodes = True
    hrn_nt = hrn_mat.node_tree
    hrn_nt.nodes.clear()
    n_uv = hrn_nt.nodes.new('ShaderNodeUVMap')
    n_uv.uv_map = hrn_uv_name
    n_tex = hrn_nt.nodes.new('ShaderNodeTexImage')
    n_tex.image = hrn_img
    n_emit = hrn_nt.nodes.new('ShaderNodeEmission')
    n_out = hrn_nt.nodes.new('ShaderNodeOutputMaterial')
    hrn_nt.links.new(n_uv.outputs['UV'], n_tex.inputs['Vector'])
    hrn_nt.links.new(n_tex.outputs['Color'], n_emit.inputs['Color'])
    hrn_nt.links.new(n_emit.outputs['Emission'], n_out.inputs['Surface'])

    hrn_ob.data.materials.clear()
    hrn_ob.data.materials.append(hrn_mat)
    for poly in hrn_ob.data.polygons:
        poly.material_index = 0

    # Target RGBA bake image (alpha=0 means uncovered by HRN)
    bake_img = bpy.data.images.new(name='PES_HRN_Raw_Bake', width=size, height=size, alpha=True)
    bake_img.generated_color = (0.0, 0.0, 0.0, 0.0)

    # Temporarily attach an active Image Texture node to every material on face_ob
    temp_nodes = []
    mesh = face_ob.data
    if 'UVMap' in mesh.uv_layers:
        mesh.uv_layers.active = mesh.uv_layers['UVMap']
    for slot in face_ob.material_slots:
        mat = slot.material
        if mat is None:
            continue
        prev_use_nodes = mat.use_nodes
        mat.use_nodes = True
        nt = mat.node_tree
        node = nt.nodes.new('ShaderNodeTexImage')
        node.image = bake_img
        for n in nt.nodes:
            n.select = False
        node.select = True
        nt.nodes.active = node
        temp_nodes.append((mat, nt, node, prev_use_nodes))

    bpy.ops.object.select_all(action='DESELECT')
    hrn_ob.select = True
    face_ob.select = True
    scene.objects.active = face_ob

    print("Running Cycles Selected-to-Active EMIT bake (%dx%d, uv_layers=%d)..." % (
        size, size, len(hrn_ob.data.uv_layers)
    ))
    bpy.ops.object.bake(type='EMIT')

    bake_img.filepath_raw = out_bake_png
    bake_img.file_format = 'PNG'
    bake_img.save()
    print("Saved raw bake texture -> %s" % out_bake_png)

    # IMPORTANT: face_nrm.ftex bake & overwrite is DISABLED to preserve Fox Engine's
    # original base normal map and prevent black/sooty shading in-game.

    # Restore target materials and clean up temp HRN object/nodes
    for mat, nt, node, prev_use_nodes in temp_nodes:
        nt.nodes.remove(node)
        mat.use_nodes = prev_use_nodes
    bpy.data.objects.remove(hrn_ob, do_unlink=True)
    bpy.data.materials.remove(hrn_mat)
    bpy.data.images.remove(bake_img)
    return None


def _apply_head_scale(face_ob, head_scale, face_diff_path=None):
    """
    Proportionally scale head + ALL face_high/hair_high/oral_high meshes around the
    EYE-MOUTH HEAD CENTER pivot (z ~ 1.65, NOT the bottom of the neck!).
    Keeping the pivot centered between eyes and mouth ensures that PES 2021's default
    engine eyeballs and teeth stay locked to their original skeleton bone height instead
    of dropping into the throat when head_scale > 100%!
    """
    s = float(head_scale)
    if abs(s - 1.0) < 1e-4:
        return
    s = max(0.85, min(1.20, s))
    import mathutils

    mw_f = face_ob.matrix_world
    pts = [mw_f * v.co for v in face_ob.data.vertices]
    z_min = min(p.z for p in pts)
    z_max = max(p.z for p in pts)
    z_span = max(z_max - z_min, 1e-4)

    # Read original eye/mouth centers ONLY if they are in world head space (z inside [z_min, z_max]).
    # Some PES face_diff.bin files store tiny local deltas (~0.0002) instead of world coords!
    orig_centers = fh.read_face_diff_centers(face_diff_path) if (face_diff_path and os.path.isfile(face_diff_path)) else {}
    eye_l = orig_centers.get('eyeL_center')
    eye_r = orig_centers.get('eyeR_center')
    mouth = orig_centers.get('mouth_center')

    use_diff_pivot = False
    if eye_l and eye_r and mouth:
        eye_z = 0.5 * (float(eye_l[2]) + float(eye_r[2]))
        mouth_z = float(mouth[2])
        if z_min < mouth_z < eye_z < z_max:
            eye_y = 0.5 * (float(eye_l[1]) + float(eye_r[1]))
            pivot = mathutils.Vector((0.0, eye_y, 0.5 * (eye_z + mouth_z)))
            use_diff_pivot = True

    if not use_diff_pivot:
        # Try PES eyelid vertex groups (guaranteed exact world coords) or fallback ~62% up head
        vg_map = {vg.name.lower(): vg.index for vg in face_ob.vertex_groups}
        eye_idxs = set(vg_map[n] for n in ('skf_eyelid_t_l', 'skf_eyelid_b_l', 'skf_eyelid_t_r', 'skf_eyelid_b_r') if n in vg_map)
        eye_pts = []
        if eye_idxs:
            for v in face_ob.data.vertices:
                for g in v.groups:
                    if g.group in eye_idxs and g.weight >= 0.25:
                        eye_pts.append(mw_f * v.co)
                        break
        if eye_pts:
            eye_y = sum(p.y for p in eye_pts) / len(eye_pts)
            eye_z = sum(p.z for p in eye_pts) / len(eye_pts)
            pivot = mathutils.Vector((0.0, eye_y, eye_z - 0.036))
        else:
            pivot_z = z_min + 0.62 * z_span
            pivot_y = min(p.y for p in pts) + 0.04
            pivot = mathutils.Vector((0.0, pivot_y, pivot_z))

    # Tight falloff strictly at the bottom neck seam so the head stays welded to the body
    neck_z = z_min + 0.12 * z_span
    ramp = max(0.035, 0.12 * z_span)

    def _scale_pt(p, w=1.0):
        eff = 1.0 + (s - 1.0) * w
        return pivot + (p - pivot) * eff

    # Primary face mesh with tight lower-neck falloff (chin/mouth/eyes = 100% full scale around eye-mouth pivot)
    mw_inv = mw_f.inverted()
    for v in face_ob.data.vertices:
        wp = mw_f * v.co
        t = max(0.0, min(1.0, (wp.z - neck_z) / ramp))
        w = t * t * (3.0 - 2.0 * t)
        if w > 1e-5:
            v.co = mw_inv * _scale_pt(wp, w)
    face_ob.data.update()

    # Recursively scale ALL helper meshes under face_high, hair_high, AND oral_high (teeth/tongue/mouth!)
    scaled_objs = []
    visited = set([face_ob.name])
    for root_name in ('face_high', 'hair_high', 'oral_high', 'MESH_face_parts', 'MESH_face_high', 'MESH_hair_high', 'MESH_oral_high'):
        root_ob = bpy.data.objects.get(root_name)
        if root_ob is None:
            continue
        stack = [root_ob]
        while stack:
            cur = stack.pop()
            for ch in cur.children:
                stack.append(ch)
            if cur.type != 'MESH' or cur.data is None or cur.name in visited:
                continue
            visited.add(cur.name)
            mw_o = cur.matrix_world
            mw_o_inv = mw_o.inverted()
            for v in cur.data.vertices:
                wp = mw_o * v.co
                v.co = mw_o_inv * _scale_pt(wp, 1.0)
            cur.data.update()
            scaled_objs.append(cur.name)

    # Guard face_diff.bin eye/mouth vertical drift strictly within |dz| < 0.008 m
    # (only when face_diff.bin actually stores world-space coordinates!)
    if use_diff_pivot and face_diff_path and os.path.isfile(face_diff_path) and orig_centers:
        scaled = {}
        max_dz = 0.0
        for k, v in orig_centers.items():
            p0 = mathutils.Vector(v)
            p = _scale_pt(p0, 1.0)
            dz = p.z - p0.z
            if abs(dz) > 0.008:
                p.z = p0.z + (0.008 if dz > 0.0 else -0.008)
            max_dz = max(max_dz, abs(p.z - p0.z))
            scaled[k] = [p.x, p.y, p.z]
        if scaled:
            fh.write_face_diff_centers(face_diff_path, scaled)
        print("[HEAD_SCALE] Scaled face + %d meshes (%s) by %.1f%% around EYE-MOUTH pivot=(%.4f, %.4f, %.4f), face_diff max|dz|=%.5fm" % (
            len(scaled_objs), ', '.join(sorted(scaled_objs)), s * 100.0, pivot.x, pivot.y, pivot.z, max_dz
        ))
    else:
        print("[HEAD_SCALE] Scaled face + %d meshes (%s) by %.1f%% around EYE-MOUTH pivot=(%.4f, %.4f, %.4f)" % (
            len(scaled_objs), ', '.join(sorted(scaled_objs)), s * 100.0, pivot.x, pivot.y, pivot.z
        ))


def step_apply_bake_export(job_path, job):
    fh.clear_scene()
    fpk_dir = _get_fpk_dir(job)
    # Save a pristine backup of base FMDLs once so apply_edits_export NEVER double-deforms
    backup_dir = os.path.join(job['job_dir'], 'base_fmdl_backup')
    if not os.path.isdir(backup_dir):
        import shutil
        os.makedirs(backup_dir)
        for fn in ('face_high.fmdl', 'hair_high.fmdl', 'oral.fmdl', 'face_diff.bin'):
            src = os.path.join(fpk_dir, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(backup_dir, fn))
        print("Saved pristine base FMDL backup -> %s" % backup_dir)

    _import_player_fmdls(fpk_dir)

    with open(job['pes_fitted_vertices_json'], 'r', encoding='utf-8') as fp:
        fit_data = json.load(fp)

    face_ob = fh.find_primary_face_mesh()
    mesh = face_ob.data
    new_verts = fit_data['vertices']

    if len(new_verts) != len(mesh.vertices):
        raise RuntimeError(
            "Vertex count mismatch! Expected %d, got %d" % (len(mesh.vertices), len(new_verts))
        )

    # Capture original base world-space coordinates for true displacement reporting
    mw = face_ob.matrix_world
    base_world_coords = [tuple(mw * v.co) for v in mesh.vertices]

    # Transform TPS-fitted world-space coordinates back to mesh local space
    mw_inv = mw.inverted()
    for i, coord in enumerate(new_verts):
        local_co = mw_inv * bpy.context.scene.cursor_location.__class__(coord)
        mesh.vertices[i].co = local_co
    mesh.update()
    print("Applied %d TPS-fitted vertex coordinates to '%s' (topology & weights preserved)." % (len(new_verts), face_ob.name))

    # Apply masked SHRINKWRAP + gentle post-SMOOTH directly onto hrn_aligned.obj
    aligned_hrn_obj = fit_data['aligned_hrn_obj']
    sw_weights = fit_data.get('shrinkwrap_weights')
    if sw_weights is None or len(sw_weights) != len(mesh.vertices):
        sw_weights = [0.0] * len(mesh.vertices)
    hrn_ob, true_mean_d, true_max_d, delta_vecs = _apply_shrinkwrap_to_hrn(
        face_ob, aligned_hrn_obj, sw_weights, base_world_coords
    )
    job['true_mean_delta'] = true_mean_d
    job['true_max_delta'] = true_max_d

    # Propagate exact eyelid vertex-group rigid mean delta to mesh_id_face_0 & face_diff.bin
    off_l = job.get('eye_left_offset') or job.get('eye_user_offset', [0.0, 0.0, 0.0])
    off_r = job.get('eye_right_offset') or job.get('eye_user_offset', [0.0, 0.0, 0.0])
    eyelid_indices = fit_data.get('eyelid_vertex_indices')
    idw_fn, mean_l, mean_r, _moved_info = _transfer_delta_via_eyelid_mean(
        face_ob, base_world_coords, delta_vecs, eyelid_indices=eyelid_indices,
        k=10, eye_left_offset=off_l, eye_right_offset=off_r
    )

    # Update face_diff.bin eye/mouth positions using exact rigid eyelid mean delta
    face_diff_path = os.path.join(fpk_dir, 'face_diff.bin')
    if os.path.isfile(face_diff_path):
        import mathutils
        orig_centers = fh.read_face_diff_centers(face_diff_path)
        shifted_targets = {}
        for key in ('eyeL_center', 'eyeR_center', 'mouth_center'):
            if key in orig_centers:
                p0 = mathutils.Vector(orig_centers[key])
                if key == 'eyeL_center':
                    d = mean_l if mean_l is not None else idw_fn(p0)
                    shifted_targets[key] = [p0.x + d.x + off_l[0], p0.y + d.y + off_l[1], p0.z + d.z + off_l[2]]
                elif key == 'eyeR_center':
                    d = mean_r if mean_r is not None else idw_fn(p0)
                    shifted_targets[key] = [p0.x + d.x + off_r[0], p0.y + d.y + off_r[1], p0.z + d.z + off_r[2]]
                else:
                    d = idw_fn(p0)
                    shifted_targets[key] = list(p0 + d)
        if shifted_targets:
            fh.write_face_diff_centers(face_diff_path, shifted_targets)
            print("Updated face_diff.bin eye/mouth positions via eyelid mean delta.")

    # Bake HRN texture + tangent-space normal map onto PES UVMap
    raw_bake_png = os.path.join(job['job_dir'], 'pes_raw_bake.png')
    hrn_tex_png = job['hrn_texture_png']
    raw_nrm_png = _bake_hrn_texture_to_pes_uv(face_ob, hrn_ob, hrn_tex_png, raw_bake_png, size=1024)
    job['pes_raw_bake_png'] = raw_bake_png
    job['pes_raw_normal_png'] = raw_nrm_png

    # Phase 3: Replace & align donor hair_high.fmdl if user selected a hair source player
    donor_hair = job.get('hair_override_fmdl')
    if donor_hair and os.path.isfile(donor_hair):
        _replace_and_align_hair_fmdl(donor_hair, face_ob)

    # Optional proportional Head Scale (neck boundary fixed!)
    head_scale = float(job.get('head_scale', 1.0) or 1.0)
    if abs(head_scale - 1.0) > 1e-4:
        _apply_head_scale(face_ob, head_scale, face_diff_path=face_diff_path)

    # Relink texture directories to target Player ID
    relinked = fh.relink_texture_directories(job['target_player_id'])
    print("Relinked %d texture slot directories to player ID %s." % (relinked, job['target_player_id']))

    # Save .blend file for "Open in Blender 2.79b" manual sculpting
    blend_path = os.path.join(job['job_dir'], 'scene.blend')
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    job['blender_scene_path'] = blend_path

    # Export lightweight preview OBJs for GUI 3D Preview & Mini Editor
    _export_preview_objs(job['job_dir'], face_ob)

    # Also save final deformed world vertices so GUI Mini Editor edits the exact post-Shrinkwrap mesh
    mw_final = face_ob.matrix_world
    final_world = [list(mw_final * v.co) for v in face_ob.data.vertices]
    fit_data['vertices'] = final_world
    fit_data['post_shrinkwrap_vertices'] = final_world
    with open(job['pes_fitted_vertices_json'], 'w', encoding='utf-8') as fp:
        json.dump(fit_data, fp)

    # Export FMDL files back to face_fpk/
    face_fmdl = os.path.join(fpk_dir, 'face_high.fmdl')
    hair_fmdl = os.path.join(fpk_dir, 'hair_high.fmdl')
    oral_fmdl = os.path.join(fpk_dir, 'oral.fmdl')

    if 'face_high' in bpy.data.objects and os.path.isfile(face_fmdl):
        fh.export_fmdl(face_fmdl, 'mesh_id_face', 'face_high')
        print("Exported face_high.fmdl")
    if 'hair_high' in bpy.data.objects and os.path.isfile(hair_fmdl):
        fh.export_fmdl(hair_fmdl, 'mesh_id_hair', 'hair_high')
        print("Exported hair_high.fmdl")
    if 'oral_high' in bpy.data.objects and os.path.isfile(oral_fmdl):
        fh.export_fmdl(oral_fmdl, 'mesh_id_oral', 'oral_high')
        print("Exported oral.fmdl")

    _save_job(job_path, job)
    print("Blender apply_bake_export step completed successfully.")


def step_apply_edits_export(job_path, job):
    """
    Fast export path for the GUI 3D Mini Editor:
    Skips HRN, Shrinkwrap & texture bake! Only applies the user's edited vertex positions
    from pes_fitted_vertices.json + eye_user_offset, updates MESH_face_parts / face_diff.bin,
    saves scene.blend + preview OBJs, and exports FMDL files in ~3 seconds.
    """
    import mathutils
    fh.clear_scene()
    fpk_dir = _get_fpk_dir(job)
    backup_dir = os.path.join(job['job_dir'], 'base_fmdl_backup')
    src_dir = backup_dir if os.path.isdir(backup_dir) else fpk_dir
    _import_player_fmdls(src_dir)

    with open(job['pes_fitted_vertices_json'], 'r', encoding='utf-8') as fp:
        fit_data = json.load(fp)

    face_ob = fh.find_primary_face_mesh()
    mesh = face_ob.data
    new_verts = fit_data['vertices']
    if len(new_verts) != len(mesh.vertices):
        raise RuntimeError("Vertex count mismatch! Expected %d, got %d" % (len(mesh.vertices), len(new_verts)))

    mw = face_ob.matrix_world
    base_world_coords = [tuple(mw * v.co) for v in mesh.vertices]
    mw_inv = mw.inverted()

    # Safety validation BEFORE mutating any mesh or overwriting FMDL
    delta_vecs = []
    max_d = 0.0
    for i, coord in enumerate(new_verts):
        nv = mathutils.Vector(coord)
        d = nv - mathutils.Vector(base_world_coords[i])
        delta_vecs.append(d)
        if d.length > max_d:
            max_d = d.length
    if max_d >= 0.15:
        raise RuntimeError(
            "ABORTED FMDL overwrite: unsafe vertex displacement detected (max_delta=%.5f >= 0.15)!" % max_d
        )

    prev_snapshot = fit_data.get('post_shrinkwrap_vertices')
    if prev_snapshot is not None and len(prev_snapshot) == len(new_verts):
        edit_max = max(
            (mathutils.Vector(new_verts[i]) - mathutils.Vector(prev_snapshot[i])).length
            for i in range(len(new_verts))
        )
    else:
        edit_max = max_d
    print("Validated apply_edits_export: max_delta_vs_base=%.5f, max_edit_delta=%.5f" % (max_d, edit_max))

    for i, coord in enumerate(new_verts):
        mesh.vertices[i].co = mw_inv * mathutils.Vector(coord)
    mesh.update()

    off_l = job.get('eye_left_offset') or job.get('eye_user_offset', [0.0, 0.0, 0.0])
    off_r = job.get('eye_right_offset') or job.get('eye_user_offset', [0.0, 0.0, 0.0])
    eyelid_indices = fit_data.get('eyelid_vertex_indices')
    idw_fn, mean_l, mean_r, _ = _transfer_delta_via_eyelid_mean(
        face_ob, base_world_coords, delta_vecs, eyelid_indices=eyelid_indices,
        k=10, eye_left_offset=off_l, eye_right_offset=off_r
    )

    face_diff_path = os.path.join(fpk_dir, 'face_diff.bin')
    orig_diff_path = os.path.join(backup_dir, 'face_diff.bin') if os.path.isfile(os.path.join(backup_dir, 'face_diff.bin')) else face_diff_path
    if os.path.isfile(orig_diff_path):
        import shutil
        if orig_diff_path != face_diff_path:
            shutil.copy2(orig_diff_path, face_diff_path)
        orig_centers = fh.read_face_diff_centers(face_diff_path)
        shifted_targets = {}
        for key in ('eyeL_center', 'eyeR_center', 'mouth_center'):
            if key in orig_centers:
                p0 = mathutils.Vector(orig_centers[key])
                if key == 'eyeL_center':
                    d = mean_l if mean_l is not None else idw_fn(p0)
                    shifted_targets[key] = [p0.x + d.x + off_l[0], p0.y + d.y + off_l[1], p0.z + d.z + off_l[2]]
                elif key == 'eyeR_center':
                    d = mean_r if mean_r is not None else idw_fn(p0)
                    shifted_targets[key] = [p0.x + d.x + off_r[0], p0.y + d.y + off_r[1], p0.z + d.z + off_r[2]]
                else:
                    d = idw_fn(p0)
                    shifted_targets[key] = list(p0 + d)
        if shifted_targets:
            fh.write_face_diff_centers(face_diff_path, shifted_targets)

    # Optional proportional Head Scale (neck boundary fixed!)
    head_scale = float(job.get('head_scale', 1.0) or 1.0)
    if abs(head_scale - 1.0) > 1e-4:
        _apply_head_scale(face_ob, head_scale, face_diff_path=face_diff_path)

    fh.relink_texture_directories(job['target_player_id'])
    blend_path = os.path.join(job['job_dir'], 'scene.blend')
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    job['blender_scene_path'] = blend_path
    _export_preview_objs(job['job_dir'], face_ob)

    for fname, mesh_id, obj_name in (
        ('face_high.fmdl', 'mesh_id_face', 'face_high'),
        ('hair_high.fmdl', 'mesh_id_hair', 'hair_high'),
        ('oral.fmdl', 'mesh_id_oral', 'oral_high'),
    ):
        fpath = os.path.join(fpk_dir, fname)
        if obj_name in bpy.data.objects and os.path.isfile(fpath):
            fh.export_fmdl(fpath, mesh_id, obj_name)
            print("Exported %s" % fname)

    _save_job(job_path, job)
    print("Blender apply_edits_export completed successfully.")


def main():
    args = _parse_args()
    job = _load_job(args.job)
    if args.step == 'export_base':
        step_export_base(args.job, job)
    elif args.step == 'apply_bake_export':
        step_apply_bake_export(args.job, job)
    elif args.step == 'apply_edits_export':
        step_apply_edits_export(args.job, job)


if __name__ == '__main__':
    main()
