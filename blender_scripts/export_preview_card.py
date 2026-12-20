# -*- coding: utf-8 -*-
"""
Fast headless Blender 2.79b studio portrait renderer (Python 3.5 compatible).
Imports face_high.fmdl + hair_high.fmdl, preserves ALL sub-meshes & per-material
FMDL textures with proper Z_TRANSPARENCY alpha cutout for hair/beard/lashes,
and renders a clean 384x384 preview_card.png using Blender Internal.
"""
import argparse
import math
import os
import sys
import bpy
import mathutils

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
    parser.add_argument('--fpk-dir', required=True)
    parser.add_argument('--png-dir', required=False, default='')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--size', type=int, default=384)
    return parser.parse_args(argv)


def _index_pngs(png_dir):
    """Build case-insensitive stem -> full path map for decoded PNGs."""
    mapping = {}
    if not png_dir or not os.path.isdir(png_dir):
        return mapping
    for fn in os.listdir(png_dir):
        low = fn.lower()
        if low.endswith('.png'):
            stem = os.path.splitext(low)[0]
            mapping[stem] = os.path.join(png_dir, fn)
    return mapping


def _match_diffuse_png(mat, png_map, fallback_face, fallback_hair, fallback_eye):
    """Match an FMDL material to its exact diffuse PNG and decide if it needs alpha cutout."""
    mname = mat.name.lower()
    tech = getattr(mat, 'fmdl_material_technique', '').lower()

    def _is_skin_material(hint):
        return ('face_bsm' in hint or 'fox_skin' in hint or 'skin_face' in hint or
                'pes3ddf_skin' in hint)

    # First check explicit FMDL texture slot references (diffuse/base/color/albedo)
    for ts in mat.texture_slots:
        if ts is None or ts.texture is None:
            continue
        tfile = getattr(ts.texture, 'fmdl_texture_filename', '').lower()
        tname = ts.texture.name.lower()
        stem = os.path.splitext(os.path.basename(tfile))[0] if tfile else ''
        # Skip normal/specular/translucency maps
        if any(sk in stem or sk in tname for sk in ('_nrm', '_srm', '_trm', '_mtl', '_rgh')):
            continue
        if stem and stem in png_map:
            is_skin = _is_skin_material(stem) or _is_skin_material(tech) or ('face' in stem and 'hair' not in stem and 'eye' not in stem and 'occ' not in stem)
            # CRITICAL: PES face_bsm_alp alpha is a shader mask, NEVER transparency!
            if is_skin:
                return png_map[stem], False
            use_alpha = (
                'alp' in stem
                or 'hair' in stem
                or 'beard' in stem
                or 'lash' in stem
                or 'eye_occ' in stem
                or 'eyelash' in tech
                or 'hair' in tech
                or 'occlusion' in tech
            )
            return png_map[stem], use_alpha

    # Fallback by technique / material name
    if 'eyeocclusion' in tech or 'eye_occ' in mname or 'occlusion' in mname:
        return fallback_eye, True
    if 'eyelash' in tech or 'lash' in mname:
        return (fallback_hair or fallback_eye), True
    if 'hair' in tech or 'hair' in mname or 'beard' in mname or 'stubble' in mname:
        return fallback_hair, True
    if 'skin' in tech or 'face' in mname or 'neck' in mname or 'head' in mname:
        return fallback_face, False
    return fallback_face, False


def _bind_all_materials(png_dir):
    png_map = _index_pngs(png_dir)
    fallback_face = png_map.get('face_bsm_alp') or png_map.get('face_bsm')
    if fallback_face is None:
        for k, v in sorted(png_map.items()):
            if 'bsm' in k and 'hair' not in k and 'eye' not in k and 'oral' not in k:
                fallback_face = v
                break
    fallback_hair = png_map.get('hair_parts_bsm_alp') or png_map.get('hair_bsm_alp') or png_map.get('hair_parts_bsm')
    fallback_eye = png_map.get('eye_occlusion_alp') or png_map.get('eye_alp')

    img_cache = {}

    def _get_img(path):
        if path not in img_cache:
            im = bpy.data.images.load(path, check_existing=True)
            img_cache[path] = im
        return img_cache[path]

    seen_mats = set()
    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob.data is None:
            continue
        mesh = ob.data
        uv_layer = mesh.uv_layers['UVMap'] if 'UVMap' in mesh.uv_layers else (mesh.uv_layers[0] if len(mesh.uv_layers) > 0 else None)
        uv_name = uv_layer.name if uv_layer is not None else ''
        if uv_layer is not None:
            mesh.uv_layers.active = uv_layer

        for slot in ob.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen_mats:
                continue
            seen_mats.add(mat.name)

            img_path, use_alpha = _match_diffuse_png(mat, png_map, fallback_face, fallback_hair, fallback_eye)
            # Clear original FMDL texture slots (normal/spec/etc.) so diffuse + alpha render cleanly
            for i in range(len(mat.texture_slots)):
                mat.texture_slots.clear(i)

            mat.use_nodes = False
            mat.use_shadeless = False
            mat.specular_intensity = 0.08
            mat.diffuse_intensity = 1.0
            mat.ambient = 0.35
            mat.use_face_texture = False
            mat.use_face_texture_alpha = False
            mat.game_settings.use_backface_culling = False

            if use_alpha:
                mat.use_transparency = True
                mat.transparency_method = 'Z_TRANSPARENCY'
                mat.alpha = 0.0
                mat.specular_alpha = 0.0
            else:
                mat.use_transparency = False
                mat.alpha = 1.0

            if img_path and os.path.isfile(img_path):
                img = _get_img(img_path)
                img.use_alpha = bool(use_alpha)
                tex = bpy.data.textures.new(name='__PrevTex_' + mat.name[:24], type='IMAGE')
                tex.image = img
                tex.use_alpha = bool(use_alpha)
                tex.use_mipmap = True
                ts = mat.texture_slots.add()
                ts.texture = tex
                ts.texture_coords = 'UV'
                if uv_name:
                    ts.uv_layer = uv_name
                ts.use_map_color_diffuse = True
                ts.diffuse_color_factor = 1.0
                if use_alpha:
                    ts.use_map_alpha = True
                    ts.alpha_factor = 1.0
                else:
                    ts.use_map_alpha = False
                mat.use_textures[0] = True
            else:
                mat.diffuse_color = (0.72, 0.58, 0.50)


def _setup_studio_and_render(out_png, size=384):
    meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.data is not None and len(o.data.vertices) > 0]
    if not meshes:
        return False

    # Compute head+hair bounding box focusing on upper head (avoid wide shoulder/neck flare)
    all_pts = []
    for ob in meshes:
        mw = ob.matrix_world
        for v in ob.data.vertices:
            all_pts.append(mw * v.co)
    z_max = max(p.z for p in all_pts)
    z_min_focus = max(min(p.z for p in all_pts), z_max - 0.28)
    focus = [p for p in all_pts if p.z >= z_min_focus]
    if len(focus) < 50:
        focus = all_pts

    x_min = min(p.x for p in focus)
    x_max = max(p.x for p in focus)
    y_min = min(p.y for p in focus)
    z_min = min(p.z for p in focus)
    z_max = max(p.z for p in focus)

    cx = 0.5 * (x_min + x_max)
    cz = 0.5 * (z_min + z_max) - 0.008
    head_span = max(x_max - x_min, z_max - z_min)

    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_RENDER'
    scene.render.resolution_x = int(size)
    scene.render.resolution_y = int(size)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.alpha_mode = 'SKY'
    scene.render.use_antialiasing = True
    scene.render.antialiasing_samples = '5'
    scene.render.use_raytrace = False
    scene.render.use_shadows = False

    if scene.world is None:
        scene.world = bpy.data.worlds.new('__PrevWorld__')
    scene.world.horizon_color = (0.11, 0.13, 0.17)
    scene.world.light_settings.use_ambient_occlusion = False

    # 65mm portrait camera with subtle 10-degree 3D angle
    lens = 65.0
    fov_h = 2.0 * math.atan(32.0 / (2.0 * lens))
    dist = (head_span * 0.68) / max(math.tan(fov_h * 0.5), 1e-4)
    yaw = math.radians(10.0)
    pitch = math.radians(4.0)
    cam_pos = mathutils.Vector((
        cx + dist * math.sin(yaw) * math.cos(pitch),
        y_min + 0.08 - dist * math.cos(yaw) * math.cos(pitch),
        cz + dist * math.sin(pitch),
    ))
    target = mathutils.Vector((cx, y_min + 0.06, cz))

    cam_data = bpy.data.cameras.new(name='__PrevCam__')
    cam_data.type = 'PERSP'
    cam_data.lens = lens
    cam_data.clip_start = 0.05
    cam_data.clip_end = 10.0
    cam_ob = bpy.data.objects.new(name='__PrevCam__', object_data=cam_data)
    scene.objects.link(cam_ob)
    cam_ob.location = cam_pos
    direction = target - cam_pos
    cam_ob.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_ob

    # Clean 3-point studio lighting (soft Hemi front + angled Sun key + soft rim/fill)
    hemi_d = bpy.data.lamps.new(name='__PrevHemi__', type='HEMI')
    hemi_d.energy = 0.72
    hemi_d.color = (0.96, 0.97, 1.0)
    hemi_o = bpy.data.objects.new(name='__PrevHemi__', object_data=hemi_d)
    scene.objects.link(hemi_o)
    hemi_o.location = (cx, y_min - 0.6, cz + 0.3)
    hemi_o.rotation_euler = (math.radians(72.0), 0.0, 0.0)

    sun_d = bpy.data.lamps.new(name='__PrevKey__', type='SUN')
    sun_d.energy = 0.85
    sun_d.color = (1.0, 0.96, 0.92)
    sun_o = bpy.data.objects.new(name='__PrevKey__', object_data=sun_d)
    scene.objects.link(sun_o)
    sun_o.location = (cx + 0.5, y_min - 0.8, cz + 0.5)
    sun_o.rotation_euler = (math.radians(60.0), 0.0, math.radians(-28.0))

    fill_d = bpy.data.lamps.new(name='__PrevFill__', type='POINT')
    fill_d.energy = 0.45
    fill_d.color = (0.90, 0.94, 1.0)
    fill_d.distance = 2.5
    fill_o = bpy.data.objects.new(name='__PrevFill__', object_data=fill_d)
    scene.objects.link(fill_o)
    fill_o.location = (cx - 0.45, y_min - 0.55, cz + 0.12)

    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
    return os.path.isfile(out_png)


def _estimate_hair_metadata(out_dir):
    """Estimate hair_type from hair_high bounding box & vertex count and write meta.json."""
    import json
    hair_parent = bpy.data.objects.get('MESH_hair_high')
    total_verts = 0
    pts = []
    if hair_parent is not None:
        for ch in hair_parent.children:
            if ch.type == 'MESH' and ch.data is not None:
                total_verts += len(ch.data.vertices)
                mw = ch.matrix_world
                for v in ch.data.vertices:
                    pts.append(mw * v.co)
    if total_verts < 180 or not pts:
        hair_type = 'Kel'
        z_span = 0.0
        y_span = 0.0
        x_span = 0.0
    else:
        z_span = max(p.z for p in pts) - min(p.z for p in pts)
        y_span = max(p.y for p in pts) - min(p.y for p in pts)
        x_span = max(p.x for p in pts) - min(p.x for p in pts)
        if x_span > 0.28 or (z_span > 0.24 and total_verts > 4500 and y_span > 0.27):
            hair_type = 'Özel/Şapka'
        elif z_span > 0.22 or y_span > 0.24:
            hair_type = 'Uzun'
        else:
            hair_type = 'Kısa'
    meta = {
        'hair_type': hair_type,
        'hair_verts': int(total_verts),
        'hair_z_span': round(float(z_span), 4),
        'hair_y_span': round(float(y_span), 4),
        'hair_x_span': round(float(x_span), 4),
    }
    meta_path = os.path.join(out_dir, 'meta.json')
    with open(meta_path, 'w', encoding='utf-8') as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    return meta


def main():
    args = _parse_args()
    fpk_dir = args.fpk_dir
    out_dir = args.out_dir
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    fh.clear_scene()
    face_fmdl = os.path.join(fpk_dir, 'face_high.fmdl')
    hair_fmdl = os.path.join(fpk_dir, 'hair_high.fmdl')

    if os.path.isfile(face_fmdl):
        fh.import_fmdl(face_fmdl, 'Skeleton_Face', 'mesh_id_face', 'face_high', load_textures=False)
    if os.path.isfile(hair_fmdl):
        fh.import_fmdl(hair_fmdl, 'Skeleton_Hair', 'mesh_id_hair', 'hair_high', load_textures=False)

    meta = _estimate_hair_metadata(out_dir)
    _bind_all_materials(args.png_dir)
    out_png = os.path.join(out_dir, 'preview_card.png')
    ok = _setup_studio_and_render(out_png, size=args.size)
    print("Rendered studio portrait preview -> %s (ok=%s, hair=%s)" % (out_png, ok, meta['hair_type']))


if __name__ == '__main__':
    main()
