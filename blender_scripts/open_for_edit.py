# -*- coding: utf-8 -*-
"""
Opens a job's saved scene.blend (or imports its FMDLs) in Blender 2.79b GUI mode,
binds ALL face_high, neck, beard, eye, and hair_high textures cleanly (no pink materials!),
and switches the engine to BLENDER_RENDER + 3D Viewport to MATERIAL shading mode.
"""
import argparse
import json
import os
import sys
import bpy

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
    return parser.parse_args(argv)


def _bind_image_to_material(ob, mat, img_path, tex_name, use_alpha=False):
    if mat is None or not img_path or not os.path.isfile(img_path):
        return
    img = bpy.data.images.load(img_path, check_existing=True)
    img.reload()

    mesh = ob.data
    if 'UVMap' in mesh.uv_layers:
        mesh.uv_layers.active = mesh.uv_layers['UVMap']
    if len(mesh.uv_textures) > 0:
        for d in mesh.uv_textures.active.data:
            d.image = img

    tex = bpy.data.textures.get(tex_name)
    if tex is None:
        tex = bpy.data.textures.new(name=tex_name, type='IMAGE')
    tex.image = img

    mat.use_nodes = False
    mat.use_shadeless = False
    mat.use_face_texture = True
    mat.use_face_texture_alpha = use_alpha
    mat.use_transparency = use_alpha
    if len(mat.texture_slots) > 0 and mat.texture_slots[0] is not None:
        mat.texture_slots[0].texture = tex
        mat.texture_slots[0].use_map_alpha = use_alpha
    else:
        ts = mat.texture_slots.add()
        ts.texture = tex
        ts.texture_coords = 'UV'
        ts.use_map_color_diffuse = True
        ts.use_map_alpha = use_alpha


def _find_best_png_for_material(mat, base_png_dir, face_tex, hair_tex, eye_occ_tex):
    """Match a PES material/texture slot name to an actual decoded PNG in the job folder."""
    mname = mat.name.lower()
    tech = getattr(mat, 'fmdl_material_technique', '').lower()

    # Check texture filenames referenced inside the material first
    for ts in mat.texture_slots:
        if ts is None or ts.texture is None:
            continue
        tfile = getattr(ts.texture, 'fmdl_texture_filename', '').lower()
        tname = ts.texture.name.lower()
        stem = os.path.splitext(os.path.basename(tfile))[0] if tfile else ''
        if 'face_bsm_alp' in tfile or 'face_bsm_alp' in tname:
            return face_tex, False
        if 'hair_parts_bsm_alp' in tfile or 'hair_parts_bsm_alp' in tname:
            return hair_tex, True
        if 'eye_occlusion' in tfile or 'eye_occlusion' in tname:
            return eye_occ_tex, True
        if stem and os.path.isdir(base_png_dir):
            cand = os.path.join(base_png_dir, stem + '.png')
            if os.path.isfile(cand) and ('bsm' in stem or 'alp' in stem or 'col' in stem):
                return cand, ('alp' in stem)

    # Fallback by technique / material name (covers split neck, beard, skin, hair meshes!)
    if 'eyeocclusion' in tech or 'eye_occ' in mname:
        return eye_occ_tex, True
    if 'hair' in tech or 'hair' in mname:
        return hair_tex, True
    if 'skin' in tech or 'face' in mname or 'neck' in mname or 'beard' in mname or 'head' in mname:
        return face_tex, False
    return face_tex, False


def _bind_all_textures_and_set_viewport(job):
    job_dir = job.get('job_dir', '')
    base_png_dir = os.path.join(job_dir, 'base_textures_png')

    face_candidates = [
        os.path.join(job_dir, '_preview_final_rgb.png'),
        job.get('pes_final_texture_png') or '',
        os.path.join(job_dir, 'face_bsm_alp_final.png'),
        os.path.join(base_png_dir, 'face_bsm_alp.png'),
    ]
    face_tex = next((c for c in face_candidates if c and os.path.isfile(c)), None)

    hair_candidates = [
        os.path.join(job_dir, 'hair_override_png', 'hair_parts_bsm_alp.png'),
        os.path.join(base_png_dir, 'hair_parts_bsm_alp.png'),
    ]
    hair_tex = next((c for c in hair_candidates if c and os.path.isfile(c)), None)
    eye_occ_tex = os.path.join(base_png_dir, 'eye_occlusion_alp.png')

    bpy.context.scene.render.engine = 'BLENDER_RENDER'

    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob.data is None:
            continue
        for slot in ob.material_slots:
            mat = slot.material
            if mat is None:
                continue
            img_p, use_alpha = _find_best_png_for_material(mat, base_png_dir, face_tex, hair_tex, eye_occ_tex)
            if img_p and os.path.isfile(img_p):
                tex_name = 'PES_Prev_' + os.path.splitext(os.path.basename(img_p))[0]
                _bind_image_to_material(ob, mat, img_p, tex_name, use_alpha=use_alpha)

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.viewport_shade = 'MATERIAL'


def main():
    args = _parse_args()
    with open(args.job, 'r', encoding='utf-8') as fp:
        job = json.load(fp)

    blend_path = job.get('blender_scene_path')
    if blend_path and os.path.isfile(blend_path):
        bpy.ops.wm.open_mainfile(filepath=blend_path)
    else:
        fpk_path = job.get('extracted_fpk_path')
        if fpk_path:
            fpk_dir = os.path.splitext(fpk_path)[0] + '_fpk'
            fh.clear_scene()
            for fname, skel, mid, oname in (
                ('face_high.fmdl', 'Skeleton_Face', 'mesh_id_face', 'face_high'),
                ('hair_high.fmdl', 'Skeleton_Hair', 'mesh_id_hair', 'hair_high'),
                ('oral.fmdl', 'Skeleton_Oral', 'mesh_id_oral', 'oral_high'),
            ):
                p = os.path.join(fpk_dir, fname)
                if os.path.isfile(p):
                    fh.import_fmdl(p, skel, mid, oname, load_textures=True)

    _bind_all_textures_and_set_viewport(job)


if __name__ == '__main__':
    main()
