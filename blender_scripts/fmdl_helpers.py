# -*- coding: utf-8 -*-
"""
Python 3.5 compatible helpers for Blender 2.79b PES FMDL import/export.
Uses the installed Data.FmdlFile and Data.IO modules directly without UI dialogs.
"""
import os
import sys
import struct
import bpy

# Ensure Blender's addons directory is importable in --background mode
_ADDONS_DIR = os.path.abspath(
    os.path.join(bpy.utils.resource_path('LOCAL'), 'scripts', 'addons')
)
if _ADDONS_DIR not in sys.path:
    sys.path.insert(0, _ADDONS_DIR)

from Data import FmdlFile, IO


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)


def import_fmdl(file_path, sklname, mesh_id, obj_name, load_textures=False):
    context = bpy.context
    import_settings = IO.ImportSettings()
    import_settings.enableExtensions = getattr(context.scene, 'fmdl_import_extensions_enabled', True)
    import_settings.enableVertexLoopPreservation = getattr(context.scene, 'fmdl_import_loop_preservation', True)
    import_settings.enableMeshSplitting = getattr(context.scene, 'fmdl_import_mesh_splitting', True)
    import_settings.enableLoadTextures = load_textures
    import_settings.enableImportAllBoundingBoxes = False
    import_settings.fixMeshsmooth = getattr(context.scene, 'fixmeshesmooth', True)
    import_settings.armatureName = sklname
    import_settings.meshIdName = mesh_id

    fmdl_file = FmdlFile.FmdlFile()
    fmdl_file.readFile(file_path)
    root_obj = IO.importFmdl(context, fmdl_file, obj_name, import_settings)
    root_obj.fmdl_export_extensions_enabled = import_settings.enableExtensions
    root_obj.fmdl_export_loop_preservation = import_settings.enableVertexLoopPreservation
    root_obj.fmdl_export_mesh_splitting = import_settings.enableMeshSplitting
    return root_obj


def export_fmdl(file_path, mesh_id, obj_name):
    context = bpy.context
    root_obj = bpy.data.objects.get(obj_name)
    if root_obj is None:
        raise RuntimeError("Root object not found for export: %s" % obj_name)
    context.scene.objects.active = root_obj

    export_settings = IO.ExportSettings()
    export_settings.enableExtensions = getattr(root_obj, 'fmdl_export_extensions_enabled', True)
    export_settings.enableVertexLoopPreservation = getattr(root_obj, 'fmdl_export_loop_preservation', True)
    export_settings.enableMeshSplitting = getattr(root_obj, 'fmdl_export_mesh_splitting', True)
    export_settings.meshIdName = mesh_id

    fmdl_file = IO.exportFmdl(context, obj_name, export_settings)
    fmdl_file.writeFile(file_path)
    return True


def relink_texture_directories(target_player_id):
    """Point all 'real' texture directory references to target_player_id."""
    new_dir = "/Assets/pes16/model/character/face/real/%s/sourceimages/" % str(target_player_id)
    updated = 0
    for ob in bpy.data.objects:
        for mat_slot in ob.material_slots:
            if mat_slot.material is None:
                continue
            for mtex_slot in mat_slot.material.texture_slots:
                if mtex_slot is not None and mtex_slot.texture is not None:
                    tex = mtex_slot.texture
                    tex_dir = getattr(tex, 'fmdl_texture_directory', '')
                    if tex_dir and 'real' in tex_dir:
                        tex.fmdl_texture_directory = new_dir
                        updated += 1
    return updated


def find_primary_face_mesh():
    """
    Find the main PES face skin mesh inside face_high hierarchy robustly across ALL CPK players.
    Never pick a small eye/eyelash mesh (e.g. 341 verts on 44849 Berghuis):
    1. Prefer meshes referencing 'face_bsm_alp', 'fox_skin', or 'pes3DDF_Skin_Face'
       with >= 1200 vertices, picking the largest vertex count.
    2. Fallback to the largest mesh mentioning skin/face textures.
    3. Final fallback to the largest mesh under MESH_face_high / face_high.
    """
    skin_candidates = []
    fallback_candidates = []

    def _mesh_has_skin_hint(ob):
        for slot in ob.material_slots:
            mat = slot.material
            if mat is None:
                continue
            mat_name = mat.name.lower()
            tech = getattr(mat, 'fmdl_material_technique', '').lower()
            if 'fox_skin' in mat_name or tech == 'pes3ddf_skin_face':
                return True
            for ts in mat.texture_slots:
                if ts is None or ts.texture is None:
                    continue
                tname = ts.texture.name.lower()
                tfile = getattr(ts.texture, 'fmdl_texture_filename', '').lower()
                if 'face_bsm_alp' in tname or 'face_bsm_alp' in tfile:
                    return True
                if ts.texture.type == 'IMAGE' and ts.texture.image is not None:
                    if 'face_bsm_alp' in ts.texture.image.filepath.lower():
                        return True
        return False

    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob.data is None:
            continue
        # Only inspect meshes belonging to face_high hierarchy (skip hair/oral)
        p = ob.parent
        in_face_tree = False
        while p is not None:
            if 'face_high' in p.name.lower():
                in_face_tree = True
                break
            p = p.parent
        if not in_face_tree and bpy.data.objects.get('face_high') is not None:
            continue

        n_verts = len(ob.data.vertices)
        fallback_candidates.append((n_verts, ob))
        if _mesh_has_skin_hint(ob):
            skin_candidates.append((n_verts, ob))

    # Strongly prefer > 1200 vertex skin meshes
    large_skin = [item for item in skin_candidates if item[0] >= 1200]
    if large_skin:
        large_skin.sort(key=lambda t: t[0], reverse=True)
        print("Selected primary face mesh '%s' (%d verts, skin hint)" % (large_skin[0][1].name, large_skin[0][0]))
        return large_skin[0][1]

    if skin_candidates:
        skin_candidates.sort(key=lambda t: t[0], reverse=True)
        print("Selected primary face mesh '%s' (%d verts, skin fallback)" % (skin_candidates[0][1].name, skin_candidates[0][0]))
        return skin_candidates[0][1]

    if fallback_candidates:
        fallback_candidates.sort(key=lambda t: t[0], reverse=True)
        print("Selected primary face mesh '%s' (%d verts, largest face_high)" % (fallback_candidates[0][1].name, fallback_candidates[0][0]))
        return fallback_candidates[0][1]

    raise RuntimeError("Could not locate primary PES face mesh under face_high.")


def read_face_diff_centers(face_diff_path):
    """Read eyeL, eyeR, mouth centers from face_diff.bin if present."""
    result = {}
    if not os.path.isfile(face_diff_path):
        return result
    with open(face_diff_path, 'rb') as fp:
        header = fp.read(4)
        if header != b'FACE':
            return result
        fp.seek(0x08)
        eyes_size = struct.unpack('<3f', fp.read(12))
        fp.seek(0x3c)
        m_pos = struct.unpack('<3f', fp.read(12))
        fp.seek(0x150)
        eyes_pos_r = struct.unpack('<3f', fp.read(12))
        fp.seek(0x160)
        eyes_pos_l = struct.unpack('<3f', fp.read(12))

    # Same axis conversion used by PES_Face_Hair_Modifier.py
    result['eyes_size'] = list(eyes_size)
    result['mouth_center'] = [m_pos[0], -m_pos[2], m_pos[1]]
    result['eyeR_center'] = [-eyes_pos_r[2], eyes_pos_r[1], eyes_pos_r[0]]
    result['eyeL_center'] = [-eyes_pos_l[2], eyes_pos_l[1], eyes_pos_l[0]]
    return result


def write_face_diff_centers(face_diff_path, part_targets):
    """Update eye/mouth positions in face_diff.bin while keeping all other bytes intact."""
    if not os.path.isfile(face_diff_path):
        return False
    with open(face_diff_path, 'r+b') as fp:
        header = fp.read(4)
        if header != b'FACE':
            return False
        if 'mouth_center' in part_targets:
            x, y, z = part_targets['mouth_center']
            fp.seek(0x3c)
            fp.write(struct.pack('<3f', x, z, -y))
        if 'eyeR_center' in part_targets:
            x, y, z = part_targets['eyeR_center']
            fp.seek(0x150)
            fp.write(struct.pack('<3f', z, y, -x))
        if 'eyeL_center' in part_targets:
            x, y, z = part_targets['eyeL_center']
            fp.seek(0x160)
            fp.write(struct.pack('<3f', z, y, -x))
    return True
