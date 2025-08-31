"""
Uniform Triangulation for Blender using Triangle Library
=======================================================

This script creates uniform, high-quality triangular meshes from N-gon faces in Blender.
Uses the Triangle library (C package with Python wrapper) for professional results.

REQUIREMENTS:
- Triangle library: pip install triangle
- NumPy (usually included with Blender)

USAGE:
1. Select a mesh object with exactly ONE face (N-gon with 4+ vertices)
2. Run this script in Blender's Text Editor
3. Script will triangulate using Triangle library or fail with clear error

ADVANCED USAGE:
    import triangulate_for_blender as tfb
    tfb.triangulate_selected_face(min_angle=30.0, max_area=0.1)
"""

import bpy
import bmesh
from mathutils import Vector
import numpy as np

# IMMEDIATE TEST - This should print when script loads
print("🚀 SCRIPT IS LOADING...")
print(f"Running from: {__name__}")
print("=" * 40)

def triangulate_selected_face(min_angle=25.0, max_area=0.0):
    """
    Triangulate the selected face using Triangle library only.
    
    Args:
        min_angle: Minimum angle constraint for triangles (degrees)
        max_area: Maximum area constraint for triangles (0 = no constraint)
    
    Returns:
        bool: Success status
    """
    # Check Triangle library availability
    try:
        import triangle as tr
        print("✓ Triangle library loaded successfully")
    except ImportError:
        print("✗ ERROR: Triangle library not available")
        print("Install with: pip install triangle")
        print("For Blender, use Blender's Python:")
        print("  Windows: /path/to/blender/python/bin/pip install triangle")
        print("  Linux/Mac: /path/to/blender/python/bin/python -m pip install triangle")
        return False
    
    # Validate Blender context
    obj = bpy.context.active_object
    if not obj or obj.type != 'MESH':
        print("✗ ERROR: Please select a mesh object")
        return False
    
    # Enter edit mode and get bmesh
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    
    if len(bm.faces) != 1:
        print(f"✗ ERROR: Object must have exactly 1 face, found {len(bm.faces)}")
        bpy.ops.object.mode_set(mode='OBJECT')
        return False
    
    face = bm.faces[0]
    if len(face.verts) <= 3:
        print("✗ ERROR: Face is already triangulated (≤3 vertices)")
        bpy.ops.object.mode_set(mode='OBJECT')
        return False
    
    print(f"🔺 Triangulating {len(face.verts)}-gon using Triangle library")
    
    # Get face data
    boundary_verts = [v for v in face.verts]
    face_normal = face.normal.normalized()
    face_center = face.calc_center_median()
    
    # Project to 2D coordinate system
    points_2d, u_axis, v_axis = project_face_to_2d(boundary_verts, face_normal, face_center)
    
    # Prepare Triangle library input
    vertices_2d = np.array(points_2d, dtype=float)
    segments = np.array([(i, (i + 1) % len(boundary_verts)) for i in range(len(boundary_verts))], dtype=int)
    
    print(f"Input: {len(vertices_2d)} boundary vertices, {len(segments)} boundary segments")
    
    # Run Triangle triangulation
    try:
        triangulated_data = run_triangle_triangulation(vertices_2d, segments, min_angle, max_area)
        new_vertices_2d = triangulated_data['vertices']
        triangles = triangulated_data['triangles']
        
        print(f"Triangle output: {len(new_vertices_2d)} vertices, {len(triangles)} triangles")
        
    except Exception as e:
        print(f"✗ ERROR: Triangle library failed: {e}")
        bpy.ops.object.mode_set(mode='OBJECT')
        return False
    
    # Remove original face
    bm.faces.remove(face)
    
    # Create vertices in 3D space
    all_verts = []
    
    # Keep original boundary vertices
    for i, vert in enumerate(boundary_verts):
        all_verts.append(vert)
    
    # Add new interior vertices
    interior_count = 0
    for i in range(len(boundary_verts), len(new_vertices_2d)):
        pt_2d = new_vertices_2d[i]
        # Convert numpy array elements to float to avoid Vector + ndarray error
        u_coord = float(pt_2d[0])
        v_coord = float(pt_2d[1])
        world_pos = face_center + u_coord * u_axis + v_coord * v_axis
        new_vert = bm.verts.new(world_pos)
        all_verts.append(new_vert)
        interior_count += 1
    
    bm.verts.ensure_lookup_table()
    
    # Create triangular faces
    created_faces = 0
    for tri_indices in triangles:
        try:
            tri_verts = [all_verts[i] for i in tri_indices]
            
            # Ensure proper winding order
            tri_points_2d = [new_vertices_2d[i] for i in tri_indices]
            if is_triangle_ccw_2d(tri_points_2d):
                new_face = bm.faces.new(tri_verts)
            else:
                new_face = bm.faces.new([tri_verts[0], tri_verts[2], tri_verts[1]])
            
            created_faces += 1
            
        except (ValueError, IndexError) as e:
            print(f"Warning: Could not create triangle {tri_indices}: {e}")
    
    # Update mesh and exit edit mode
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.object.mode_set(mode='OBJECT')
    
    print(f"✓ SUCCESS: Added {interior_count} interior vertices, created {created_faces} triangular faces")
    return True

def run_triangle_triangulation(vertices_2d, segments, min_angle=25.0, max_area=0.0):
    """
    Run Triangle library triangulation with progressive fallback options.
    """
    import triangle as tr
    
    data = {
        'vertices': vertices_2d,
        'segments': segments
    }
    
    # Build options list - try most constrained first
    opts_list = []
    
    if max_area and max_area > 0:
        # With area constraint
        opts_list.extend([
            f"pq{int(min_angle)}a{max_area}j",  # Quality + area + Delaunay
            f"pa{max_area}j",                   # Area + Delaunay
        ])
    
    # Without area constraint
    opts_list.extend([
        f"pq{int(min_angle)}j",  # Quality + Delaunay
        "pj",                    # Just Delaunay
        "p"                      # Basic triangulation
    ])
    
    last_error = None
    for opts in opts_list:
        try:
            print(f"  Trying Triangle options: '{opts}'")
            result = tr.triangulate(data, opts)
            
            if isinstance(result, dict) and 'triangles' in result and len(result['triangles']) > 0:
                print(f"  ✓ Success with options '{opts}'")
                return result
            else:
                print(f"  ✗ No triangles returned with options '{opts}'")
                
        except Exception as e:
            print(f"  ✗ Failed with options '{opts}': {e}")
            last_error = e
            continue
    
    # If we get here, all options failed
    raise RuntimeError(f"Triangle library failed with all options. Last error: {last_error}")

def project_face_to_2d(face_verts, face_normal, face_center):
    """
    Project face vertices to 2D coordinate system for Triangle library.
    """
    # Choose coordinate system based on face normal
    if abs(face_normal.z) > 0.7:
        # Face is roughly horizontal, use XY plane
        u_axis = Vector((1, 0, 0))
    else:
        # Face is roughly vertical, use XZ or YZ plane
        u_axis = Vector((0, 0, 1))
    
    # Create orthonormal basis
    v_axis = face_normal.cross(u_axis).normalized()
    u_axis = v_axis.cross(face_normal).normalized()
    
    # Project vertices to 2D
    points_2d = []
    for vert in face_verts:
        local_pos = vert.co - face_center
        u = local_pos.dot(u_axis)
        v = local_pos.dot(v_axis)
        points_2d.append((u, v))
    
    return points_2d, u_axis, v_axis

def is_triangle_ccw_2d(triangle_points):
    """
    Check if triangle has counter-clockwise orientation in 2D.
    """
    if len(triangle_points) != 3:
        return True
    
    p1, p2, p3 = triangle_points
    cross = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
    return cross > 0

def test_script_basic():
    """
    Simple test to verify the script can run basic operations.
    Call this manually from Blender console: test_script_basic()
    """
    print("🧪 BASIC SCRIPT TEST:")
    print("-" * 30)
    
    try:
        import bpy
        print("✓ bpy import successful")
        
        obj = bpy.context.active_object
        if obj:
            print(f"✓ Active object: {obj.name} ({obj.type})")
        else:
            print("⚠ No active object")
            
        import numpy as np
        print(f"✓ NumPy available: {np.__version__}")
        
        print("✓ Basic script functionality working")
        return True
        
    except Exception as e:
        print(f"✗ Basic test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def debug_triangle_status():
    """
    Check Triangle library installation and functionality.
    """
    print("🔍 TRIANGLE LIBRARY DIAGNOSTICS:")
    print("=" * 50)
    
    # Check numpy
    try:
        import numpy as np
        print(f"✓ NumPy available: {np.__version__}")
    except ImportError:
        print("✗ NumPy not available - required for Triangle library")
        return False
    
    # Check Triangle library
    try:
        import triangle as tr
        print("✓ Triangle library import successful")
        
        # Test basic functionality
        test_vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)
        test_segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=int)
        test_data = {'vertices': test_vertices, 'segments': test_segments}
        
        result = tr.triangulate(test_data, "pq30j")
        print(f"✓ Triangle library test successful: {len(result['triangles'])} triangles created")
        return True
        
    except ImportError:
        print("✗ Triangle library not available")
        print("  Install with: pip install triangle")
        return False
    except Exception as e:
        print(f"✗ Triangle library test failed: {e}")
        return False

# Main execution
if __name__ == "__main__":
    try:
        print("=" * 60)
        print("SCRIPT STARTED - Uniform Triangulation for Blender")
        print("=" * 60)
        
        # Basic Python/Blender environment check
        try:
            import bpy
            print("✓ Blender Python environment detected")
            print(f"✓ Blender version: {bpy.app.version_string}")
        except Exception as e:
            print(f"✗ ERROR: Not running in Blender environment: {e}")
            raise
        
        # Check active object
        try:
            obj = bpy.context.active_object
            if obj:
                print(f"✓ Active object: '{obj.name}' (type: {obj.type})")
            else:
                print("⚠ WARNING: No active object selected")
        except Exception as e:
            print(f"✗ ERROR: Cannot access Blender context: {e}")
            raise
        
        print("\n" + "=" * 60)
        print("RUNNING DIAGNOSTICS:")
        
        # Run diagnostics
        triangle_available = debug_triangle_status()
        
        print("\n" + "=" * 60)
        if not triangle_available:
            print("✗ FAILED: Triangle library not working properly")
            print("Please install Triangle library and try again.")
            print("Installation command:")
            print("  pip install triangle")
        else:
            print("🚀 RUNNING TRIANGULATION:")
            
            # Run triangulation with detailed error handling
            try:
                success = triangulate_selected_face(min_angle=25.0, max_area=0.0)
                
                print("\n" + "=" * 60)
                if success:
                    print("✓ TRIANGULATION COMPLETED SUCCESSFULLY!")
                    print("Your N-gon has been converted to uniform triangular faces.")
                else:
                    print("✗ TRIANGULATION FAILED")
                    print("Check error messages above for details.")
                    
            except Exception as e:
                print(f"\n✗ UNEXPECTED ERROR during triangulation: {e}")
                import traceback
                traceback.print_exc()
        
        print("=" * 60)
        print("SCRIPT COMPLETED")
        
    except Exception as e:
        print(f"\n✗ CRITICAL ERROR: Script failed to run: {e}")
        import traceback
        traceback.print_exc()
        print("=" * 60)
