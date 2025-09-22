#!/usr/bin/env python3
"""
CORE4D to Unity Animation Converter
Converts CORE4D synthetic data (one person) to Unity-compatible JSON format
Similar to the MDM-to-Unity pipeline but for CORE4D data
"""

import os
import sys
import numpy as np
import torch
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

# Add the SMPLX path for proper imports
sys.path.insert(0, 'dataset_utils/smplx')
from smplx.body_models import create as create_smplx

# === CONFIGURATION ===
OUTPUT_BASE_DIR = "outputs/unity_conversion"
SEQUENCE_PATH = "data/CORE4D_Synthetic_V1/CORE4D_Synthetic/00001_vtable4"
SMPLX_MODEL_DIR = "smplx_models"
PERSON_TO_CONVERT = "person1"  # or "person2"
FPS = 20
CREATE_DEBUG_VIDEOS = True

# SMPLX joint connections for stick figure visualization
SMPLX_CONNECTIONS = [
    # Spine
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),  # pelvis to head
    # Left arm
    (9, 13), (13, 16), (16, 18), (18, 20), (20, 22),  # left shoulder to hand
    # Right arm  
    (9, 14), (14, 17), (17, 19), (19, 21), (21, 23),  # right shoulder to hand
    # Left leg
    (0, 1), (1, 4), (4, 7), (7, 10),  # left hip to foot
    # Right leg
    (0, 2), (2, 5), (5, 8), (8, 11),  # right hip to foot
    # Additional connections
    (15, 24), (22, 25), (23, 26), (10, 27), (11, 28)  # head, hands, feet details
]

def load_core4d_data(sequence_path, person="person1"):
    """Load CORE4D synthetic data for one person"""
    print(f"Loading CORE4D data for {person} from {sequence_path}")
    
    # Load human poses with CPU mapping for torch tensors
    try:
        # First try normal loading
        human_poses = np.load(os.path.join(sequence_path, "human_poses.npy"), allow_pickle=True)
    except RuntimeError as e:
        if "CUDA device" in str(e):
            print("⚠️ Data contains CUDA tensors, forcing CPU loading...")
            # Set torch to use CPU for loading
            import torch
            original_load = torch.load
            torch.load = lambda f, **kwargs: original_load(f, map_location='cpu', **kwargs)
            try:
                human_poses = np.load(os.path.join(sequence_path, "human_poses.npy"), allow_pickle=True)
            finally:
                torch.load = original_load
        else:
            raise e
    
    n_frames = len(human_poses)
    
    print(f"✓ Loaded {n_frames} frames")
    
    # Extract data for specified person
    person_data = {
        'betas': [],
        'global_orient': [],
        'transl': [],
        'body_pose': [],
        'left_hand_pose': [],
        'right_hand_pose': [],
        'n_frames': n_frames
    }
    
    for frame_idx in range(n_frames):
        frame_data = human_poses[frame_idx][person]
        
        # Convert tensors to numpy and collect data (ensure CPU)
        person_data['betas'].append(frame_data['betas'].cpu().numpy() if hasattr(frame_data['betas'], 'cpu') else frame_data['betas'])
        person_data['global_orient'].append(frame_data['global_orient'].cpu().numpy() if hasattr(frame_data['global_orient'], 'cpu') else frame_data['global_orient']) 
        person_data['transl'].append(frame_data['transl'].cpu().numpy() if hasattr(frame_data['transl'], 'cpu') else frame_data['transl'])
        person_data['body_pose'].append(frame_data['body_pose'].cpu().numpy() if hasattr(frame_data['body_pose'], 'cpu') else frame_data['body_pose'])
        person_data['left_hand_pose'].append(frame_data['left_hand_pose'].cpu().numpy() if hasattr(frame_data['left_hand_pose'], 'cpu') else frame_data['left_hand_pose'])
        person_data['right_hand_pose'].append(frame_data['right_hand_pose'].cpu().numpy() if hasattr(frame_data['right_hand_pose'], 'cpu') else frame_data['right_hand_pose'])
    
    # Convert lists to numpy arrays
    for key in person_data:
        if key != 'n_frames':
            person_data[key] = np.array(person_data[key])
    
    print(f"✓ Extracted {person} data:")
    print(f"  - Betas shape: {person_data['betas'].shape}")
    print(f"  - Global orient shape: {person_data['global_orient'].shape}")
    print(f"  - Translation shape: {person_data['transl'].shape}")
    print(f"  - Body pose shape: {person_data['body_pose'].shape}")
    
    return person_data

def create_smplx_meshes_from_core4d(person_data, smplx_model_dir, device="cpu"):
    """Create SMPLX meshes from CORE4D person data"""
    print("Creating SMPLX model and generating meshes...")
    
    # Check if CUDA is available, otherwise use CPU
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("⚠️ CUDA not available, switching to CPU")
        device = "cpu"
    
    n_frames = person_data['n_frames']
    
    try:
        # Create SMPLX model
        smplx_model = create_smplx(
            smplx_model_dir,
            model_type='smplx',
            gender='neutral',
            batch_size=1,
            use_face_contour=False,
            num_betas=10,
            num_expression_coeffs=10,
            ext='npz',
            use_pca=True,
            num_pca_comps=12,
            flat_hand_mean=True
        )
        smplx_model.to(device)
        print("✓ SMPLX model created successfully")
        
    except Exception as e:
        print(f"❌ SMPLX model creation failed: {e}")
        print("Using simplified conversion without full SMPLX meshes...")
        return None, None
    
    # Generate meshes for each frame
    vertices_list = []
    joints_list = []
    
    print("Generating SMPLX meshes for each frame...")
    for frame_idx in tqdm(range(n_frames)):
        try:
            # Prepare parameters for this frame
            betas = torch.tensor(person_data['betas'][frame_idx], device=device, dtype=torch.float32)
            global_orient = torch.tensor(person_data['global_orient'][frame_idx], device=device, dtype=torch.float32)
            transl = torch.tensor(person_data['transl'][frame_idx], device=device, dtype=torch.float32)
            body_pose = torch.tensor(person_data['body_pose'][frame_idx], device=device, dtype=torch.float32)
            left_hand_pose = torch.tensor(person_data['left_hand_pose'][frame_idx], device=device, dtype=torch.float32)
            right_hand_pose = torch.tensor(person_data['right_hand_pose'][frame_idx], device=device, dtype=torch.float32)
            
            # Forward pass through SMPLX
            output = smplx_model(
                betas=betas,
                global_orient=global_orient,
                transl=transl,
                body_pose=body_pose,
                left_hand_pose=left_hand_pose,
                right_hand_pose=right_hand_pose
            )
            
            vertices_list.append(output.vertices.detach().cpu().numpy()[0])
            joints_list.append(output.joints.detach().cpu().numpy()[0])
            
        except Exception as e:
            print(f"❌ Frame {frame_idx} failed: {e}")
            # Use previous frame if available, otherwise skip
            if vertices_list:
                vertices_list.append(vertices_list[-1])
                joints_list.append(joints_list[-1])
    
    if vertices_list:
        vertices = np.array(vertices_list)  # [T, V, 3]
        joints = np.array(joints_list)      # [T, J, 3]
        faces = smplx_model.faces_tensor.detach().cpu().numpy()
        
        print(f"✓ Generated meshes: {vertices.shape[0]} frames, {vertices.shape[1]} vertices")
        return vertices, joints, faces
    else:
        print("❌ No meshes generated")
        return None, None, None

def convert_to_maya_coordinates(pos):
    """
    Convert from SMPL coordinate system to Maya coordinate system for Unity loading
    Based on Unity code: Vector3(-mayaPos.x, mayaPos.z, -mayaPos.y)
    So Maya position should be: (-unityPos.x, -unityPos.z, unityPos.y)
    """
    # Return position as-is since Unity will do the conversion
    return pos.copy()

def create_stick_figure_visualization(joints, output_path, title="CORE4D Stick Figure", fps=20):
    """Create stick figure animation from joint positions"""
    # Use joints as-is without coordinate transformation
    joints_fixed = joints if joints is not None else None
    T, num_joints, _ = joints_fixed.shape
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    def animate(frame):
        ax.clear()
        joint_pos = joints_fixed[frame]
        
        # Plot joints
        ax.scatter(joint_pos[:, 0], joint_pos[:, 1], joint_pos[:, 2], 
                  c='red', s=60, alpha=0.8)
        
        # Plot connections (use available joints)
        for start, end in SMPLX_CONNECTIONS:
            if start < len(joint_pos) and end < len(joint_pos):
                ax.plot([joint_pos[start, 0], joint_pos[end, 0]],
                       [joint_pos[start, 1], joint_pos[end, 1]], 
                       [joint_pos[start, 2], joint_pos[end, 2]], 
                       'b-', linewidth=2, alpha=0.7)
        
        # Set proper axis limits for Unity coordinate system
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-0.5, 2.5)  # Y is up in Unity
        ax.set_zlim(-1.5, 1.5)
        
        ax.set_xlabel('X (Left-Right)')
        ax.set_ylabel('Y (Up-Down)')
        ax.set_zlabel('Z (Forward-Back)')
        ax.set_title(f"{title} - Frame {frame+1}/{T}")
        
        # Set view angle for Unity perspective (looking from front)
        ax.view_init(elev=10, azim=0)  # Changed azim from 45 to 0 to see from front
    
    anim = FuncAnimation(fig, animate, frames=T, interval=1000//fps, repeat=True)
    
    try:
        anim.save(output_path, writer='ffmpeg', fps=fps, bitrate=1800)
        plt.close()
        print(f"✓ Stick figure animation saved: {output_path}")
        return True
    except Exception as e:
        print(f"⚠️ Stick figure animation failed: {e}")
        plt.close()
        return False

def quaternion_multiply(q1, q2):
    """Multiply two quaternions [w, x, y, z]"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,  # w
        w1*x2 + x1*w2 + y1*z2 - z1*y2,  # x
        w1*y2 - x1*z2 + y1*w2 + z1*x2,  # y
        w1*z2 + x1*y2 - y1*x2 + z1*w2   # z
    ])

def axis_angle_to_quaternion_maya(axis_angle):
    """Convert axis-angle rotation to quaternion in Maya format [w, x, y, z] for Unity script"""
    angle = np.linalg.norm(axis_angle)
    if angle < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])
    
    axis = axis_angle / angle
    
    # Simple axis-angle to quaternion conversion without coordinate transformation
    # Let Unity handle the coordinate conversion in the script
    half_angle = angle * 0.5
    sin_half = np.sin(half_angle)
    cos_half = np.cos(half_angle)
    
    # Standard quaternion in [w, x, y, z] format
    maya_quat = np.array([
        cos_half,
        axis[0] * sin_half,
        axis[1] * sin_half,
        axis[2] * sin_half
    ])
    
    return maya_quat

def convert_core4d_to_unity_json(person_data, description="CORE4D Animation", fps=20):
    """Convert CORE4D person data to Unity JSON format"""
    print("Converting CORE4D data to Unity JSON format...")
    
    n_frames = person_data['n_frames']
    
    # Fix orientations for Unity coordinate system - handle the shape properly
    transl_data = person_data['transl'].squeeze()  # Remove extra dimensions
    if len(transl_data.shape) == 1:  # If squeezed too much, reshape
        transl_data = transl_data.reshape(1, -1)
    
    # Use translations as-is without coordinate transformation
    translations_fixed = transl_data.copy()
    
    # Create a 180-degree rotation around Y-axis to fix facing direction
    # This quaternion rotates the character to face the correct direction
    y_180_quat = np.array([0.0, 0.0, 1.0, 0.0])  # 180 degrees around Y-axis
    
    # Convert poses to quaternions
    poses = []
    for t in range(n_frames):
        frame_quats = []
        
        # Root orientation (global_orient) - apply 180-degree Y rotation to fix facing
        global_orient = person_data['global_orient'][t].squeeze()
        root_quat = axis_angle_to_quaternion_maya(global_orient)
        
        # Apply 180-degree rotation around Y-axis to make character face forward
        corrected_root_quat = quaternion_multiply(y_180_quat, root_quat)
        frame_quats.append([float(corrected_root_quat[0]), float(corrected_root_quat[1]), 
                           float(corrected_root_quat[2]), float(corrected_root_quat[3])])
        
        # Body pose (21 joints for SMPLX body)
        body_pose = person_data['body_pose'][t].squeeze()  # Remove batch dimension
        for j in range(min(21, body_pose.shape[0])):  # Handle variable joint count
            joint_aa = body_pose[j]
            joint_quat = axis_angle_to_quaternion_maya(joint_aa)
            frame_quats.append([float(joint_quat[0]), float(joint_quat[1]), 
                               float(joint_quat[2]), float(joint_quat[3])])
        
        # Hand poses - simplified as identity quaternions for Unity compatibility
        # Add 2 hand rotations (left and right)
        for _ in range(2):  # Left and right hand
            frame_quats.append([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
        
        poses.append(frame_quats)
    
    # Convert translations with Unity coordinate fix
    trans = []
    for t in range(n_frames):
        if len(translations_fixed.shape) == 2:
            fixed_trans = translations_fixed[t]
        else:
            fixed_trans = translations_fixed
        trans.append([float(fixed_trans[0]), float(fixed_trans[1]), float(fixed_trans[2])])
    
    # Get betas (shape parameters) - handle the shape properly
    betas_data = person_data['betas'][0].squeeze()  # First frame
    if hasattr(betas_data, '__len__') and len(betas_data) >= 10:
        betas_list = [float(betas_data[i]) for i in range(10)]
    else:
        # Default betas if data is malformed
        betas_list = [0.0] * 10
    
    # Create Unity format
    unity_data = {
        "gender": "neutral",
        "fps": int(fps),
        "betas": betas_list,
        "trans": trans,
        "poses": poses,
        "num_frames": n_frames,
        "description": description,
        "coordinate_system": "Maya_for_Unity_Conversion",
        "orientation_fixed": True,
        "source": "CORE4D_Synthetic",
        "person": PERSON_TO_CONVERT,
        "note": "Data in Maya format for Unity SMPLAnimationPlayer script conversion"
    }
    
    print(f"✓ Converted to Unity format:")
    print(f"  - Frames: {unity_data['num_frames']}")
    print(f"  - Joints per frame: {len(unity_data['poses'][0])}")
    print(f"  - FPS: {unity_data['fps']}")
    print(f"  - Coordinate system: {unity_data['coordinate_system']}")
    
    return unity_data

def main():
    """Main conversion pipeline"""
    print("🎮 CORE4D to Unity Animation Converter")
    print("=" * 50)
    print(f"📋 Configuration:")
    print(f"   Sequence: {SEQUENCE_PATH}")
    print(f"   Person: {PERSON_TO_CONVERT}")
    print(f"   Output: {OUTPUT_BASE_DIR}")
    print(f"   FPS: {FPS}")
    print(f"   Create debug videos: {CREATE_DEBUG_VIDEOS}")
    
    try:
        # Create output directories
        os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
        debug_dir = os.path.join(OUTPUT_BASE_DIR, "debug_visualizations")
        unity_dir = os.path.join(OUTPUT_BASE_DIR, "unity_animations")
        os.makedirs(debug_dir, exist_ok=True)
        os.makedirs(unity_dir, exist_ok=True)
        
        # Step 1: Load CORE4D data
        print(f"\n🎯 STEP 1: Loading CORE4D Data")
        person_data = load_core4d_data(SEQUENCE_PATH, PERSON_TO_CONVERT)
        
        # Step 2: Create SMPLX meshes (optional, for visualization)
        print(f"\n🎯 STEP 2: Creating SMPLX Meshes")
        try:
            result = create_smplx_meshes_from_core4d(person_data, SMPLX_MODEL_DIR)
            if result is None:
                vertices, joints, faces = None, None, None
            else:
                vertices, joints, faces = result
        except:
            vertices, joints, faces = None, None, None
            print("⚠️ SMPLX mesh creation skipped due to compatibility issues")
        
        # Step 3: Create debug visualizations (simplified)
        if CREATE_DEBUG_VIDEOS:
            print(f"\n🎯 STEP 3: Creating Debug Visualizations")
            if joints is not None:
                stick_path = os.path.join(debug_dir, f"core4d_{PERSON_TO_CONVERT}_stick.mp4")
                create_stick_figure_visualization(joints, stick_path, 
                                                f"CORE4D {PERSON_TO_CONVERT.title()}", FPS)
            else:
                print("⚠️ Skipping stick figure visualization (no joint data available)")
        
        # Step 4: Convert to Unity JSON
        print(f"\n🎯 STEP 4: Converting to Unity JSON")
        description = f"CORE4D synthetic animation - {PERSON_TO_CONVERT} - table interaction"
        unity_data = convert_core4d_to_unity_json(person_data, description, FPS)
        
        # Save Unity JSON
        unity_path = os.path.join(unity_dir, f"core4d_{PERSON_TO_CONVERT}_animation.json")
        with open(unity_path, 'w') as f:
            json.dump(unity_data, f, indent=2)
        
        print(f"\n🎉 CONVERSION COMPLETE!")
        print(f"=" * 50)
        print(f"✅ Successfully converted CORE4D {PERSON_TO_CONVERT} animation")
        print(f"📁 Output files:")
        print(f"   🎮 Unity JSON: {unity_path}")
        if CREATE_DEBUG_VIDEOS and joints is not None:
            print(f"   🎬 Debug video: {stick_path}")
        elif CREATE_DEBUG_VIDEOS:
            print(f"   ⚠️ Debug video skipped (SMPLX issues)")
        
        print(f"\n📊 Animation Details:")
        print(f"   - Frames: {unity_data['num_frames']}")
        print(f"   - Duration: {unity_data['num_frames']/FPS:.1f} seconds")
        print(f"   - Joints: {len(unity_data['poses'][0])}")
        print(f"   - Description: {description}")
        
        print(f"\n🚀 Next Steps:")
        print(f"   1. Copy the JSON file to your Unity project")
        print(f"   2. Use Unity SMPL Animation Converter to import")
        print(f"   3. Character will be oriented correctly (Y-up)")
        print(f"   4. Animation shows person interacting with table")
        
        # Save a summary file
        summary_path = os.path.join(OUTPUT_BASE_DIR, "conversion_summary.txt")
        with open(summary_path, 'w') as f:
            f.write(f"CORE4D to Unity Conversion Summary\n")
            f.write(f"==================================\n")
            f.write(f"Source: {SEQUENCE_PATH}\n")
            f.write(f"Person: {PERSON_TO_CONVERT}\n")
            f.write(f"Frames: {unity_data['num_frames']}\n")
            f.write(f"Duration: {unity_data['num_frames']/FPS:.1f}s\n")
            f.write(f"FPS: {FPS}\n")
            f.write(f"Unity JSON: {os.path.basename(unity_path)}\n")
            f.write(f"Description: {description}\n")
        
        print(f"📄 Summary saved: {summary_path}")
        
    except Exception as e:
        print(f"\n❌ Conversion failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()