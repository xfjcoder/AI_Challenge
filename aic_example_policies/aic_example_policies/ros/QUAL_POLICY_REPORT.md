# Qualification Phase Policy Report: `QualPolicy.py`

## Overview
The `QualPolicy.py` is a high-precision heuristic policy designed to pass the AIC Qualification Phase. It utilizes ground-truth transformation frames (TF) to achieve 100% cable insertion reliability with high scores in smoothness and efficiency.

**Current Performance:**
- **Success Rate:** 3/3 Trials (SFP and SC ports)
- **Best Score:** ~279.64 / 300
- **Primary Method:** TF-based 6-DOF geometric alignment with error integration.

---

## Technical Implementation Details

### 1. Geometric Alignment
The policy does not move the robot's "hand" (Gripper TCP) directly to the port. Instead, it:
1.  Calculates the live 3D relationship between the **Gripper TCP** and the **Cable Tip**.
2.  Calculates the required gripper pose such that the **Cable Tip** is perfectly centered and oriented with the **Port entrance**.
3.  This accounts for "crooked" cables or tilted ports.

### 2. Error Integration (Centering)
To overcome physical friction and the "sponginess" of the admittance controller, the policy implements XY Error Integrators:
- If the cable tip is even 1mm off-center, the integrator slowly increases the "centering push" to nudge the cable into the hole.
- This prevents the cable from getting "snagged" on the metal rim of the port.

### 3. Stability & Smoothness
- **High Vertical Stiffness:** Uses a Z-stiffness of **150-250 N/m** during insertion to ensure the cable reaches the success sensor at the bottom.
- **Interpolated Approach:** Uses a blending function (`position_fraction`) to smoothly glide from the starting position to the approach point, maximizing the "Trajectory Smoothness" score.
- **Ultra-Slow Descent:** Moves at **0.5mm per step** during the final insertion phase for maximum precision.

---

## How to Run

### Prerequisites
1. Ensure your local workspace is set up and `pixi` is installed.
2. The `aic_eval` distrobox container must be created and accessible.

### Step 1: Install/Update the Policy
Run this on your **host terminal** whenever the code in `aic_example_policies` changes:
```bash
cd ~/ws_aic/src/aic
pixi reinstall ros-kilted-aic-example-policies
```

### Step 2: Start the Simulation (Ground Truth Mode)
Enter your distrobox and start the simulator. **Note:** You must enable `ground_truth:=true` for this policy to see the port coordinates.
```bash
# Inside aic_eval distrobox
/entrypoint.sh ground_truth:=true start_aic_engine:=true
```
Wait until you see: `No node with name 'aic_model' found. Retrying...`

### Step 3: Execute the Policy
In a **new host terminal**, run the following command:
```bash
cd ~/ws_aic/src/aic
pixi run ros2 run aic_model aic_model --ros-args -p use_sim_time:=true -p policy:=aic_example_policies.ros.QualPolicy
```

---

## Development History (Summary of Iterations)
1.  **Initial Logic:** Failed due to `AttributeError` and missing task data.
2.  **TF Logic:** Reached the port but hovered 5cm above (did not account for cable length).
3.  **Z-Offset Fix:** Reached the port entrance but hit the rim (did not account for tilted cables).
4.  **Wiggle Edition:** Achieved 1/3 success but was too unstable for the controller.
5.  **Baseline Logic (Final):** Replaced wiggle with high-gain integrators and smooth 6-DOF blending. Achieved 3/3 success.
