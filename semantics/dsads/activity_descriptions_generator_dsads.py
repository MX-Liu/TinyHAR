# activity_descriptions_generator_dsads.py

DSADS_ACTIVITY_LABELS = [
    "Sitting", "Standing", "Lying on Back", "Lying on Right Side",
    "Ascending Stairs", "Descending Stairs", "Standing in an Elevator Still",
    "Moving in an Elevator Up/Down", "Walking in a Parking Lot",
    "Walking on a Treadmill (flat)", "Walking on a Treadmill (15 deg incline)",
    "Running on a Treadmill (8 km/h)", "Exercising on a Stepper",
    "Exercising on a Cross Trainer", "Cycling on an Exercise Bike (horizontal)",
    "Cycling on an Exercise Bike (vertical)", "Rowing", "Jumping", "Playing Basketball"
]
NUM_DSADS_CLASSES = len(DSADS_ACTIVITY_LABELS)

# --- Constants based on DSADS setup ---
SAMPLING_RATE_HZ = 25
WINDOW_SIZE_SECONDS = 5
SAMPLES_PER_WINDOW = int(SAMPLING_RATE_HZ * WINDOW_SIZE_SECONDS) # 125 samples

# --- Helper function for sensor descriptions (DSADS: Multiple IMUs) ---
def get_dsads_sensor_pattern_descriptions(activity_name):
    """
    Provides qualitative descriptions of expected IMU patterns for DSADS activities,
    considering a 5-second window at 25Hz.
    Focuses on Accelerometer and Gyroscope for Torso, Arms, and Legs.
    """
    default_accel_desc = f"Low magnitude, low variance across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector prominent."
    default_gyro_desc = f"Very low angular velocity, near zero across the {SAMPLES_PER_WINDOW}-sample window."

    patterns = {
        "torso_accel": default_accel_desc, "torso_gyro": default_gyro_desc,
        "right_arm_accel": default_accel_desc, "right_arm_gyro": default_gyro_desc,
        "left_arm_accel": default_accel_desc, "left_arm_gyro": default_gyro_desc,
        "right_leg_accel": default_accel_desc, "right_leg_gyro": default_gyro_desc,
        "left_leg_accel": default_accel_desc, "left_leg_gyro": default_gyro_desc,
    }
    
    # Helper for arm symmetry (can be overridden if activity is asymmetric)
    def set_symmetric_arms(accel_desc, gyro_desc):
        patterns["right_arm_accel"] = accel_desc
        patterns["left_arm_accel"] = accel_desc
        patterns["right_arm_gyro"] = gyro_desc
        patterns["left_arm_gyro"] = gyro_desc

    def set_symmetric_legs(accel_desc, gyro_desc):
        patterns["right_leg_accel"] = accel_desc
        patterns["left_leg_accel"] = accel_desc
        patterns["right_leg_gyro"] = gyro_desc
        patterns["left_leg_gyro"] = gyro_desc

    if activity_name == "Sitting":
        patterns["torso_accel"] += " Indicates stable seated posture."
        set_symmetric_arms(f"Variable, can be static or show aperiodic movements (e.g., resting, minor gestures) within the {WINDOW_SIZE_SECONDS}s window.",
                           f"Variable, can be static or show aperiodic rotations within the {WINDOW_SIZE_SECONDS}s window.")
        set_symmetric_legs(default_accel_desc + " Stable, reflecting bent, resting legs.",
                           default_gyro_desc + " Typically very low.")
    elif activity_name == "Standing":
        patterns["torso_accel"] += " Indicates stable upright posture."
        set_symmetric_arms(f"Variable, often at rest by sides or minor aperiodic movements within the {WINDOW_SIZE_SECONDS}s window.",
                           f"Variable, often at rest or minor aperiodic rotations within the {WINDOW_SIZE_SECONDS}s window.")
        set_symmetric_legs(default_accel_desc + " Very stable, reflecting standing posture.",
                           default_gyro_desc)
    elif activity_name == "Lying on Back":
        patterns["torso_accel"] = f"Stable horizontal posture on back, gravity prominent on specific axis. Low variance over {SAMPLES_PER_WINDOW} samples."
        set_symmetric_arms(f"Typically low magnitude and variance unless specific movements occur within the {WINDOW_SIZE_SECONDS}s window.",
                           f"Typically very low angular velocity unless specific rotations occur within the {WINDOW_SIZE_SECONDS}s window.")
        set_symmetric_legs(f"Stable, reflecting resting horizontal legs. Low variance over {SAMPLES_PER_WINDOW} samples.",
                           default_gyro_desc)
    elif activity_name == "Lying on Right Side":
        patterns["torso_accel"] = f"Stable horizontal posture on right side, gravity vector orientation distinct. Low variance over {SAMPLES_PER_WINDOW} samples."
        # Arms might be positioned differently
        patterns["right_arm_accel"] = f"Potentially compressed or stable under body; low magnitude, low variance."
        patterns["right_arm_gyro"] = default_gyro_desc
        patterns["left_arm_accel"] = f"Variable, could be resting on body or side; low to moderate variance."
        patterns["left_arm_gyro"] = f"Variable, corresponding to position."
        set_symmetric_legs(f"Stable, reflecting resting horizontal legs, potentially stacked. Low variance over {SAMPLES_PER_WINDOW} samples.",
                           default_gyro_desc)
    elif activity_name == "Ascending Stairs" or activity_name == "Descending Stairs": # Approx 0.5-1 step/sec -> 2-5 steps in 5s
        stair_steps = "3-6 distinct steps"
        lift_phase = "distinct lift phase" if "Ascending" in activity_name else "distinct lowering phase"
        patterns["torso_accel"] = f"Noticeable vertical displacement per step and periodic forward motion for {stair_steps} over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["torso_gyro"] = f"Some sway and minor pitch changes related to stair climbing/descending, repeating with {stair_steps}."
        arm_swing_desc = f"If arms swing, cyclical motion for {stair_steps}; otherwise variable (e.g., handrail use)."
        set_symmetric_arms(arm_swing_desc, arm_swing_desc.replace("motion", "angular velocity"))
        leg_motion_desc = f"Cyclical impacts with {lift_phase} for {stair_steps}. Higher vertical component than flat walking."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("impacts", "angular velocity changes"))
    elif activity_name == "Standing in an Elevator Still":
        patterns["torso_accel"] = f"Very stable upright posture. Minimal variance within the {SAMPLES_PER_WINDOW}-sample window unless slight sway."
        set_symmetric_arms(default_accel_desc, default_gyro_desc) # Assuming arms at rest
        set_symmetric_legs(default_accel_desc + " Very stable.", default_gyro_desc)
    elif activity_name == "Moving in an Elevator Up/Down":
        # This is tricky as the 5s window might catch acceleration, constant velocity, or deceleration.
        patterns["torso_accel"] = f"Shows brief periods of increased/decreased vertical acceleration at start/end of movement, or constant velocity (gravity only) during smooth motion within the {SAMPLES_PER_WINDOW}-sample window. Low variance during constant motion."
        patterns["torso_gyro"] = default_gyro_desc # Elevator movement is primarily linear
        set_symmetric_arms(default_accel_desc, default_gyro_desc)
        set_symmetric_legs(default_accel_desc, default_gyro_desc)
    elif "Walking" in activity_name: # Covers Parking Lot, Treadmill flat/incline
        walk_cycles = "5-8 full gait cycles" if "Parking Lot" in activity_name else "6-9 full gait cycles" # Treadmill might be more consistent
        incline_effect = "Slightly altered gait pattern due to incline, possibly more effort." if "incline" in activity_name else ""
        patterns["torso_accel"] = f"Moderate vertical oscillation and periodic forward acceleration for {walk_cycles}. {incline_effect}."
        patterns["torso_gyro"] = f"Small angular velocity for torso sway, repeating with {walk_cycles}."
        arm_swing_desc = f"Cyclical swinging motion for {walk_cycles}, moderate magnitude."
        set_symmetric_arms(arm_swing_desc, arm_swing_desc.replace("motion", "angular velocity"))
        leg_motion_desc = f"Cyclical impacts and accelerations for {walk_cycles}, moderate magnitude. {incline_effect}"
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("impacts", "angular velocity changes"))
    elif activity_name == "Running on a Treadmill (8 km/h)": # Approx 2-3 steps/sec -> 10-15 steps (5-7.5 cycles) in 5s
        run_cycles = "7-10 full gait cycles"
        patterns["torso_accel"] = f"High vertical oscillation and strong periodic forward acceleration for {run_cycles}."
        patterns["torso_gyro"] = f"Larger angular velocity for torso sway/rotation than walking, repeating with {run_cycles}."
        arm_swing_desc = f"Strong cyclical swinging motion for {run_cycles}, high magnitude."
        set_symmetric_arms(arm_swing_desc, arm_swing_desc.replace("motion", "angular velocity"))
        leg_motion_desc = f"Cyclical high impacts and accelerations for {run_cycles}, high magnitude."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("impacts", "angular velocity changes"))
    elif activity_name == "Exercising on a Stepper": # Repetitive up-down leg motion
        step_cycles = "many (e.g., 10-20) stepping motions" # Higher frequency
        patterns["torso_accel"] = "Relatively stable or slight bobbing motion corresponding to steps."
        patterns["torso_gyro"] = "Minimal torso rotation, mostly stable."
        set_symmetric_arms(f"Often holding handles, so low magnitude, low variance; or slight movement if not holding on.", default_gyro_desc)
        leg_motion_desc = f"Repetitive, cyclical up-and-down acceleration patterns for {step_cycles}."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("acceleration patterns", "angular velocity"))
    elif activity_name == "Exercising on a Cross Trainer": # Coordinated arm and leg motion
        cross_train_cycles = "multiple (e.g., 5-8) coordinated push-pull and stepping cycles"
        patterns["torso_accel"] = "Smooth, moderate oscillation, some sway."
        patterns["torso_gyro"] = "Smooth, cyclical torso rotation/sway corresponding to limb movements."
        arm_motion_desc = f"Reciprocal push-pull motion, cyclical with {cross_train_cycles}, moderate to high magnitude."
        set_symmetric_arms(arm_motion_desc, arm_motion_desc.replace("motion", "angular velocity"))
        leg_motion_desc = f"Elliptical stepping motion, cyclical with {cross_train_cycles}, moderate magnitude."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("motion", "angular velocity"))
    elif "Cycling on an Exercise Bike" in activity_name: # Horizontal or Vertical
        pedal_cycles = "6-10 pedal revolutions" # Assuming moderate cadence
        bike_type = "horizontal (recumbent)" if "horizontal" in activity_name else "vertical (upright)"
        patterns["torso_accel"] = f"Relatively stable, possibly slight lean depending on {bike_type} posture. Low magnitude."
        patterns["torso_gyro"] = "Minimal torso rotation unless actively leaning."
        set_symmetric_arms(f"Resting on handlebars or sides, low magnitude, low variance for {bike_type} cycling.", default_gyro_desc)
        leg_motion_desc = f"Cyclical acceleration due to pedaling for {pedal_cycles}, moderate to high magnitude."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("acceleration", "angular velocity"))
    elif activity_name == "Rowing": # Coordinated pull and push
        rowing_strokes = "3-6 full rowing strokes"
        patterns["torso_accel"] = f"Cyclical forward-backward leaning motion synchronized with strokes, showing {rowing_strokes}."
        patterns["torso_gyro"] = f"Cyclical pitch changes (leaning) and some yaw if torso twists, for {rowing_strokes}."
        arm_motion_desc = f"Strong pull phase followed by extension, cyclical with {rowing_strokes}."
        set_symmetric_arms(arm_motion_desc, arm_motion_desc.replace("phase", "angular velocity change"))
        leg_motion_desc = f"Strong push (extension) phase followed by flexion, cyclical with {rowing_strokes}."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("phase", "angular velocity change"))
    elif activity_name == "Jumping": # Assuming repeated jumps
        jumps = "several (e.g., 3-7) distinct jump-landing cycles"
        patterns["torso_accel"] = f"High impact vertical accelerations for {jumps} within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["torso_gyro"] = f"Possible minor pitch/roll adjustments during jumps, repeating with {jumps}."
        arm_motion_desc = f"Arms used for balance or propulsion, showing dynamic, often symmetric, movements synchronized with {jumps}."
        set_symmetric_arms(arm_motion_desc, arm_motion_desc.replace("movements", "angular velocities"))
        leg_motion_desc = f"Explosive push-off and landing impact accelerations for {jumps}."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("accelerations", "angular velocities"))
    elif activity_name == "Playing Basketball": # Highly variable, mix of running, jumping, dribbling, shooting
        patterns["torso_accel"] = f"Highly variable: bursts of running, sharp turns, vertical accelerations from jumps. Aperiodic and dynamic within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["torso_gyro"] = f"Highly variable: rapid rotations, twists, and turns. Aperiodic and dynamic."
        # Arms are extremely variable and often asymmetric
        patterns["right_arm_accel"] = f"Highly dynamic and variable due to dribbling, shooting, passing. Can be aperiodic or show brief repetitive patterns (dribbling)."
        patterns["right_arm_gyro"] = f"Highly dynamic and variable rotations for ball handling and shooting."
        patterns["left_arm_accel"] = f"Variable, often used for balance, defense, or off-hand ball control. Can differ significantly from right arm."
        patterns["left_arm_gyro"] = f"Variable, corresponding to its role."
        leg_motion_desc = f"Highly variable: running, shuffling, jumping, sudden stops. Aperiodic and dynamic."
        set_symmetric_legs(leg_motion_desc, leg_motion_desc.replace("running", "rapid angular velocity changes"))

    return patterns

# --- General descriptions for DSADS ---
DSADS_GENERAL_DESCRIPTIONS = {
    # Basic Postures
    "Sitting": f"Person is in a seated position, body largely static over a {WINDOW_SIZE_SECONDS}-second period.",
    "Standing": f"Person is upright, stationary on their feet, body very static over a {WINDOW_SIZE_SECONDS}-second period.",
    "Lying on Back": f"Person is resting horizontally on their back, minimal body movement over a {WINDOW_SIZE_SECONDS}-second period.",
    "Lying on Right Side": f"Person is resting horizontally on their right side, minimal body movement over a {WINDOW_SIZE_SECONDS}-second period.",
    # Locomotion
    "Ascending Stairs": f"Person is moving upwards on a flight of stairs, taking multiple steps within a {WINDOW_SIZE_SECONDS}-second window.",
    "Descending Stairs": f"Person is moving downwards on a flight of stairs, taking multiple steps within a {WINDOW_SIZE_SECONDS}-second window.",
    "Standing in an Elevator Still": f"Person is standing still inside an elevator, with minimal body movement during a {WINDOW_SIZE_SECONDS}-second window.",
    "Moving in an Elevator Up/Down": f"Person is inside an elevator that is actively moving vertically. The {WINDOW_SIZE_SECONDS}-second window may capture acceleration, constant velocity, or deceleration phases.",
    "Walking in a Parking Lot": f"Person is walking outdoors on a relatively flat surface, exhibiting several gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "Walking on a Treadmill (flat)": f"Person is walking on a treadmill at a constant speed on a flat surface, showing consistent gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "Walking on a Treadmill (15 deg incline)": f"Person is walking on an inclined treadmill, requiring more effort per step, showing consistent but modified gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    # Sports / Exercise
    "Running on a Treadmill (8 km/h)": f"Person is running at a steady pace on a treadmill, exhibiting multiple rapid and high-impact gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "Exercising on a Stepper": f"Person is using a stepper machine, performing many repetitive up-and-down stepping motions with their legs within a {WINDOW_SIZE_SECONDS}-second window.",
    "Exercising on a Cross Trainer": f"Person is using a cross-trainer machine, involving coordinated, cyclical movements of arms and legs in an elliptical pattern within a {WINDOW_SIZE_SECONDS}-second window.",
    "Cycling on an Exercise Bike (horizontal)": f"Person is using a recumbent (horizontal) exercise bike, performing multiple pedaling cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "Cycling on an Exercise Bike (vertical)": f"Person is using an upright (vertical) exercise bike, performing multiple pedaling cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "Rowing": f"Person is using a rowing machine, performing several coordinated pulling and pushing strokes involving a full body movement within a {WINDOW_SIZE_SECONDS}-second window.",
    "Jumping": f"Person is performing repeated jumps in place, involving explosive push-offs and landings within a {WINDOW_SIZE_SECONDS}-second window.",
    "Playing Basketball": f"Person is actively engaged in a basketball game, exhibiting highly variable and dynamic movements including running, jumping, dribbling, and quick changes in direction within a {WINDOW_SIZE_SECONDS}-second window."
}


def generate_full_dsads_activity_descriptions():
    full_descriptions = {}
    for activity_name in DSADS_ACTIVITY_LABELS:
        general_desc = DSADS_GENERAL_DESCRIPTIONS.get(activity_name, f"Activity: {activity_name}")
        sensor_patterns = get_dsads_sensor_pattern_descriptions(activity_name)

        full_desc = f"Dataset: DSADS. Activity: {activity_name.capitalize()}. Sensors: 5 IMUs (Accelerometers & Gyroscopes on Torso, Right Arm, Left Arm, Right Leg, Left Leg). Sampling rate: {SAMPLING_RATE_HZ}Hz. Window size: {WINDOW_SIZE_SECONDS} seconds ({SAMPLES_PER_WINDOW} samples per sensor channel).\n"
        full_desc += f"General description: {general_desc}\n"
        full_desc += f"Torso Accelerometer signals over the window: {sensor_patterns['torso_accel']}\n"
        full_desc += f"Torso Gyroscope signals over the window: {sensor_patterns['torso_gyro']}\n"
        full_desc += f"Right Arm Accelerometer signals over the window: {sensor_patterns['right_arm_accel']}\n"
        full_desc += f"Right Arm Gyroscope signals over the window: {sensor_patterns['right_arm_gyro']}\n"
        full_desc += f"Left Arm Accelerometer signals over the window: {sensor_patterns['left_arm_accel']}\n"
        full_desc += f"Left Arm Gyroscope signals over the window: {sensor_patterns['left_arm_gyro']}\n"
        full_desc += f"Right Leg Accelerometer signals over the window: {sensor_patterns['right_leg_accel']}\n"
        full_desc += f"Right Leg Gyroscope signals over the window: {sensor_patterns['right_leg_gyro']}\n"
        full_desc += f"Left Leg Accelerometer signals over the window: {sensor_patterns['left_leg_accel']}\n"
        full_desc += f"Left Leg Gyroscope signals over the window: {sensor_patterns['left_leg_gyro']}"
        
        full_descriptions[activity_name] = full_desc
    return full_descriptions

if __name__ == "__main__":
    activity_detailed_descriptions_dsads = generate_full_dsads_activity_descriptions()
    # for activity, desc in activity_detailed_descriptions_dsads.items():
    #     print(f"--- {activity.upper()} ---")
    #     print(desc)
    #     print("\n" + "="*80 + "\n")

    import json
    output_filename = "dsads_detailed_activity_descriptions.json"
    with open(output_filename, "w") as f:
        json.dump(activity_detailed_descriptions_dsads, f, indent=2)
    print(f"Detailed DSADS descriptions saved to {output_filename}")