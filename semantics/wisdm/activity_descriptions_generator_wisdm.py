# activity_descriptions_generator_wisdm.py

WISDM_ACTIVITY_LABELS = [
    "Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"
]
NUM_WISDM_CLASSES = len(WISDM_ACTIVITY_LABELS)

# --- Constants based on a common WISDM setup ---
SAMPLING_RATE_HZ = 20
WINDOW_SIZE_SECONDS = 5 # Common WISDM window size
SAMPLES_PER_WINDOW = int(SAMPLING_RATE_HZ * WINDOW_SIZE_SECONDS) # 100 samples

# --- Helper function for sensor descriptions (WISDM: Accelerometer only) ---
def get_wisdm_sensor_pattern_descriptions(activity_name):
    """
    Provides qualitative descriptions of expected accelerometer patterns
    for WISDM activities, considering a 5-second window at 20Hz.
    """
    # Default for static/low activity
    default_accel_desc = f"Accelerometer shows low magnitude and low variance across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector prominent on one or more axes, indicating stable posture."

    patterns = {"accelerometer": default_accel_desc} # Only one sensor type

    if activity_name == "Walking": # Approx 1-2 steps/sec -> 5-10 steps (2.5-5 cycles) in 5s
        cycles_walk = "4-6 full gait cycles"
        patterns["accelerometer"] = f"Accelerometer shows cyclical impacts and accelerations representing {cycles_walk}, with moderate magnitude and clear periodicity over the {SAMPLES_PER_WINDOW}-sample window. Vertical axis (often Z) will show dominant oscillations."
    elif activity_name == "Jogging": # Approx 2-3 steps/sec -> 10-15 steps (5-7.5 cycles) in 5s
        cycles_run = "6-9 full gait cycles"
        patterns["accelerometer"] = f"Accelerometer shows cyclical high impacts and accelerations representing {cycles_run}, with high magnitude and clear periodicity over the {SAMPLES_PER_WINDOW}-sample window. Vertical axis shows strong, sharp oscillations."
    elif activity_name == "Upstairs": # Approx 0.5-1 step/sec -> 2-5 steps in 5s
        stair_steps = "3-6 distinct steps"
        patterns["accelerometer"] = f"Accelerometer shows cyclical impacts with a distinct lift phase for {stair_steps}. Higher vertical component and more effort visible compared to walking, over the {SAMPLES_PER_WINDOW}-sample window. Pattern may be less smooth than walking."
    elif activity_name == "Downstairs": # Approx 0.5-1 step/sec -> 2-5 steps in 5s
        stair_steps = "3-6 distinct steps"
        patterns["accelerometer"] = f"Accelerometer shows cyclical impacts with a distinct lowering phase for {stair_steps}, reflecting controlled descent. More pronounced impact peaks might be visible compared to walking, over the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "Sitting":
        patterns["accelerometer"] = f"Accelerometer shows very low magnitude and variance, stable gravity vector components across the {SAMPLES_PER_WINDOW}-sample window, indicating a static seated posture. Minor shifts might cause small, aperiodic deviations."
    elif activity_name == "Standing":
        patterns["accelerometer"] = f"Accelerometer shows very low magnitude and extremely low variance, with stable gravity vector components across the {SAMPLES_PER_WINDOW}-sample window, indicating a static upright posture. More stable than sitting."
    
    return patterns

# --- General descriptions for WISDM ---
WISDM_GENERAL_DESCRIPTIONS = {
    "Walking": f"Person is moving at a regular pace on a flat surface, exhibiting several gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "Jogging": f"Person is moving rapidly on a flat surface, faster than walking, with moments where both feet are off the ground, exhibiting multiple quick gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "Upstairs": f"Person is ascending a flight of stairs, taking multiple steps one at a time, showing a distinct upward effort within a {WINDOW_SIZE_SECONDS}-second window.",
    "Downstairs": f"Person is descending a flight of stairs, taking multiple steps one at a time, showing a controlled downward movement within a {WINDOW_SIZE_SECONDS}-second window.",
    "Sitting": f"Person is in a seated position, body largely static over a {WINDOW_SIZE_SECONDS}-second period.",
    "Standing": f"Person is upright, stationary on their feet, body very static over a {WINDOW_SIZE_SECONDS}-second period."
}

def generate_full_wisdm_activity_descriptions():
    full_descriptions = {}
    for activity_name in WISDM_ACTIVITY_LABELS:
        general_desc = WISDM_GENERAL_DESCRIPTIONS.get(activity_name, f"Activity: {activity_name}")
        sensor_patterns = get_wisdm_sensor_pattern_descriptions(activity_name)

        full_desc = f"Dataset: WISDM. Activity: {activity_name.capitalize()}. Sensor: 3-axis Accelerometer. Sampling rate: {SAMPLING_RATE_HZ}Hz. Window size: {WINDOW_SIZE_SECONDS} seconds ({SAMPLES_PER_WINDOW} samples per sensor channel).\n"
        full_desc += f"General description: {general_desc}\n"
        full_desc += f"Accelerometer (3-axis) signals over the window: {sensor_patterns['accelerometer']}"
        
        full_descriptions[activity_name] = full_desc
    return full_descriptions

if __name__ == "__main__":
    activity_detailed_descriptions_wisdm = generate_full_wisdm_activity_descriptions()
    for activity, desc in activity_detailed_descriptions_wisdm.items():
        print(f"--- {activity.upper()} ---")
        print(desc)
        print("\n" + "="*80 + "\n")

    import json
    output_filename = "wisdm_detailed_activity_descriptions.json"
    with open(output_filename, "w") as f:
        json.dump(activity_detailed_descriptions_wisdm, f, indent=2)
    print(f"Detailed WISDM descriptions saved to {output_filename}")