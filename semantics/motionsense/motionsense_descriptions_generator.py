# motionsense_descriptions_generator.py
import json

MOTIONSENSE_ACTIVITY_LABELS = [
    "walking",
    "jogging",
    "upstairs", # Ascending stairs
    "downstairs", # Descending stairs
    "sitting",
    "standing"
]

# --- Constants for MotionSense ---
SAMPLING_RATE_HZ = 50
WINDOW_SIZE_SECONDS = 2.56
SAMPLES_PER_WINDOW = int(SAMPLING_RATE_HZ * WINDOW_SIZE_SECONDS) # 128 samples

# --- Helper function for sensor descriptions ---
def get_motionsense_sensor_pattern_descriptions(activity_name):
    """
    Provides qualitative descriptions of expected sensor patterns
    for a phone's accelerometer and gyroscope, considering a 2.56-second window at 50Hz.
    Assumes phone is likely in a pocket or held.
    """
    patterns = {
        # Default for static/low activity
        "phone_accel": f"Low magnitude, low variance across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector prominent, reflecting phone orientation.",
        "phone_gyro": f"Very low angular velocity, near zero across the {SAMPLES_PER_WINDOW}-sample window."
    }

    if activity_name == "sitting":
        patterns["phone_accel"] = f"Low magnitude, stable, reflecting phone's orientation (e.g., on a table, in lap, or pocket of a seated person) across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector is key."
        patterns["phone_gyro"] = f"Very low angular velocity, unless phone is being actively handled, then brief aperiodic rotations might occur within the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "standing":
        patterns["phone_accel"] = f"Low magnitude, very stable if person is still, reflecting phone's orientation (e.g., in pocket, hand) across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector is key."
        patterns["phone_gyro"] = f"Very low angular velocity if person is still, unless phone is handled, then brief aperiodic rotations might occur within the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "walking": # Approx 1-2 steps/sec -> 2.56-5.12 steps (1-2.5 cycles) in 2.56s
        cycles_walk = "1-2 full gait cycles" # Adjusted for 2.56s window
        patterns["phone_accel"] = f"Cyclical impacts and accelerations showing {cycles_walk}, moderate magnitude, periodic over the {SAMPLES_PER_WINDOW}-sample window. Pattern reflects thigh/torso movement if in pocket, or hand swing."
        patterns["phone_gyro"] = f"Cyclical angular velocity changes with leg/body swing, showing {cycles_walk}, moderate magnitude, over the {SAMPLES_PER_WINDOW}-sample window. Pattern depends on phone location (pocket vs hand)."
    elif activity_name == "jogging": # Approx 2-3 steps/sec -> 5.12-7.68 steps (2.5-3.5 cycles) in 2.56s
        cycles_run = "2-3 full gait cycles" # Adjusted for 2.56s window
        patterns["phone_accel"] = f"Cyclical high impacts and accelerations showing {cycles_run}, high magnitude, periodic over the {SAMPLES_PER_WINDOW}-sample window. More pronounced than walking."
        patterns["phone_gyro"] = f"Cyclical high angular velocity changes with leg/body swing, showing {cycles_run}, high magnitude, over the {SAMPLES_PER_WINDOW}-sample window. More pronounced than walking."
    elif activity_name == "upstairs": # Approx 1 step/sec -> 2-3 steps in 2.56s
        stair_steps = "2-3 distinct steps"
        patterns["phone_accel"] = f"Cyclical impacts with distinct lift phase for {stair_steps}, higher vertical component than walking, over the {SAMPLES_PER_WINDOW}-sample window. May show more irregular jolts if phone is in pocket."
        patterns["phone_gyro"] = f"Cyclical angular velocity, distinct pattern for lifting and placing foot for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window. Torso/thigh rotation components visible."
    elif activity_name == "downstairs": # Approx 1 step/sec -> 2-3 steps in 2.56s
        stair_steps = "2-3 distinct steps"
        patterns["phone_accel"] = f"Cyclical impacts with distinct lowering phase for {stair_steps}, controlled descent, prominent vertical changes over the {SAMPLES_PER_WINDOW}-sample window. Potential for jolts."
        patterns["phone_gyro"] = f"Cyclical angular velocity, distinct pattern for lowering and placing foot for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window. Torso/thigh rotation components visible."

    return patterns

# --- General descriptions ---
GENERAL_DESCRIPTIONS = {
    "sitting": f"Person is in a seated position, largely static over a {WINDOW_SIZE_SECONDS}-second period. Phone is likely still or has minor incidental movements.",
    "standing": f"Person is upright, stationary, on their feet, largely static over a {WINDOW_SIZE_SECONDS}-second period. Phone is likely still or has minor incidental movements.",
    "walking": f"Person is moving at a regular pace by repeatedly lifting and setting down each foot, exhibiting one or two full gait cycles within a {WINDOW_SIZE_SECONDS}-second window. Phone experiences cyclical motion.",
    "jogging": f"Person is moving rapidly on foot, exhibiting two to three quick gait cycles within a {WINDOW_SIZE_SECONDS}-second window. Phone experiences more intense cyclical motion than walking.",
    "upstairs": f"Person is moving upwards on a flight of stairs, taking two to three steps within a {WINDOW_SIZE_SECONDS}-second window. Phone shows distinct vertical lift patterns.",
    "downstairs": f"Person is moving downwards on a flight of stairs, taking two to three steps within a {WINDOW_SIZE_SECONDS}-second window. Phone shows distinct vertical drop patterns."
}

def generate_full_motionsense_activity_descriptions():
    full_descriptions = {}
    for activity_name in MOTIONSENSE_ACTIVITY_LABELS:
        general_desc = GENERAL_DESCRIPTIONS.get(activity_name, f"Activity: {activity_name}")
        sensor_patterns = get_motionsense_sensor_pattern_descriptions(activity_name)

        full_desc = f"Dataset: MotionSense. Activity: {activity_name.capitalize()}. Phone-based IMU. Sampling rate: {SAMPLING_RATE_HZ}Hz. Window size: {WINDOW_SIZE_SECONDS} seconds ({SAMPLES_PER_WINDOW} samples per sensor channel).\n"
        full_desc += f"General description: {general_desc}\n"
        full_desc += f"Phone accelerometer signals over the window: {sensor_patterns['phone_accel']}\n"
        full_desc += f"Phone gyroscope signals over the window: {sensor_patterns['phone_gyro']}"
        
        full_descriptions[activity_name] = full_desc
    return full_descriptions

if __name__ == "__main__":
    activity_detailed_descriptions = generate_full_motionsense_activity_descriptions()
    
    for activity, desc in activity_detailed_descriptions.items():
        print(f"--- {activity.upper()} ---")
        print(desc)
        print("\n" + "="*80 + "\n")

    output_filename = "motionsense_detailed_activity_descriptions.json"
    with open(output_filename, "w") as f:
        json.dump(activity_detailed_descriptions, f, indent=2)
    print(f"MotionSense detailed descriptions saved to {output_filename}")