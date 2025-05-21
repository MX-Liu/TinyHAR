# hapt_descriptions_generator.py
import json

HAPT_ACTIVITY_LABELS = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
    "STAND_TO_SIT",
    "SIT_TO_STAND",
    "SIT_TO_LIE",
    "LIE_TO_SIT",
    "STAND_TO_LIE",
    "LIE_TO_STAND"
]

# --- Constants for HAPT ---
SAMPLING_RATE_HZ = 50
WINDOW_SIZE_SECONDS = 2.56
SAMPLES_PER_WINDOW = int(SAMPLING_RATE_HZ * WINDOW_SIZE_SECONDS) # 128 samples

# --- Helper function for sensor descriptions ---
def get_hapt_sensor_pattern_descriptions(activity_name):
    """
    Provides qualitative descriptions of expected sensor patterns
    for a waist-mounted phone's accelerometer and gyroscope,
    considering a 2.56-second window at 50Hz for HAPT dataset.
    """
    patterns = {
        "phone_accel": f"Signal pattern depends heavily on the activity within the {SAMPLES_PER_WINDOW}-sample window.",
        "phone_gyro": f"Signal pattern depends heavily on the activity within the {SAMPLES_PER_WINDOW}-sample window."
    }

    # --- Static and Dynamic Activities ---
    if activity_name == "SITTING":
        patterns["phone_accel"] = f"Low magnitude, stable, reflecting phone's orientation on waist of a seated person across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector prominent."
        patterns["phone_gyro"] = f"Very low angular velocity, near zero, as the torso is mostly still, across the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "STANDING":
        patterns["phone_accel"] = f"Low magnitude, very stable if person is still, reflecting phone's orientation on waist of a standing person across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector prominent."
        patterns["phone_gyro"] = f"Very low angular velocity if person is still, near zero, across the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "LAYING":
        patterns["phone_accel"] = f"Low magnitude, very stable, gravity vector prominent along a different axis compared to standing/sitting, reflecting phone's orientation on waist of a laying person across the {SAMPLES_PER_WINDOW}-sample window."
        patterns["phone_gyro"] = f"Very low angular velocity, near zero, as the body is still, across the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "WALKING":
        cycles_walk = "1-2 full gait cycles"
        patterns["phone_accel"] = f"Cyclical impacts and accelerations showing {cycles_walk}, moderate magnitude, periodic over the {SAMPLES_PER_WINDOW}-sample window, reflecting torso/hip movement."
        patterns["phone_gyro"] = f"Cyclical angular velocity changes with body sway and leg advancement, showing {cycles_walk}, moderate magnitude, over the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "WALKING_UPSTAIRS":
        stair_steps = "2-3 distinct steps"
        patterns["phone_accel"] = f"Cyclical impacts with distinct vertical lift component for {stair_steps}, higher magnitude vertical changes than walking, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["phone_gyro"] = f"Cyclical angular velocity, distinct pattern for lifting body per step for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window. More pronounced pitch/roll changes."
    elif activity_name == "WALKING_DOWNSTAIRS":
        stair_steps = "2-3 distinct steps"
        patterns["phone_accel"] = f"Cyclical impacts with distinct vertical drop component for {stair_steps}, controlled descent, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["phone_gyro"] = f"Cyclical angular velocity, distinct pattern for lowering body per step for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window. More pronounced pitch/roll changes."

    # --- Postural Transitions (these are key for HAPT) ---
    # Transitions are short, so the window might capture part of start state, transition, and part of end state, or just the transition.
    elif activity_name == "STAND_TO_SIT":
        patterns["phone_accel"] = f"Initial stable 'standing' pattern, followed by a distinct downward acceleration and deceleration as body lowers, then stabilizing into a 'sitting' pattern. The transition itself is brief (1-2s) within the {WINDOW_SIZE_SECONDS}s window."
        patterns["phone_gyro"] = f"Initial low angular velocity, then significant pitch/roll change as torso bends and hips flex during sitting motion, then stabilizing. Brief, large angular velocity peak."
    elif activity_name == "SIT_TO_STAND":
        patterns["phone_accel"] = f"Initial stable 'sitting' pattern, followed by an upward acceleration as body rises, then stabilizing into a 'standing' pattern. The transition is brief (1-2s) within the {WINDOW_SIZE_SECONDS}s window."
        patterns["phone_gyro"] = f"Initial low angular velocity, then significant pitch/roll change as torso straightens and hips extend, then stabilizing. Brief, large angular velocity peak."
    elif activity_name == "SIT_TO_LIE":
        patterns["phone_accel"] = f"Initial 'sitting' pattern, followed by a complex motion involving backward lean and body extension, resulting in change of gravity vector orientation to 'laying'. Transition can be 1-2.5s within the {WINDOW_SIZE_SECONDS}s window."
        patterns["phone_gyro"] = f"Initial low angular velocity, then large, complex pitch and roll changes as torso leans back and body orients horizontally. May see multiple peaks or sustained rotation."
    elif activity_name == "LIE_TO_SIT":
        patterns["phone_accel"] = f"Initial 'laying' pattern, followed by upward and forward acceleration (e.g., sit-up motion), changing gravity vector to 'sitting' orientation. Transition can be 1-2.5s within the {WINDOW_SIZE_SECONDS}s window."
        patterns["phone_gyro"] = f"Initial low angular velocity, then large, complex pitch and roll changes as torso rises. May see multiple peaks or sustained rotation."
    elif activity_name == "STAND_TO_LIE": # Often a more complex/longer transition
        patterns["phone_accel"] = f"Initial 'standing' pattern, followed by a sequence of lowering (squat/bend) and body extension, changing gravity vector to 'laying'. May capture entire or partial transition within {WINDOW_SIZE_SECONDS}s window."
        patterns["phone_gyro"] = f"Initial low angular velocity, followed by significant, potentially multi-stage, pitch and roll changes as body moves from vertical to horizontal. Can be complex."
    elif activity_name == "LIE_TO_STAND": # Often a more complex/longer transition
        patterns["phone_accel"] = f"Initial 'laying' pattern, followed by a sequence involving body flexion (like sit-up) and then extension to stand, changing gravity vector. May capture entire or partial transition within {WINDOW_SIZE_SECONDS}s window."
        patterns["phone_gyro"] = f"Initial low angular velocity, followed by significant, potentially multi-stage, pitch and roll changes as body moves from horizontal to vertical. Can be complex."

    return patterns

# --- General descriptions ---
GENERAL_DESCRIPTIONS = {
    "SITTING": f"Person is in a seated position, torso relatively upright, phone at waist. Largely static over a {WINDOW_SIZE_SECONDS}-second period.",
    "STANDING": f"Person is upright, stationary, phone at waist. Largely static over a {WINDOW_SIZE_SECONDS}-second period.",
    "LAYING": f"Person is resting horizontally, phone at waist. Largely static over a {WINDOW_SIZE_SECONDS}-second period, with gravity vector significantly different from standing/sitting.",
    "WALKING": f"Person is moving at a regular pace, exhibiting one or two full gait cycles within a {WINDOW_SIZE_SECONDS}-second window. Phone at waist captures torso/hip cyclical motion.",
    "WALKING_UPSTAIRS": f"Person is moving upwards on stairs, taking two to three steps within a {WINDOW_SIZE_SECONDS}-second window. Phone at waist shows distinct vertical lift patterns.",
    "WALKING_DOWNSTAIRS": f"Person is moving downwards on stairs, taking two to three steps within a {WINDOW_SIZE_SECONDS}-second window. Phone at waist shows distinct vertical drop patterns.",
    "STAND_TO_SIT": f"Transition from a standing posture to a sitting posture. The {WINDOW_SIZE_SECONDS}s window captures the dynamic motion of lowering the body.",
    "SIT_TO_STAND": f"Transition from a sitting posture to a standing posture. The {WINDOW_SIZE_SECONDS}s window captures the dynamic motion of raising the body.",
    "SIT_TO_LIE": f"Transition from a sitting posture to a laying posture. The {WINDOW_SIZE_SECONDS}s window captures the dynamic motion of body reorientation to horizontal.",
    "LIE_TO_SIT": f"Transition from a laying posture to a sitting posture. The {WINDOW_SIZE_SECONDS}s window captures the dynamic motion of body flexion to an upright seated position.",
    "STAND_TO_LIE": f"Transition from a standing posture to a laying posture. This is a complex motion involving significant body reorientation, captured within the {WINDOW_SIZE_SECONDS}s window.",
    "LIE_TO_STAND": f"Transition from a laying posture to a standing posture. This is a complex motion involving body flexion and extension, captured within the {WINDOW_SIZE_SECONDS}s window."
}

def generate_full_hapt_activity_descriptions():
    full_descriptions = {}
    for activity_name in HAPT_ACTIVITY_LABELS:
        general_desc = GENERAL_DESCRIPTIONS.get(activity_name, f"Activity: {activity_name}")
        sensor_patterns = get_hapt_sensor_pattern_descriptions(activity_name)

        full_desc = f"Dataset: HAPT. Activity: {activity_name}. Waist-mounted phone IMU. Sampling rate: {SAMPLING_RATE_HZ}Hz. Window size: {WINDOW_SIZE_SECONDS} seconds ({SAMPLES_PER_WINDOW} samples per sensor channel).\n"
        full_desc += f"General description: {general_desc}\n"
        full_desc += f"Phone accelerometer signals over the window: {sensor_patterns['phone_accel']}\n"
        full_desc += f"Phone gyroscope signals over the window: {sensor_patterns['phone_gyro']}"
        
        full_descriptions[activity_name] = full_desc
    return full_descriptions

if __name__ == "__main__":
    activity_detailed_descriptions = generate_full_hapt_activity_descriptions()
    
    for activity, desc in activity_detailed_descriptions.items():
        print(f"--- {activity.upper()} ---")
        print(desc)
        print("\n" + "="*80 + "\n")

    output_filename = "hapt_detailed_activity_descriptions.json"
    with open(output_filename, "w") as f:
        json.dump(activity_detailed_descriptions, f, indent=2)
    print(f"HAPT detailed descriptions saved to {output_filename}")