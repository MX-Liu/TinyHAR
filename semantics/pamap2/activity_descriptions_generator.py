# activity_descriptions_generator_v2.py

PAMAP2_ACTIVITY_LABELS = [
    "lying", "sitting", "standing", "walking", "running", "cycling",
    "Nordic walking", "ascending stairs", "descending stairs",
    "vacuum cleaning", "ironing", "rope jumping"
]

# --- Constants based on your setup ---
SAMPLING_RATE_HZ = 33
WINDOW_SIZE_SECONDS = 3
SAMPLES_PER_WINDOW = int(SAMPLING_RATE_HZ * WINDOW_SIZE_SECONDS) # Approx 99

# --- Helper function for sensor descriptions (Now more detailed) ---
def get_sensor_pattern_descriptions_v2(activity_name):
    """
    Provides qualitative descriptions of expected sensor patterns
    for different body locations, considering a 3-second window at 33Hz.
    """
    patterns = {
        # Default for static/low activity
        "ankle_accel": f"Low magnitude, low variance across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector prominent.",
        "chest_accel": f"Low magnitude, low variance across the {SAMPLES_PER_WINDOW}-sample window. Gravity vector prominent, indicating posture.",
        "wrist_accel": f"Highly variable; can be low magnitude and variance if still, or show brief, aperiodic movements. Patterns depend on specific secondary actions within the {WINDOW_SIZE_SECONDS}s window.",
        "ankle_gyro": f"Very low angular velocity, near zero across the {SAMPLES_PER_WINDOW}-sample window.",
        "chest_gyro": f"Very low angular velocity, near zero across the {SAMPLES_PER_WINDOW}-sample window.",
        "wrist_gyro": f"Highly variable; very low if still, or aperiodic rotations if active. Patterns depend on specific secondary actions within the {WINDOW_SIZE_SECONDS}s window."
    }

    if activity_name == "lying":
        # All sensors should show minimal activity.
        patterns["wrist_accel"] = f"Typically low magnitude and variance, unless minor arm movements occur within the {WINDOW_SIZE_SECONDS}s window."
        patterns["wrist_gyro"] = f"Typically very low angular velocity, near zero, unless minor arm rotations occur within the {WINDOW_SIZE_SECONDS}s window."
    elif activity_name == "sitting":
        patterns["chest_accel"] = f"Low magnitude, stable, indicating upright or leaned posture against gravity across the {SAMPLES_PER_WINDOW}-sample window."
        # Wrist remains variable
    elif activity_name == "standing":
        patterns["chest_accel"] = f"Low magnitude, very stable, indicating upright posture against gravity across the {SAMPLES_PER_WINDOW}-sample window."
        # Wrist remains variable
    elif activity_name == "walking": # Approx 1-2 steps/sec -> 3-6 steps (1.5-3 cycles) in 3s
        cycles_walk = "2-3 full gait cycles"
        patterns["ankle_accel"] = f"Cyclical impacts and accelerations showing {cycles_walk}, moderate magnitude, periodic over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"Moderate vertical oscillation and some forward periodic acceleration, repeating {cycles_walk}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"If arms swing, cyclical motion showing {cycles_walk}, moderate magnitude, periodic over the {SAMPLES_PER_WINDOW}-sample window; otherwise variable."
        patterns["ankle_gyro"] = f"Cyclical angular velocity changes with leg swing, showing {cycles_walk}, moderate magnitude, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Small angular velocity changes related to torso sway, repeating with {cycles_walk}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"If arms swing, cyclical angular velocity showing {cycles_walk}, moderate magnitude; otherwise variable, within the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "running": # Approx 2-3 steps/sec -> 6-9 steps (3-4.5 cycles) in 3s
        cycles_run = "3-5 full gait cycles"
        patterns["ankle_accel"] = f"Cyclical high impacts and accelerations showing {cycles_run}, high magnitude, periodic over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"High vertical oscillation and noticeable forward periodic acceleration, repeating {cycles_run}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"If arms swing, cyclical motion showing {cycles_run}, potentially faster and larger than walking, high magnitude, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Cyclical high angular velocity changes with leg swing, showing {cycles_run}, high magnitude, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Larger angular velocity changes than walking related to torso movement, repeating with {cycles_run}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"If arms swing, cyclical high angular velocity showing {cycles_run}; otherwise variable, within the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "cycling": # Cadence 60-90 RPM -> 3-4.5 pedal cycles in 3s
        pedal_cycles = "3-5 pedal revolutions"
        patterns["ankle_accel"] = f"Cyclical motion due to pedaling, showing {pedal_cycles}, moderate to high magnitude depending on intensity, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"Relatively stable, low magnitude unless torso is actively used (e.g. sprinting). Vibrations might be visible throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"Relatively stable on handlebars, low magnitude. Vibrations from road/bike might be visible throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Cyclical angular velocity from pedaling, showing {pedal_cycles}, moderate to high magnitude, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Low angular velocity, some sway or turning, possibly aperiodic within a {WINDOW_SIZE_SECONDS}s window unless continuously turning."
        patterns["wrist_gyro"] = f"Low angular velocity, primarily for steering or minor adjustments, aperiodic unless continuously turning, within the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "Nordic walking": # Similar to walking, maybe slightly slower pace, 1.5-2.5 cycles
        cycles_nordic = "2-3 full gait cycles with pole plants"
        patterns["ankle_accel"] = f"Cyclical impacts, similar to walking showing {cycles_nordic}, possibly more rhythmic due to poles, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"Moderate vertical oscillation, periodic with {cycles_nordic}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"Distinct cyclical motion from pole planting and swinging, repeating {cycles_nordic}, moderate to high magnitude, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Cyclical angular velocity with leg swing, showing {cycles_nordic}, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Some torso rotation due to pole usage, repeating with {cycles_nordic}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"Pronounced cyclical angular velocity from arm/pole movement, repeating {cycles_nordic}, over the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "ascending stairs": # Approx 1 step/sec -> 3 steps in 3s
        stair_steps = "2-4 distinct steps"
        patterns["ankle_accel"] = f"Cyclical impacts with distinct lift phase for {stair_steps}, higher vertical component than walking, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"Noticeable vertical lift per step and periodic forward motion for {stair_steps}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"May swing or be on handrail; if swinging, {stair_steps} arm swings, otherwise fairly stable or aperiodic if on handrail, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Cyclical angular velocity, distinct pattern for lifting and placing foot for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Some sway, possibly slight forward tilt changes, repeating with {stair_steps}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"Variable, depends on arm movement or handrail use for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "descending stairs": # Approx 1 step/sec -> 3 steps in 3s
        stair_steps = "2-4 distinct steps"
        patterns["ankle_accel"] = f"Cyclical impacts with distinct lowering phase for {stair_steps}, controlled descent, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"Noticeable vertical drop per step and periodic forward motion for {stair_steps}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"May swing or be on handrail; if swinging, {stair_steps} arm swings, otherwise fairly stable or aperiodic if on handrail, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Cyclical angular velocity, distinct pattern for lowering and placing foot for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Some sway, possibly slight forward tilt changes, repeating with {stair_steps}, within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"Variable, depends on arm movement or handrail use for {stair_steps}, over the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "vacuum cleaning": # Irregular, a mix.
        patterns["ankle_accel"] = f"Irregular movements, some steps, and pauses. Variable magnitude and periodicity over the {SAMPLES_PER_WINDOW}-sample window. May show 1-2 short walking bursts or shuffles."
        patterns["chest_accel"] = f"Variable, bending, and some walking-like oscillations. Pattern is generally aperiodic within one {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"Several repetitive pushing/pulling motions, moderate to high magnitude, somewhat periodic but can vary in speed and number within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Irregular angular velocity changes, corresponding to shuffles or turns within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Variable angular velocity from torso movements (bending, turning), aperiodic within the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"Several repetitive angular velocity changes from arm movement, moderate to high magnitude, within the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "ironing": # Mostly static lower body, repetitive upper.
        ironing_strokes = "multiple (e.g., 3-6) ironing strokes"
        patterns["ankle_accel"] = f"Mostly static or minor weight shifts. Low variance throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"Mostly static, slight leaning or adjustments. Low variance throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"Repetitive side-to-side or forward-backward motion for {ironing_strokes}, moderate magnitude, filling most of the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Very low angular velocity, near zero throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Very low angular velocity, near zero or slight aperiodic changes from leaning, throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"Repetitive angular velocity changes from hand/wrist movement for {ironing_strokes}, moderate magnitude, throughout the {SAMPLES_PER_WINDOW}-sample window."
    elif activity_name == "rope jumping": # High frequency, 2-3 jumps/sec -> 6-9 jumps in 3s
        jumps = "6-9 jump-landing cycles"
        wrist_rotations = "many rapid wrist rotations corresponding to jumps"
        patterns["ankle_accel"] = f"Highly periodic, high-impact vertical accelerations showing {jumps}, filling the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_accel"] = f"Highly periodic, high vertical accelerations showing {jumps}, filling the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_accel"] = f"Rapid, cyclical small radius rotations/movements for turning the rope, showing {wrist_rotations}, throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["ankle_gyro"] = f"Periodic angular velocity changes with jumps, mostly in sagittal plane, for {jumps}, throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["chest_gyro"] = f"Periodic vertical angular displacement, fairly stable rotationally otherwise, repeating with {jumps}, throughout the {SAMPLES_PER_WINDOW}-sample window."
        patterns["wrist_gyro"] = f"Rapid, cyclical angular velocities from rotating the wrists to turn the rope, for {wrist_rotations}, throughout the {SAMPLES_PER_WINDOW}-sample window."

    return patterns

# --- General descriptions (can be expanded if desired, but main changes are in sensor patterns) ---
GENERAL_DESCRIPTIONS = {
    "lying": f"Person is resting horizontally, minimal body movement over a {WINDOW_SIZE_SECONDS}-second period.",
    "sitting": f"Person is in a seated position, torso generally upright or leaned, legs bent, largely static over a {WINDOW_SIZE_SECONDS}-second period.",
    "standing": f"Person is upright, stationary, on their feet, largely static over a {WINDOW_SIZE_SECONDS}-second period.",
    "walking": f"Person is moving at a regular pace by repeatedly lifting and setting down each foot, exhibiting several gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "running": f"Person is moving rapidly on foot, faster than walking, with moments where both feet are off the ground, exhibiting multiple quick gait cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "cycling": f"Person is riding a bicycle, involving several pedaling motions with legs within a {WINDOW_SIZE_SECONDS}-second window.",
    "Nordic walking": f"Person is walking with the aid of poles, engaging upper body and arms actively, showing several coordinated gait and pole plant cycles within a {WINDOW_SIZE_SECONDS}-second window.",
    "ascending stairs": f"Person is moving upwards on a flight of stairs, taking multiple steps one at a time within a {WINDOW_SIZE_SECONDS}-second window.",
    "descending stairs": f"Person is moving downwards on a flight of stairs, taking multiple steps one at a time within a {WINDOW_SIZE_SECONDS}-second window.",
    "vacuum cleaning": f"Person is cleaning with a vacuum cleaner, involving a mix of walking, standing, and repetitive arm movements within a {WINDOW_SIZE_SECONDS}-second window. The pattern is often irregular.",
    "ironing": f"Person is smoothing clothes with an iron, typically standing with multiple repetitive arm and wrist movements within a {WINDOW_SIZE_SECONDS}-second window.",
    "rope jumping": f"Person is jumping over a rope repeatedly, involving numerous highly dynamic jump cycles within a {WINDOW_SIZE_SECONDS}-second window."
}

def generate_full_activity_descriptions_v2():
    full_descriptions = {}
    for activity_name in PAMAP2_ACTIVITY_LABELS:
        general_desc = GENERAL_DESCRIPTIONS.get(activity_name, f"Activity: {activity_name}")
        sensor_patterns = get_sensor_pattern_descriptions_v2(activity_name)

        full_desc = f"Activity: {activity_name.capitalize()}. Sampling rate: {SAMPLING_RATE_HZ}Hz. Window size: {WINDOW_SIZE_SECONDS} seconds ({SAMPLES_PER_WINDOW} samples per sensor channel).\n"
        full_desc += f"General description: {general_desc}\n"
        full_desc += f"Ankle accelerometer signals over the window: {sensor_patterns['ankle_accel']}\n"
        full_desc += f"Chest accelerometer signals over the window: {sensor_patterns['chest_accel']}\n"
        full_desc += f"Wrist accelerometer signals over the window: {sensor_patterns['wrist_accel']}\n"
        full_desc += f"Ankle gyroscope signals over the window: {sensor_patterns['ankle_gyro']}\n"
        full_desc += f"Chest gyroscope signals over the window: {sensor_patterns['chest_gyro']}\n"
        full_desc += f"Wrist gyroscope signals over the window: {sensor_patterns['wrist_gyro']}"
        
        full_descriptions[activity_name] = full_desc
    return full_descriptions

if __name__ == "__main__":
    activity_detailed_descriptions = generate_full_activity_descriptions_v2()
    for activity, desc in activity_detailed_descriptions.items():
        print(f"--- {activity.upper()} ---")
        print(desc)
        print("\n" + "="*80 + "\n")

    import json
    output_filename = "pamap2_detailed_activity_descriptions_v2.json"
    with open(output_filename, "w") as f:
        json.dump(activity_detailed_descriptions, f, indent=2)
    print(f"Detailed descriptions (v2) saved to {output_filename}")