from typing import Tuple

def base_advice(movement: str):
    movement = (movement or "").strip().lower()
    mapping = {
        "jump": {
            "risky": ("ankle sprain", "Do calf raises and single-leg balance holds"),
            "overuse": ("shin splints", "Lower-impact plyometrics + add a rest day"),
        },
        "squat": {
            "risky": ("knee pain", "Quad/hamstring strengthening + wall sits"),
            "overuse": ("patellar tendinopathy", "Isometric wall sits + gradual load"),
        },
        "run": {
            "risky": ("hamstring strain", "Hamstring mobility + Nordic curls"),
            "overuse": ("IT band syndrome", "Hip abductor work + foam rolling"),
        },
        "football": {
            "risky": ("lower-limb sprain", "Neuromuscular warm-up, ankle/knee stability, proper studs"),
            "overuse": ("tendinopathy", "Monitor load, add recovery day, include eccentric strength"),
        },
        "basketball": {
            "risky": ("ankle/ACL risk", "Landing mechanics, balance drills, strengthen hips/hamstrings"),
            "overuse": ("patellofemoral pain", "Modify volume, quad/glute work, soft-surface practice"),
        },
        "kho-kho": {
            "risky": ("hamstring/knee sprain", "Eccentric hamstring work, agility with adequate rest"),
            "overuse": ("shin/knee overuse", "Alternate intensity days and add mobility"),
        },
        "skydiving": {
            "risky": ("landing impact injury", "Practice PLF landings; equipment checks; dynamic warm-up"),
            "overuse": ("fatigue-related risk", "Increase rest intervals and hydration; avoid back-to-back jumps"),
        },
        "water-diving": {
            "risky": ("shoulder/back strain", "Shoulder mobility/strength, core stability, form correction"),
            "overuse": ("overuse risk", "Reduce repetitive entries; schedule recovery and prehab"),
        },
        "rugby": {
            "risky": ("contact-related sprain", "Tackle technique, neck/shoulder stability, proper warm-up"),
            "overuse": ("overuse risk", "Manage contact load, schedule deload weeks, mobility work"),
        },
        "pickleball": {
            "risky": ("ankle/shoulder strain", "Footwork drills, rotator cuff strengthening, dynamic warm-up"),
            "overuse": ("elbow tendinopathy", "Reduce volume, eccentric forearm work, technique refinement"),
        },
    }
    return mapping.get(
        movement,
        {
            "risky": ("general injury", "Reduce load and check technique"),
            "overuse": ("overuse risk", "Plan rest + mobility work"),
        },
    )

def _to_int(val, default=0) -> int:
    try:
        return int(val)
    except Exception:
        return default

def adjust_for_profile(injury: str, suggestion: str, age: int, gender: str, movement: str) -> Tuple[str, str]:
    a = _to_int(age, 0)
    g = (gender or "").strip().upper()
    m = (movement or "").strip().lower()
    if a >= 35:
        suggestion += " | Prioritize recovery (sleep, hydration, lighter deload weeks)."
    if g == "F" and m in ("squat", "basketball"):
        suggestion += " | Emphasize ACL prevention (landing mechanics, hamstring strength)."
    return injury, suggestion

def get_advice(movement: str, label: str, reps: int, age: int, gender: str) -> Tuple[str, str]:
    rules = base_advice(movement)
    lbl = (label or "").strip().lower()
    r = _to_int(reps, 0)
    if lbl == "risky":
        injury, suggestion = rules["risky"]
        return adjust_for_profile(injury, suggestion, age, gender, movement)
    if r >= 50:
        injury, suggestion = rules["overuse"]
        return adjust_for_profile(injury, suggestion, age, gender, movement)
    injury, suggestion = "low risk", "Looks good. Maintain form and progressive load."
    return adjust_for_profile(injury, suggestion, age, gender, movement)