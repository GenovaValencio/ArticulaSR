import json

MIN_FRAMES = 20  # ~4 detik pada 5 sampel/detik


def sanitize_visual(raw):
    if not raw:
        return None
    try:
        d = json.loads(raw) if isinstance(raw, str) else dict(raw)
        total, face, facing = int(d["frames_total"]), int(d["frames_face"]), int(d["frames_facing"])
        motion = float(d["head_motion_deg"])
    except (ValueError, TypeError, KeyError):
        return None
    if total < MIN_FRAMES or face < 0 or facing < 0 or face > total or facing > face:
        return None
    if motion != motion:  # NaN
        return None
    return {
        "frames_total": total,
        "face_visible_pct": round(100 * face / total, 1),
        "facing_camera_pct": round(100 * facing / total, 1),
        "head_motion_deg": round(max(0.0, min(motion, 90.0)), 1),
        "source": "browser_mediapipe_face_landmarker",
    }
