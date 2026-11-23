#!/usr/bin/env python3
"""Analyse la collimation d'un telescope Newton a partir d'une image.

Le programme suit un seul parcours :
image -> detection geometrique -> calibration -> sens des vis -> JSON.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

# Configuration des fichiers de sortie.
OUTPUT_DIRECTORY = Path("outputs")
LIVE_JSON_PATH = Path("outputs/collimation.json")
CALIBRATION_PROFILE_PATH = Path("profiles/geometry_calibration.json")

TELESCOPE_MODEL = "Sky-Watcher Skyliner Classic Dobson N 254/1200 Pyrex"
GEOMETRY_FEATURE_NAME = "circle_cross_geometry"
PRIMARY_SCREWS = ("P_bas", "P_gauche", "P_droite")
SECONDARY_SCREWS = ("S_bas", "S_gauche", "S_droite")

# Ces valeurs servent uniquement au calcul interne. La sortie indique seulement
# le sens horaire ou anti-horaire, jamais une quantite de rotation.
MAX_INTERNAL_TURN = 0.5
MIN_INTERNAL_TURN = 0.01
COLLIMATION_TOLERANCE = 0.005
SCORE_REFERENCE_ERROR = 0.10

Point = Tuple[float, float]
LineSegment = Tuple[int, int, int, int]
FittedLine = Tuple[float, float, float, float]
Ellipse = Tuple[Point, Point, float]
ImagePath = Union[str, Path]


def point_to_json(x: float, y: float) -> Dict[str, float]:
    return {"x": float(x), "y": float(y)}


def json_to_vector(value: Dict[str, Any]) -> np.ndarray:
    return np.array([float(value["x"]), float(value["y"])], dtype=np.float64)


def read_image(path: Path) -> Optional[np.ndarray]:
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix or ".png", image)
    if not success:
        raise RuntimeError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_processing_steps(
    output_dir: Path,
    image_stem: str,
    debug_images: Dict[str, np.ndarray],
) -> None:
    for step_name, step_image in sorted(debug_images.items()):
        step_path = output_dir / f"{image_stem}_step_{step_name}.png"
        write_image(step_path, step_image)


def detection_unavailable(reason: str) -> Dict[str, Any]:
    return {
        "available": False,
        "feature": GEOMETRY_FEATURE_NAME,
        "reason": reason,
    }


def coordinates_to_json(value: Sequence[float]) -> Dict[str, float]:
    return {"x": float(value[0]), "y": float(value[1])}

def line_angle_degrees(line: LineSegment) -> float:
    x1, y1, x2, y2 = line
    return (math.degrees(math.atan2(y2 - y1, x2 - x1)) + 180.0) % 180.0


def smallest_angle_difference(first_angle: float, second_angle: float) -> float:
    delta = abs(first_angle - second_angle) % 180.0
    return min(delta, 180.0 - delta)


def line_length(line: LineSegment) -> float:
    x1, y1, x2, y2 = line
    return float(math.hypot(x2 - x1, y2 - y1))


def point_line_distance(point: Point, line: LineSegment) -> float:
    x, y = point
    x1, y1, x2, y2 = line
    return float(
        abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1)
        / max(math.hypot(y2 - y1, x2 - x1), 1e-9)
    )


# Fusionne plusieurs petits segments en une seule droite moyenne.
def fit_common_line(lines: Iterable[LineSegment]) -> FittedLine:
    points: List[np.ndarray] = []
    for x1, y1, x2, y2 in lines:
        count = max(2, int(math.hypot(x2 - x1, y2 - y1) / 4.0))
        points.append(
            np.column_stack(
                [
                    np.linspace(x1, x2, count, dtype=np.float32),
                    np.linspace(y1, y2, count, dtype=np.float32),
                ]
            )
        )
    vx, vy, x0, y0 = cv2.fitLine(np.vstack(points), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    return float(vx), float(vy), float(x0), float(y0)


def line_intersection(first: FittedLine, second: FittedLine) -> Optional[Point]:
    vx1, vy1, x1, y1 = first
    vx2, vy2, x2, y2 = second
    matrix = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
    if abs(float(np.linalg.det(matrix))) < 1e-8:
        return None
    t, _ = np.linalg.solve(matrix, np.array([x2 - x1, y2 - y1], dtype=np.float64))
    return x1 + float(t) * vx1, y1 + float(t) * vy1


def fit_largest_ellipse(mask: np.ndarray) -> Ellipse:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [contour for contour in contours if len(contour) >= 5]
    if not contours:
        raise RuntimeError("No ellipse contour found")
    return cv2.fitEllipse(max(contours, key=cv2.contourArea))


# Passe en niveaux de gris et reduit les grandes images pour aller plus vite.
def prepare_detection_image(image_bgr: np.ndarray, max_width: int) -> Tuple[np.ndarray, float]:
    gray_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resize_scale = min(1.0, float(max_width) / float(gray_image.shape[1]))
    detection_image = cv2.resize(
        gray_image,
        None,
        fx=resize_scale,
        fy=resize_scale,
        interpolation=cv2.INTER_AREA,
    )
    return detection_image, resize_scale


# Detecte le grand disque clair correspondant au miroir primaire.
def detect_outer_mirror(
    image: np.ndarray,
    debug_images: Optional[Dict[str, np.ndarray]] = None,
) -> Ellipse:
    _, bright_mask = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    bright_mask = cv2.morphologyEx(
        bright_mask,
        cv2.MORPH_CLOSE,
        np.ones((9, 9), np.uint8),
    )
    if debug_images is not None:
        debug_images["02_outer_mirror_mask"] = bright_mask.copy()
    return fit_largest_ellipse(bright_mask)


# Calcule les seuils adaptes aux zones sombres et aux branches de l'araignee.
def measure_disk_brightness(
    image: np.ndarray,
    radial_distance: np.ndarray,
    outer_radius: float,
) -> Tuple[float, float]:
    bright_pixels = image[(radial_distance < outer_radius * 0.75) & (image > 20)]
    if bright_pixels.size < 100:
        raise RuntimeError("bright disk too small")

    disk_brightness = float(np.median(bright_pixels))
    obstruction_threshold = max(20.0, min(60.0, disk_brightness * 0.35))
    spider_threshold = max(40.0, min(90.0, disk_brightness * 0.68))
    return obstruction_threshold, spider_threshold


# Detecte la zone sombre centrale correspondant a l'obstruction secondaire.
def detect_central_obstruction(
    image: np.ndarray,
    radial_distance: np.ndarray,
    outer_radius: float,
    dark_threshold: float,
    debug_images: Optional[Dict[str, np.ndarray]] = None,
) -> Ellipse:
    central_area = radial_distance < outer_radius * 0.43
    obstruction_mask = np.uint8((image < dark_threshold) & central_area) * 255
    kernel_size = max(7, int(round(outer_radius * 0.025)) | 1)
    cleaning_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    obstruction_mask = cv2.morphologyEx(
        obstruction_mask,
        cv2.MORPH_OPEN,
        cleaning_kernel,
    )
    if debug_images is not None:
        debug_images["03_obstruction_mask"] = obstruction_mask.copy()
    return fit_largest_ellipse(obstruction_mask)


# Detecte les deux axes de l'araignee et renvoie leur intersection.
def detect_spider_center(
    image: np.ndarray,
    radial_distance: np.ndarray,
    outer_radius: float,
    obstruction_center: Point,
    line_threshold: float,
    debug_images: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Point, float, float, List[LineSegment]]:
    spider_mask = np.uint8(
        (image < line_threshold)
        & (radial_distance > outer_radius * 0.25)
        & (radial_distance < outer_radius * 0.88)
    ) * 255
    spider_mask = cv2.morphologyEx(
        spider_mask,
        cv2.MORPH_OPEN,
        np.ones((2, 2), np.uint8),
    )
    if debug_images is not None:
        debug_images["04_spider_mask"] = spider_mask.copy()

    detected_lines = cv2.HoughLinesP(
        spider_mask,
        rho=1,
        theta=np.pi / 720,
        threshold=max(24, int(outer_radius * 0.09)),
        minLineLength=max(30, int(outer_radius * 0.18)),
        maxLineGap=max(12, int(outer_radius * 0.10)),
    )
    segments = (
        []
        if detected_lines is None
        else [tuple(map(int, row[0])) for row in detected_lines]
    )
    candidates = [
        (line_angle_degrees(segment), line_length(segment), segment)
        for segment in segments
        if line_length(segment) >= outer_radius * 0.22
        and point_line_distance(obstruction_center, segment) <= outer_radius * 0.16
    ]
    if debug_images is not None:
        line_preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        candidate_segments = {segment for _, _, segment in candidates}
        for segment in segments:
            color = (0, 255, 0) if segment in candidate_segments else (80, 80, 255)
            cv2.line(
                line_preview,
                (segment[0], segment[1]),
                (segment[2], segment[3]),
                color,
                2,
                cv2.LINE_AA,
            )
        debug_images["05_spider_segments"] = line_preview
    if len(candidates) < 2:
        raise RuntimeError("spider lines not found")

    # Un axe est souvent detecte sous forme de plusieurs segments paralleles.
    # Leur longueur cumulee permet de choisir les deux directions principales.
    angle_scores = [
        (
            sum(
                length
                for other_angle, length, _ in candidates
                if smallest_angle_difference(angle, other_angle) < 7.0
            ),
            angle,
        )
        for angle, _, _ in candidates
    ]
    first_axis_angle = max(angle_scores)[1]
    second_axis_candidates = [
        score
        for score in angle_scores
        if smallest_angle_difference(first_axis_angle, score[1]) > 45.0
    ]
    if not second_axis_candidates:
        raise RuntimeError("second spider axis not found")
    second_axis_angle = max(second_axis_candidates)[1]

    first_axis_segments = [
        segment
        for angle, _, segment in candidates
        if smallest_angle_difference(first_axis_angle, angle) < 9.0
    ]
    second_axis_segments = [
        segment
        for angle, _, segment in candidates
        if smallest_angle_difference(second_axis_angle, angle) < 9.0
    ]
    intersection = line_intersection(
        fit_common_line(first_axis_segments),
        fit_common_line(second_axis_segments),
    )
    if intersection is None:
        raise RuntimeError("parallel spider axes")

    angle_between_axes = smallest_angle_difference(first_axis_angle, second_axis_angle)
    confidence = float(
        np.clip(
            0.55 * min(1.0, len(candidates) / 12.0)
            + 0.45 * (1.0 - min(1.0, abs(angle_between_axes - 90.0) / 30.0)),
            0.0,
            1.0,
        )
    )
    selected_segments = first_axis_segments + second_axis_segments
    return intersection, angle_between_axes, confidence, selected_segments


# Mesure le miroir exterieur, l'obstruction et le centre de l'araignee.
def detect_geometry_feature(
    image_bgr: np.ndarray,
    max_width: int = 1300,
    debug_images: Optional[Dict[str, np.ndarray]] = None,
    include_spider_segments: bool = False,
) -> Dict[str, Any]:
    if image_bgr is None or image_bgr.size == 0:
        return detection_unavailable("empty image")

    detection_image, resize_scale = prepare_detection_image(image_bgr, max_width)
    if debug_images is not None:
        debug_images["01_resized_grayscale"] = detection_image.copy()
    try:
        outer_center, outer_axes, outer_angle = detect_outer_mirror(
            detection_image,
            debug_images,
        )
        outer_x, outer_y = outer_center
        outer_a, outer_b = outer_axes
        outer_radius = math.sqrt(float(outer_a) * float(outer_b)) / 2.0

        rows, columns = np.ogrid[: detection_image.shape[0], : detection_image.shape[1]]
        radial_distance = np.hypot(columns - outer_x, rows - outer_y)
        dark_threshold, line_threshold = measure_disk_brightness(
            detection_image,
            radial_distance,
            outer_radius,
        )
        obstruction_center, obstruction_axes, obstruction_angle = detect_central_obstruction(
            detection_image,
            radial_distance,
            outer_radius,
            dark_threshold,
            debug_images,
        )
        obstruction_x, obstruction_y = obstruction_center
        obstruction_a, obstruction_b = obstruction_axes
        spider_center, spider_angle, spider_confidence, spider_segments = detect_spider_center(
            detection_image,
            radial_distance,
            outer_radius,
            obstruction_center,
            line_threshold,
            debug_images,
        )
    except RuntimeError as error:
        return detection_unavailable(str(error))

    if debug_images is not None:
        geometry_preview = cv2.cvtColor(detection_image, cv2.COLOR_GRAY2BGR)
        for segment in spider_segments:
            cv2.line(
                geometry_preview,
                (segment[0], segment[1]),
                (segment[2], segment[3]),
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
        cv2.ellipse(
            geometry_preview,
            (int(round(outer_x)), int(round(outer_y))),
            (int(round(outer_a / 2.0)), int(round(outer_b / 2.0))),
            float(outer_angle),
            0,
            360,
            (255, 180, 0),
            3,
        )
        cv2.ellipse(
            geometry_preview,
            (int(round(obstruction_x)), int(round(obstruction_y))),
            (
                int(round(obstruction_a / 2.0)),
                int(round(obstruction_b / 2.0)),
            ),
            float(obstruction_angle),
            0,
            360,
            (0, 255, 255),
            3,
        )
        cv2.circle(
            geometry_preview,
            (int(round(spider_center[0])), int(round(spider_center[1]))),
            8,
            (0, 0, 255),
            -1,
        )
        debug_images["06_detected_circles_and_axes"] = geometry_preview

    # Toutes les mesures sont remises a l'echelle de l'image originale.
    original_scale = 1.0 / resize_scale
    outer_center_px = np.array(outer_center, dtype=np.float64) * original_scale
    obstruction_center_px = np.array(obstruction_center, dtype=np.float64) * original_scale
    spider_center_px = np.array(spider_center, dtype=np.float64) * original_scale
    outer_radius_px = outer_radius * original_scale

    result = {
        "available": True,
        "feature": GEOMETRY_FEATURE_NAME,
        "outer_center_px": coordinates_to_json(outer_center_px),
        "outer_radius_px": outer_radius_px,
        "outer_ellipse": {
            "major_px": max(outer_a, outer_b) * original_scale,
            "minor_px": min(outer_a, outer_b) * original_scale,
            "angle_deg": float(outer_angle),
        },
        "obstruction_center_px": coordinates_to_json(obstruction_center_px),
        "obstruction_ellipse": {
            "major_px": max(obstruction_a, obstruction_b) * original_scale,
            "minor_px": min(obstruction_a, obstruction_b) * original_scale,
            "angle_deg": float(obstruction_angle),
        },
        "cross_center_px": coordinates_to_json(spider_center_px),
        "cross_angle_deg": spider_angle,
        "cross_confidence": spider_confidence,
        "primary_vector_px": coordinates_to_json(spider_center_px - outer_center_px),
        "secondary_vector_px": coordinates_to_json(obstruction_center_px - outer_center_px),
        "reason": None,
    }
    if include_spider_segments:
        result["spider_segments_px"] = [
            {
                "x1": float(segment[0]) * original_scale,
                "y1": float(segment[1]) * original_scale,
                "x2": float(segment[2]) * original_scale,
                "y2": float(segment[3]) * original_scale,
            }
            for segment in spider_segments
        ]
    return result


def load_calibration_profile(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Calibration profile not found: {path}")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile.get("format") != "directions_vis_v1":
        raise RuntimeError("The screw direction profile has an unsupported format.")
    return profile


def get_calibrated_screws(
    profile: Dict[str, Any],
    mirror: str,
) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, float]]:
    mirror_key = "primaire" if mirror == "primary" else "secondaire"
    mirror_profile = profile.get(mirror_key)
    if not isinstance(mirror_profile, dict):
        return [], {}, {}

    names: List[str] = []
    movements: Dict[str, np.ndarray] = {}
    angles: Dict[str, float] = {}
    for screw in mirror_profile.get("vis", []):
        if not isinstance(screw, dict):
            continue
        name = str(screw.get("id", "")).strip()
        movement = screw.get("direction_horaire")
        if not name or not isinstance(movement, dict):
            continue
        if movement.get("x") is None or movement.get("y") is None:
            continue
        movement_vector = json_to_vector(movement)
        names.append(name)
        movements[name] = movement_vector
        angles[name] = float(
            screw.get(
                "angle_image_deg",
                math.degrees(math.atan2(movement_vector[1], movement_vector[0]))
                % 360.0,
            )
        )
    return names, movements, angles


# Les directions unitaires sont independantes de la resolution.
def scale_movements(
    profile: Dict[str, Any],
    mirror: str,
    movements: Dict[str, np.ndarray],
    current_radius: float,
) -> Dict[str, np.ndarray]:
    return movements


def screen_unit_vector(angle_degrees: float) -> np.ndarray:
    angle = math.radians(angle_degrees)
    return np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)


def default_screw_angles(count: int) -> List[float]:
    if count <= 0:
        return []
    step = 120.0 if count == 3 else 90.0
    return [float((90.0 + index * step) % 360.0) for index in range(count)]


# Trouve le sens des vis qui rapproche le mieux les centres detectes.
def solve_screw_directions(
    error: np.ndarray,
    outer_radius: float,
    names: Sequence[str],
    calibrated_movements: Optional[Dict[str, np.ndarray]],
    calibration_angles: Optional[Dict[str, float]],
    keep_sum_zero: bool,
) -> Tuple[List[Dict[str, Any]], np.ndarray, bool, List[Dict[str, Any]]]:
    known_angles = calibration_angles or {}
    calibrated = bool(calibrated_movements)

    if calibrated:
        active_names = [
            name
            for name in names
            if calibrated_movements is not None and name in calibrated_movements
        ]
        if not active_names:
            return [], -error.copy(), False, []
        names = active_names
        angles = [
            known_angles.get(
                name,
                math.degrees(
                    math.atan2(
                        calibrated_movements[name][1],
                        calibrated_movements[name][0],
                    )
                )
                % 360.0,
            )
            for name in names
        ]
        movement_axes = [calibrated_movements[name] for name in names]
    else:
        angles = default_screw_angles(len(names))
        movement_axes = [screen_unit_vector(angle) for angle in angles]

    movement_matrix = np.column_stack(movement_axes)
    target_movement = -error

    if keep_sum_zero and len(names) >= 3:
        # Cette contrainte incline le primaire sans le translater globalement.
        ridge = max(1e-6, 1e-4 * float(np.trace(movement_matrix.T @ movement_matrix)))
        normal_matrix = movement_matrix.T @ movement_matrix + ridge * np.eye(len(names))
        constraint = np.ones((1, len(names)), dtype=np.float64)
        constrained_system = np.block(
            [[normal_matrix, constraint.T], [constraint, np.zeros((1, 1))]]
        )
        right_hand_side = np.concatenate(
            [movement_matrix.T @ target_movement, np.array([0.0])]
        )
        internal_turns = np.linalg.lstsq(
            constrained_system,
            right_hand_side,
            rcond=None,
        )[0][: len(names)]
    else:
        internal_turns = np.linalg.lstsq(
            movement_matrix,
            target_movement,
            rcond=None,
        )[0]

    if not calibrated:
        internal_turns = (
            internal_turns
            / max(float(outer_radius), 1.0)
            / 0.06
            * MAX_INTERNAL_TURN
        )

    scaled = False
    largest_turn = float(np.max(np.abs(internal_turns))) if internal_turns.size else 0.0
    if largest_turn > MAX_INTERNAL_TURN:
        internal_turns *= MAX_INTERNAL_TURN / largest_turn
        scaled = True

    if calibrated:
        predicted_movement = movement_matrix @ internal_turns
    else:
        predicted_movement = movement_matrix @ (
            internal_turns / MAX_INTERNAL_TURN * max(float(outer_radius), 1.0) * 0.06
        )
    residual = target_movement - predicted_movement

    instructions: List[Dict[str, Any]] = []
    screw_model: List[Dict[str, Any]] = []
    for name, angle, internal_turn, movement_axis in zip(
        names,
        angles,
        internal_turns,
        movement_axes,
    ):
        screw_model.append(
            {
                "screw": name,
                "angle_deg_image": angle,
                "clockwise_moves_px": point_to_json(movement_axis[0], movement_axis[1]),
                "calibrated": calibrated,
            }
        )
        strength = abs(float(internal_turn))
        if strength < MIN_INTERNAL_TURN:
            continue
        clockwise = internal_turn > 0
        instructions.append(
            {
                "screw": name,
                "direction": "clockwise" if clockwise else "counterclockwise",
                "direction_fr": "horaire" if clockwise else "anti-horaire",
                "actionable": calibrated,
                "_strength": strength,
            }
        )

    instructions.sort(key=lambda item: float(item["_strength"]), reverse=True)
    for instruction in instructions:
        instruction.pop("_strength")
    return instructions, residual, scaled, screw_model


# Construit le bloc JSON de recommandations d'un miroir.
def build_mirror_guidance(
    mirror: str,
    error: np.ndarray,
    outer_radius: float,
    names: Sequence[str],
    calibrated_movements: Optional[Dict[str, np.ndarray]],
    calibration_angles: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    instructions, residual, scaled, screw_model = solve_screw_directions(
        error=error,
        outer_radius=outer_radius,
        names=names,
        calibrated_movements=calibrated_movements,
        calibration_angles=calibration_angles,
        keep_sum_zero=mirror == "primary",
    )

    error_ratio = float(np.linalg.norm(error)) / max(float(outer_radius), 1.0)
    state = "ok" if error_ratio <= COLLIMATION_TOLERANCE else "adjust"
    if state == "ok":
        instructions = []

    return {
        "available": True,
        "mirror": mirror,
        "state": state,
        "current_error_px": point_to_json(error[0], error[1]),
        "current_error_source": (
            "cross_center_minus_reference"
            if mirror == "primary" and not calibrated_movements
            else "cross_minus_outer"
            if mirror == "primary"
            else "obstruction_minus_outer"
        ),
        "current_error_ratio": error_ratio,
        "target_move_px": point_to_json(-error[0], -error[1]),
        "predicted_residual_px": point_to_json(residual[0], residual[1]),
        "scaled_to_max_turn": scaled,
        "calibrated": bool(calibrated_movements),
        "screw_model": screw_model,
        "instructions": instructions,
    }


def append_profile_screws(
    guidance: Dict[str, Any],
    profile: Dict[str, Any],
    mirror: str,
) -> None:
    mirror_key = "primaire" if mirror == "primary" else "secondaire"
    mirror_profile = profile.get(mirror_key, {})
    existing = {item["screw"] for item in guidance["screw_model"]}
    for screw in mirror_profile.get("vis", []):
        name = str(screw.get("screw", ""))
        if not name or name in existing:
            continue
        movement = screw.get("direction_horaire") or {}
        x = float(movement.get("x") or 0.0)
        y = float(movement.get("y") or 0.0)
        angle = float(
            screw.get(
                "angle_image_deg",
                math.degrees(math.atan2(y, x)) % 360.0,
            )
        )
        guidance["screw_model"].append(
            {
                "screw": name,
                "angle_deg_image": angle,
                "clockwise_moves_px": point_to_json(x, y),
                "calibrated": False,
            }
        )
        existing.add(name)


# Calcule les recommandations du primaire et du secondaire.
def compute_guidance(
    feature: Dict[str, Any],
    profile: Dict[str, Any],
    mirror_choice: str,
) -> Dict[str, Any]:
    outer_radius = float(feature["outer_radius_px"])
    errors = {
        "primary": json_to_vector(feature["primary_vector_px"]),
        "secondary": json_to_vector(feature["secondary_vector_px"]),
    }
    default_names = {
        "primary": list(PRIMARY_SCREWS),
        "secondary": list(SECONDARY_SCREWS),
    }

    guidance: Dict[str, Any] = {
        "enabled": True,
        "mode": "geometric_single_image",
        "telescope_model": TELESCOPE_MODEL,
        "warning": "",
        "turn_convention": "positive = clockwise, seen from the screw head",
        "calibration_profile": "profiles/geometry_calibration.json",
        "primary": None,
        "secondary": None,
    }

    calibrated_mirrors: List[str] = []
    for mirror in ("primary", "secondary"):
        if mirror_choice not in ("all", mirror):
            continue
        names, movements, angles = get_calibrated_screws(profile, mirror)
        if movements:
            names_to_use = names
            movements = scale_movements(
                profile,
                mirror,
                movements,
                outer_radius,
            )
            calibrated_mirrors.append(mirror)
        else:
            names_to_use = default_names[mirror]

        mirror_guidance = build_mirror_guidance(
            mirror=mirror,
            error=errors[mirror],
            outer_radius=outer_radius,
            names=names_to_use,
            calibrated_movements=movements or None,
            calibration_angles=angles,
        )
        append_profile_screws(mirror_guidance, profile, mirror)
        guidance[mirror] = mirror_guidance

    if calibrated_mirrors:
        guidance["mode"] = "calibrated_single_image"
        guidance["warning"] = (
            "Screw directions are valid when the camera orientation matches the setup."
        )
    else:
        guidance["warning"] = (
            "No compatible mechanical calibration is active. Screw directions are "
            "only geometric indications; turn amounts are intentionally omitted."
        )
    return guidance


def build_screw_output(guidance: Dict[str, Any], mirror_choice: str) -> List[Dict[str, Any]]:
    mirrors = ("primary", "secondary") if mirror_choice == "all" else (mirror_choice,)
    output: List[Dict[str, Any]] = []
    for mirror in mirrors:
        block = guidance.get(mirror)
        if not isinstance(block, dict):
            continue
        instructions = {
            instruction["screw"]: instruction
            for instruction in block.get("instructions", [])
        }
        for screw in block.get("screw_model", []):
            screw_id = str(screw["screw"])
            instruction = instructions.get(screw_id)
            output.append(
                {
                    "id": screw_id,
                    "direction": instruction.get("direction") if instruction else None,
                }
            )
    return output


def draw_annotation(image: np.ndarray, feature: Dict[str, Any]) -> np.ndarray:
    annotated = image.copy()
    outer = feature["outer_center_px"]
    obstruction = feature["obstruction_center_px"]
    spider = feature["cross_center_px"]
    ellipse = feature["outer_ellipse"]
    obstruction_ellipse = feature["obstruction_ellipse"]
    outer_center = (int(round(outer["x"])), int(round(outer["y"])))
    axes = (
        int(round(float(ellipse["minor_px"]) / 2.0)),
        int(round(float(ellipse["major_px"]) / 2.0)),
    )
    cv2.ellipse(
        annotated,
        outer_center,
        axes,
        float(ellipse["angle_deg"]),
        0,
        360,
        (255, 160, 30),
        3,
    )
    obstruction_center = (
        int(round(obstruction["x"])),
        int(round(obstruction["y"])),
    )
    obstruction_axes = (
        int(round(float(obstruction_ellipse["minor_px"]) / 2.0)),
        int(round(float(obstruction_ellipse["major_px"]) / 2.0)),
    )
    spider_center = (int(round(spider["x"])), int(round(spider["y"])))

    for segment in feature.get("spider_segments_px", []):
        cv2.line(
            annotated,
            (int(round(segment["x1"])), int(round(segment["y1"]))),
            (int(round(segment["x2"])), int(round(segment["y2"]))),
            (0, 255, 255),
            3,
            cv2.LINE_AA,
        )

    cv2.circle(annotated, outer_center, 8, (255, 0, 0), -1)
    cv2.ellipse(
        annotated,
        obstruction_center,
        obstruction_axes,
        float(obstruction_ellipse["angle_deg"]),
        0,
        360,
        (0, 255, 0),
        3,
    )
    cv2.circle(annotated, obstruction_center, 9, (0, 255, 0), 3)
    cv2.circle(annotated, spider_center, 9, (0, 0, 255), 3)
    cv2.arrowedLine(
        annotated,
        outer_center,
        spider_center,
        (0, 220, 255),
        3,
        tipLength=0.12,
    )
    return annotated


def build_report(
    feature: Dict[str, Any],
    profile: Dict[str, Any],
    mirror_choice: str,
) -> Dict[str, Any]:
    outer_radius = float(feature["outer_radius_px"])
    primary_error = json_to_vector(feature["primary_vector_px"])
    secondary_error = json_to_vector(feature["secondary_vector_px"])
    primary_offset = math.hypot(float(primary_error[0]), float(primary_error[1]))
    secondary_offset = math.hypot(float(secondary_error[0]), float(secondary_error[1]))
    primary_ratio = primary_offset / max(outer_radius, 1.0)
    secondary_ratio = secondary_offset / max(outer_radius, 1.0)
    if max(primary_ratio, secondary_ratio) <= 0.015:
        status = "excellent"
    elif max(primary_ratio, secondary_ratio) <= 0.03:
        status = "good"
    elif max(primary_ratio, secondary_ratio) <= 0.06:
        status = "acceptable"
    else:
        status = "poor"

    guidance = compute_guidance(feature, profile, mirror_choice)
    screws = build_screw_output(guidance, mirror_choice)
    return {
        "title": "Reglage des vis de collimation",
        "screws": screws,
        "metrics": {
            "status": status,
            "score_100": float(
                np.clip(
                    100.0
                    / (
                        1.0
                        + max(primary_ratio, secondary_ratio)
                        / SCORE_REFERENCE_ERROR
                    ),
                    0.0,
                    100.0,
                )
            ),
            "primary_offset_px": primary_offset,
            "secondary_offset_px": secondary_offset,
            "outer_radius_px": outer_radius,
        },
    }


# Analyse une image et enregistre l'annotation ainsi que le rapport JSON.
def analyze_image(
    image_path: ImagePath,
    output_dir: ImagePath = OUTPUT_DIRECTORY,
    calibration_profile_path: ImagePath = CALIBRATION_PROFILE_PATH,
    live_json_path: ImagePath = LIVE_JSON_PATH,
    mirror: str = "all",
) -> Dict[str, Any]:
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    profile_path = Path(calibration_profile_path)
    live_json_path = Path(live_json_path)

    image = read_image(image_path)
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")
    profile = load_calibration_profile(profile_path)
    debug_images: Dict[str, np.ndarray] = {}
    feature = detect_geometry_feature(
        image,
        debug_images=debug_images,
        include_spider_segments=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_processing_steps(
        output_dir,
        image_path.stem,
        debug_images,
    )
    if not feature.get("available"):
        raise RuntimeError(
            (feature.get("reason") or "Geometry feature not detected")
            + f". Processing steps saved in: {output_dir}"
        )

    annotated_path = output_dir / f"{image_path.stem}_geometry_annotated.png"
    report_path = output_dir / f"{image_path.stem}_report.json"
    write_image(annotated_path, draw_annotation(image, feature))

    report = build_report(
        feature=feature,
        profile=profile,
        mirror_choice=mirror,
    )
    write_json(report_path, report)
    write_json(live_json_path, report)
    return {
        "report_path": report_path,
        "annotated_path": annotated_path,
        "report": report,
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python newton_collimation.py "chemin/vers/image.jpg"')
    result = analyze_image(sys.argv[1])
    print(f"Annotated image: {result['annotated_path']}")
    print(f"Report JSON: {result['report_path']}")
    print(f"Live JSON: {LIVE_JSON_PATH}")


if __name__ == "__main__":
    main()
