from pathlib import Path
import tempfile
import json

import cv2
import gradio as gr
import numpy as np
import tifffile
from ultralytics import YOLO


MODEL_PATH = "runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt"

CLASSES = [
    "Caries",
    "Dental Pulp",
    "Enamel",
    "Dentine",
    "Horizontal Bone Loss",
    "Alveolar Bone Level",
    "Filling-Normal Margin",
    "Overhanging Normal Margin",
    "Root Canal Filling",
    "Pulp Stone",
    "other",
    "proximal_side",
]

CLASS_COLORS = {
    "Caries": (255, 0, 0),
    "Dental Pulp": (0, 128, 255),
    "Enamel": (0, 255, 0),
    "Dentine": (255, 0, 255),
    "Horizontal Bone Loss": (80, 40, 0),
    "Alveolar Bone Level": (0, 255, 255),
    "Filling-Normal Margin": (255, 0, 255),
    "Overhanging Normal Margin": (255, 255, 0),
    "Root Canal Filling": (255, 215, 0),
    "Pulp Stone": (128, 0, 128),
    "other": (180, 180, 180),
    "proximal_side": (255, 255, 255),
}

GT_LABEL_ROOTS = [
    Path("data/yolo_with_proximal_sides/labels/test"),
    Path("data/yolo_with_proximal_sides/labels/val"),
    Path("data/yolo_with_proximal_sides/labels/train"),
]


def find_ground_truth_label(image_stem):
    for label_root in GT_LABEL_ROOTS:
        label_path = label_root / f"{image_stem}.txt"
        if label_path.exists():
            return label_path
    return None


def draw_ground_truth(image_rgb, image_stem, selected_classes, show_labels, visualization_mode):
    label_path = find_ground_truth_label(image_stem)
    if label_path is None:
        return None

    output_bgr = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    height, width = image_rgb.shape[:2]

    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue

        class_id = int(parts[0])
        class_name = CLASSES[class_id] if class_id < len(CLASSES) else str(class_id)

        if class_name not in selected_classes:
            continue

        coords = list(map(float, parts[1:]))
        points = []

        for x, y in zip(coords[0::2], coords[1::2]):
            points.append([int(x * width), int(y * height)])

        if len(points) < 3:
            continue

        pts = np.array(points, dtype=np.int32)
        color = CLASS_COLORS.get(class_name, (0, 255, 0))

        if visualization_mode == "Bounding boxes":
            x, y, w, h = cv2.boundingRect(pts)
            cv2.rectangle(output_bgr, (x, y), (x + w, y + h), color=color, thickness=2)
            label_anchor = (x, y)
        else:
            cv2.polylines(output_bgr, [pts], isClosed=True, color=color, thickness=2)
            label_anchor = tuple(pts[0])

        if show_labels:
            cv2.putText(
                output_bgr,
                f"GT {class_name}",
                label_anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

model = YOLO(MODEL_PATH)
current_model_path = MODEL_PATH


def discover_models():
    search_roots = [
        Path("runs/segment/runs/segment/outputs"),
        Path("runs/segment/outputs"),
    ]

    models = []
    for root in search_roots:
        if not root.exists():
            continue
        for best_pt in sorted(root.rglob("weights/best.pt")):
            models.append(str(best_pt))

    if MODEL_PATH not in models:
        models.insert(0, MODEL_PATH)

    return sorted(set(models))


def set_model(model_path):
    global model, current_model_path

    if model_path != current_model_path:
        model = YOLO(model_path)
        current_model_path = model_path

    return f"Current model: {current_model_path}"


def load_model_and_process(model_path, file_obj, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode):
    status = set_model(model_path)

    if file_obj is None:
        return (
            status,
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(visible=False),
            None,
            None,
            None,
        )

    image_rgb, output_rgb, ground_truth_rgb, image_file, contours_file, state = process_uploaded_image(
        file_obj,
        selected_classes,
        conf_threshold,
        show_labels,
        visualization_mode,
        developer_mode,
    )

    return status, image_rgb, output_rgb, ground_truth_rgb, image_file, contours_file, state



def get_file_path(file_obj):
    if file_obj is None:
        return None
    if isinstance(file_obj, str):
        return file_obj
    if isinstance(file_obj, dict):
        return file_obj.get("path") or file_obj.get("name")
    return getattr(file_obj, "name", None) or getattr(file_obj, "path", None)


def load_image_file(file_obj):
    image_path = get_file_path(file_obj)
    if image_path is None:
        return None

    image_path = str(image_path)

    image = None
    try:
        image = tifffile.imread(image_path)
    except Exception:
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    if image.ndim == 3:
        image = image[:, :, :3]
        image = image.astype("float32")
        low, high = np.percentile(image, [0.5, 99.5])
        if high > low:
            image = 255.0 * (image - low) / (high - low)
        image = np.clip(image, 0, 255).astype("uint8")
        return image

    image = image.astype("float32")
    low, high = np.percentile(image, [0.5, 99.5])

    if high > low:
        image = 255.0 * (image - low) / (high - low)
    else:
        image = image * 0

    image = np.clip(image, 0, 255).astype("uint8")
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def save_output(output_rgb):
    out_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(out_file.name, cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR))
    return out_file.name


def save_contours_json(state, selected_classes, conf_threshold):
    if state is None:
        return None

    filtered = []
    for pred in state["predictions"]:
        if pred["class_name"] in selected_classes and pred["score"] >= conf_threshold:
            filtered.append(pred)

    out_file = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
    json.dump({"predictions": filtered}, out_file, indent=2)
    out_file.close()
    return out_file.name


def run_model(image_rgb):
    if image_rgb is None:
        return None

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name
        cv2.imwrite(tmp_path, image_bgr)

    results = model.predict(
        source=tmp_path,
        imgsz=1280,
        conf=0.05,
        device=0,
        save=False,
        verbose=False,
    )

    predictions = []

    for result in results:
        if result.masks is None:
            continue

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()

        for mask_xy, box_xyxy, cls_id, score in zip(
            result.masks.xy,
            boxes_xyxy,
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            class_name = model.names[int(cls_id)]
            predictions.append({
                "class_name": class_name,
                "score": float(score),
                "points": mask_xy.astype("int32").tolist(),
                "box": box_xyxy.astype("int32").tolist(),
            })

    return {
        "image": image_rgb.tolist(),
        "predictions": predictions,
    }


def draw_from_state(state, selected_classes, conf_threshold, show_labels, visualization_mode):
    if state is None:
        return None, None, None

    image_rgb = np.array(state["image"], dtype=np.uint8)
    output_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    for pred in state["predictions"]:
        class_name = pred["class_name"]
        score = pred["score"]

        if class_name not in selected_classes:
            continue
        if score < conf_threshold:
            continue

        color = CLASS_COLORS.get(class_name, (0, 255, 0))

        if visualization_mode == "Bounding boxes":
            x1, y1, x2, y2 = map(int, pred["box"])
            cv2.rectangle(output_bgr, (x1, y1), (x2, y2), color=color, thickness=2)
            label_anchor = (x1, y1)
        else:
            pts = np.array(pred["points"], dtype=np.int32)
            cv2.polylines(output_bgr, [pts], isClosed=True, color=color, thickness=2)
            label_anchor = tuple(pts[0]) if len(pts) > 0 else None

        if show_labels and label_anchor is not None:
            x, y = label_anchor
            cv2.putText(
                output_bgr,
                f"{class_name} {score:.2f}",
                (int(x), int(y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    image_file = save_output(output_rgb)
    contours_file = save_contours_json(state, selected_classes, conf_threshold)

    return output_rgb, image_file, contours_file


def redraw_prediction_and_ground_truth(state, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode):
    if state is None:
        return gr.update(value=None, visible=False), gr.update(value=None, visible=False), None, None

    output_rgb, image_file, contours_file = draw_from_state(
        state,
        selected_classes,
        conf_threshold,
        show_labels,
        visualization_mode,
    )

    image_rgb = np.array(state["image"], dtype=np.uint8)
    image_stem = state.get("image_stem", "")

    ground_truth_rgb = draw_ground_truth(
        image_rgb,
        image_stem,
        selected_classes,
        show_labels,
        visualization_mode,
    )

    return (
        gr.update(value=output_rgb, visible=True),
        gr.update(value=ground_truth_rgb, visible=bool(developer_mode and ground_truth_rgb is not None)),
        image_file,
        contours_file,
    )


def select_no_classes():
    return []


def select_all_classes():
    return CLASSES


def process_uploaded_image(file_obj, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode):
    if file_obj is None:
        return (
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(visible=False),
            None,
            None,
            None,
        )

    image_path = get_file_path(file_obj)
    image_rgb = load_image_file(file_obj)
    state = run_model(image_rgb)
    image_stem = Path(str(image_path)).stem if image_path is not None else ""
    state["image_stem"] = image_stem

    output_rgb, image_file, contours_file = draw_from_state(
        state,
        selected_classes,
        conf_threshold,
        show_labels,
        visualization_mode,
    )
    ground_truth_rgb = draw_ground_truth(
        image_rgb,
        image_stem,
        selected_classes,
        show_labels,
        visualization_mode,
    )
    return (
        gr.update(value=image_rgb, visible=True),
        gr.update(value=output_rgb, visible=True),
        gr.update(value=ground_truth_rgb, visible=bool(developer_mode and ground_truth_rgb is not None)),
        gr.update(visible=True),
        image_file,
        contours_file,
        state,
    )


with gr.Blocks(title="BW Segment Elements") as demo:
    gr.Markdown("# Bitewing Element Segmentation")
    gr.Markdown("Upload a bitewing radiograph, select classes, and visualize predicted contours.")

    prediction_state = gr.State(None)

    developer_mode = gr.Checkbox(value=False, label="Developer Mode")

    model_selector = gr.Dropdown(
        choices=discover_models(),
        value=MODEL_PATH,
        label="Developer Mode: inference model",
        visible=False,
    )

    load_model_button = gr.Button(
        "Load selected model",
        visible=False,
    )

    model_status = gr.Textbox(
        value=f"Current model: {MODEL_PATH}",
        label="Model status",
        interactive=False,
        visible=False,
    )


    def toggle_developer_mode(enabled, state):
        has_image = state is not None
        return (
            gr.update(visible=enabled),
            gr.update(visible=enabled),
            gr.update(visible=enabled),
            gr.update(visible=bool(enabled and has_image)),
        )

    input_file = gr.File(
        label="Upload bitewing",
        file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff"],
    )

    with gr.Row():
        original_image = gr.Image(type="numpy", label="Original bitewing", visible=False)
        output_image = gr.Image(type="numpy", label="Predicted contours", visible=False)
        ground_truth_image = gr.Image(
            type="numpy",
            label="Developer Mode: ground truth annotations",
            visible=False,
        )


    developer_mode.change(
        fn=toggle_developer_mode,
        inputs=[developer_mode, prediction_state],
        outputs=[model_selector, load_model_button, model_status, ground_truth_image],
    )

    with gr.Group(visible=False) as controls_panel:
        selected_classes = gr.CheckboxGroup(
            choices=CLASSES,
            value=["Caries", "Dental Pulp", "Enamel", "Dentine", "proximal_side"],
            label="Classes to display",
        )

        with gr.Row():
            select_none_button = gr.Button("Select none")
            select_all_button = gr.Button("Select all")

        with gr.Row():
            conf_threshold = gr.Slider(
                minimum=0.05,
                maximum=0.90,
                value=0.40,
                step=0.05,
                label="Confidence threshold",
            )
            show_labels = gr.Checkbox(value=False, label="Show labels")
            visualization_mode = gr.Radio(
                choices=["Contours", "Bounding boxes"],
                value="Contours",
                label="Visualization mode",
            )

        run_button = gr.Button("Run segmentation again")

        with gr.Row():
            download_image = gr.DownloadButton(label="⬇️ Download image", value=None)
            download_contours = gr.DownloadButton(label="⬇️ Download contours JSON", value=None)


    load_model_button.click(
        fn=load_model_and_process,
        inputs=[model_selector, input_file, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[
            model_status,
            original_image,
            output_image,
            ground_truth_image,
            controls_panel,
            download_image,
            download_contours,
            prediction_state,
        ],
    )

    input_file.change(
        fn=process_uploaded_image,
        inputs=[input_file, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[original_image, output_image, ground_truth_image, controls_panel, download_image, download_contours, prediction_state],
    )

    select_none_button.click(
        fn=select_no_classes,
        inputs=[],
        outputs=[selected_classes],
    ).then(
        fn=redraw_prediction_and_ground_truth,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[output_image, ground_truth_image, download_image, download_contours],
    )

    select_all_button.click(
        fn=select_all_classes,
        inputs=[],
        outputs=[selected_classes],
    ).then(
        fn=redraw_prediction_and_ground_truth,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[output_image, ground_truth_image, download_image, download_contours],
    )

    selected_classes.change(
        fn=redraw_prediction_and_ground_truth,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[output_image, ground_truth_image, download_image, download_contours],
    )

    conf_threshold.change(
        fn=redraw_prediction_and_ground_truth,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[output_image, ground_truth_image, download_image, download_contours],
    )

    show_labels.change(
        fn=redraw_prediction_and_ground_truth,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[output_image, ground_truth_image, download_image, download_contours],
    )

    visualization_mode.change(
        fn=redraw_prediction_and_ground_truth,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[output_image, ground_truth_image, download_image, download_contours],
    )

    run_button.click(
        fn=process_uploaded_image,
        inputs=[input_file, selected_classes, conf_threshold, show_labels, visualization_mode, developer_mode],
        outputs=[original_image, output_image, ground_truth_image, controls_panel, download_image, download_contours, prediction_state],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
