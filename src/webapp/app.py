from pathlib import Path
import tempfile
import json

import cv2
import tifffile
import gradio as gr
import numpy as np
from ultralytics import YOLO


MODEL_PATH = "runs/segment/runs/segment/outputs/training_round3/yolo11m_1024_b16_lightaug_e500/weights/best.pt"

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
}

model = YOLO(MODEL_PATH)



def load_image_file(file_obj):
    if file_obj is None:
        return None

    print("DEBUG file_obj type:", type(file_obj), flush=True)
    print("DEBUG file_obj:", file_obj, flush=True)

    if isinstance(file_obj, str):
        image_path = file_obj
    elif isinstance(file_obj, dict):
        image_path = file_obj.get("path") or file_obj.get("name")
    else:
        image_path = getattr(file_obj, "name", None) or getattr(file_obj, "path", None)

    if image_path is None:
        raise ValueError(f"Could not get path from uploaded file object: {type(file_obj)}")

    image_path = str(image_path)
    suffix = Path(image_path).suffix.lower()
    print("DEBUG image_path:", image_path, flush=True)
    print("DEBUG suffix:", suffix, flush=True)

    image = None

    # Try TIFF reader first. This also works when Gradio temp path lost the .tiff suffix.
    try:
        image = tifffile.imread(image_path)
        print("DEBUG read with tifffile:", image.shape, image.dtype, flush=True)
    except Exception as e:
        print("DEBUG tifffile failed:", repr(e), flush=True)

    # Fallback for PNG/JPG.
    if image is None:
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Could not read image with tifffile or cv2: {image_path}")
        print("DEBUG read with cv2:", image.shape, image.dtype, flush=True)

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        elif suffix in [".png", ".jpg", ".jpeg"]:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image[:, :, :3]
            image = image.astype("float32")
            low, high = np.percentile(image, [0.5, 99.5])
            if high > low:
                image = 255.0 * (image - low) / (high - low)
            image = np.clip(image, 0, 255).astype("uint8")
        return image.astype("uint8")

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
        imgsz=1024,
        conf=0.05,
        device=0,
        save=False,
        verbose=False,
    )

    predictions = []

    for result in results:
        if result.masks is None:
            continue

        for mask_xy, cls_id, score in zip(
            result.masks.xy,
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            class_name = model.names[int(cls_id)]
            predictions.append({
                "class_name": class_name,
                "score": float(score),
                "points": mask_xy.astype("int32").tolist(),
            })

    return {
        "image": image_rgb.tolist(),
        "predictions": predictions,
    }


def draw_from_state(state, selected_classes, conf_threshold, show_labels):
    if state is None:
        return None, None

    image_rgb = np.array(state["image"], dtype=np.uint8)
    output_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    for pred in state["predictions"]:
        class_name = pred["class_name"]
        score = pred["score"]

        if class_name not in selected_classes:
            continue

        if score < conf_threshold:
            continue

        pts = np.array(pred["points"], dtype=np.int32)
        color = CLASS_COLORS.get(class_name, (0, 255, 0))

        cv2.polylines(output_bgr, [pts], isClosed=True, color=color, thickness=2)

        if show_labels and len(pts) > 0:
            x, y = pts[0]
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


def process_uploaded_image(image, selected_classes, conf_threshold, show_labels):
    image = load_image_file(image)
    state = run_model(image)
    output, image_file, contours_file = draw_from_state(state, selected_classes, conf_threshold, show_labels)
    return output, image_file, contours_file, state


with gr.Blocks(title="BW Segment Elements") as demo:
    gr.Markdown("# Bitewing Element Segmentation")
    gr.Markdown("Upload a bitewing radiograph, select classes, and visualize predicted contours.")

    prediction_state = gr.State(None)

    with gr.Row():
        input_image = gr.File(label="Upload bitewing", file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff"])
        output_image = gr.Image(type="numpy", label="Predicted contours")

    selected_classes = gr.CheckboxGroup(
        choices=CLASSES,
        value=["Caries", "Dental Pulp", "Enamel", "Dentine"],
        label="Classes to display",
    )

    with gr.Row():
        conf_threshold = gr.Slider(
            minimum=0.05,
            maximum=0.90,
            value=0.40,
            step=0.05,
            label="Confidence threshold",
        )
        show_labels = gr.Checkbox(value=False, label="Show labels")

    run_button = gr.Button("Run segmentation again")
    with gr.Row():
        download_image = gr.DownloadButton(label="⬇️ Download image", value=None)
        download_contours = gr.DownloadButton(label="⬇️ Download contours JSON", value=None)

    input_image.change(
        fn=process_uploaded_image,
        inputs=[input_image, selected_classes, conf_threshold, show_labels],
        outputs=[output_image, download_image, download_contours, prediction_state],
    )

    selected_classes.change(
        fn=draw_from_state,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels],
        outputs=[output_image, download_image, download_contours],
    )

    conf_threshold.change(
        fn=draw_from_state,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels],
        outputs=[output_image, download_image, download_contours],
    )

    show_labels.change(
        fn=draw_from_state,
        inputs=[prediction_state, selected_classes, conf_threshold, show_labels],
        outputs=[output_image, download_image, download_contours],
    )

    run_button.click(
        fn=process_uploaded_image,
        inputs=[input_image, selected_classes, conf_threshold, show_labels],
        outputs=[output_image, download_image, download_contours, prediction_state],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
