from pathlib import Path
import tempfile

import cv2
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


def predict(image, selected_classes, conf_threshold, show_labels):
    if image is None:
        return None, None

    image_rgb = image.copy()
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name
        cv2.imwrite(tmp_path, image_bgr)

    results = model.predict(
        source=tmp_path,
        imgsz=1024,
        conf=conf_threshold,
        device=0,
        save=False,
        verbose=False,
    )

    output = image_bgr.copy()
    names = model.names

    for result in results:
        if result.masks is None:
            continue

        for mask_xy, cls_id, score in zip(
            result.masks.xy,
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            class_name = names[int(cls_id)]

            if class_name not in selected_classes:
                continue

            color = CLASS_COLORS.get(class_name, (0, 255, 0))
            pts = mask_xy.astype("int32")

            cv2.polylines(output, [pts], isClosed=True, color=color, thickness=2)

            if show_labels and len(pts) > 0:
                x, y = pts[0]
                label = f"{class_name} {score:.2f}"
                cv2.putText(
                    output,
                    label,
                    (int(x), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

    out_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(out_file.name, cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR))

    return output_rgb, out_file.name


with gr.Blocks(title="BW Segment Elements") as demo:
    gr.Markdown("# Bitewing Element Segmentation")
    gr.Markdown("Upload a bitewing radiograph, select classes, and visualize predicted contours.")

    with gr.Row():
        input_image = gr.Image(type="numpy", label="Upload bitewing")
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

    run_button = gr.Button("Run segmentation")
    download_file = gr.File(label="Download result")

    run_button.click(
        fn=predict,
        inputs=[input_image, selected_classes, conf_threshold, show_labels],
        outputs=[output_image, download_file],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
