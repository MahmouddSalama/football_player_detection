import torch
import cv2
import numpy as np
from ultralyticsplus import YOLO, render_result

HF_MODEL_ID = 'uisikdag/football_players_rf'

def load_yolo_model(model_id=HF_MODEL_ID):
    print(f"Executing load_yolo_model for '{model_id}'...")
    try:
        model = YOLO(model_id)
        if torch.cuda.is_available():
            print(f"CUDA (GPU) is available. Model '{model_id}' may run on GPU.")
        else:
            print(f"CUDA not available. Model '{model_id}' will run on CPU.")
        return model
    except Exception as e:
        print(f"Error during model loading '{model_id}': {e}")
        raise

def process_frame(frame: np.ndarray, model: YOLO, confidence_threshold: float, iou_threshold: float):

    model.overrides['conf'] = confidence_threshold
    model.overrides['iou'] = iou_threshold

    results = model.predict(frame, verbose=False)
    results_obj = None
    rendered_frame = frame.copy() 

    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        results_obj = results[0]
        try:
            render = render_result(model=model, image=frame, result=results_obj)
            rendered_frame_rgb = np.array(render)
            rendered_frame = cv2.cvtColor(rendered_frame_rgb, cv2.COLOR_RGBA2RGB)
        except Exception as e:
             print(f"Error using render_result: {e}")
             rendered_frame = frame.copy()
    elif results:
        results_obj = results[0]

    return rendered_frame, results_obj
