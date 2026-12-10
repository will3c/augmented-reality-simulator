import cv2
import numpy as np
from ultralytics import YOLO

COCO_LABELS_FR_CA = {
    "person": "personne",
    "bicycle": "vélo",
    "car": "voiture",
    "motorcycle": "moto",
    "airplane": "avion",
    "bus": "autobus",
    "train": "train",
    "truck": "camion",
    "boat": "bateau",
    "traffic light": "feu de circulation",
    "fire hydrant": "borne-fontaine",
    "stop sign": "panneau d’arrêt",
    "parking meter": "parcomètre",
    "bench": "banc",
    "bird": "oiseau",
    "cat": "chat",
    "dog": "chien",
    "horse": "cheval",
    "sheep": "mouton",
    "cow": "vache",
    "elephant": "éléphant",
    "bear": "ours",
    "zebra": "zèbre",
    "giraffe": "girafe",
    "backpack": "sac à dos",
    "umbrella": "parapluie",
    "handbag": "sac à main",
    "tie": "cravate",
    "suitcase": "valise",
    "frisbee": "disque volant",
    "skis": "skis",
    "snowboard": "planche à neige",
    "sports ball": "ballon de sport",
    "kite": "cerf-volant",
    "baseball bat": "bâton de baseball",
    "baseball glove": "gant de baseball",
    "skateboard": "planche à roulettes",
    "surfboard": "planche de surf",
    "tennis racket": "raquette de tennis",
    "bottle": "bouteille",
    "wine glass": "verre à vin",
    "cup": "tasse",
    "fork": "fourchette",
    "knife": "couteau",
    "spoon": "cuillère",
    "bowl": "bol",
    "banana": "banane",
    "apple": "pomme",
    "sandwich": "sandwich",
    "orange": "orange",
    "broccoli": "brocoli",
    "carrot": "carotte",
    "hot dog": "hot-dog",
    "pizza": "pizza",
    "donut": "beigne",
    "cake": "gâteau",
    "chair": "chaise",
    "couch": "sofa",
    "potted plant": "plante en pot",
    "bed": "lit",
    "dining table": "table de salle à manger",
    "toilet": "toilette",
    "tv": "téléviseur",
    "laptop": "ordinateur portable",
    "mouse": "souris",
    "remote": "télécommande",
    "keyboard": "clavier",
    "cell phone": "téléphone cellulaire",
    "microwave": "four à micro-ondes",
    "oven": "four",
    "toaster": "grille-pain",
    "sink": "évier",
    "refrigerator": "réfrigérateur",
    "book": "livre",
    "clock": "horloge",
    "vase": "vase",
    "scissors": "ciseaux",
    "teddy bear": "ourson en peluche",
    "hair drier": "séchoir à cheveux",
    "toothbrush": "brosse à dents",
}


class MLDetector:
    def __init__(self, model_name="yolov8n-seg.pt", conf_thresh=0.35):
        self.model = YOLO(model_name)
        self.conf = conf_thresh

    def detect_obstacles(self, frame, aruco_corners=None):
        h_frame, w_frame = frame.shape[:2]
        results = self.model(
            frame,
            verbose=False,
            conf=self.conf,
            imgsz=320,
            max_det=20,
        )
        valid_obstacles = []

        if not results or len(results) == 0:
            return valid_obstacles, None

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return valid_obstacles, None

        boxes = result.boxes
        masks = result.masks if (hasattr(result, 'masks') and result.masks is not None) else None

        for idx, box in enumerate(boxes):
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            model_label = str(self.model.names[cls_id])
            label = COCO_LABELS_FR_CA.get(model_label.lower(), "Objet détecté")

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_frame, x2), min(h_frame, y2)
            bw, bh = x2 - x1, y2 - y1

            if bw < 20 or bh < 20:
                continue

            if aruco_corners is not None and len(aruco_corners) > 0:
                pts = aruco_corners[0].reshape((4, 2))
                mx, my = np.mean(pts[:, 0]), np.mean(pts[:, 1])
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    continue

            if masks is not None and len(masks.xy) > idx:
                poly = masks.xy[idx]
                if len(poly) > 2:
                    cnt = poly.reshape((-1, 1, 2)).astype(np.int32)
                else:
                    cnt = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)
            else:
                cnt = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)

            bx, by, bw_tight, bh_tight = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else (bx + bw_tight // 2)
            cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else (by + bh_tight // 2)

            valid_obstacles.append({
                "contour": cnt,
                "centroid": (cx, cy),
                "bbox": (bx, by, bw_tight, bh_tight),
                "area": cv2.contourArea(cnt),
                "label": label,
                "confidence": conf,
            })

        return valid_obstacles, None