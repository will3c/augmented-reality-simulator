import cv2
import numpy as np

class SettingsPanel:
    def __init__(self, panel_width=280, default_focal="1000", default_size="12"):
        self.width = panel_width
        self.focal_str = default_focal
        self.size_str = default_size
        self.active_field = None  # 'focal', 'size', or None
        self.detection_mode = "YOLO"  # Default to YOLO ('OTSU' or 'YOLO')
        self.selected_info = None  # Dictionary holding telemetry data of clicked object

    def handle_mouse_click(self, x, y, frame_width):
        if x < frame_width:
            self.active_field = None
            return

        panel_x = frame_width
        # 1. Focal box area
        if 60 <= y <= 90 and panel_x + 15 <= x <= panel_x + 265:
            self.active_field = 'focal'
        # 2. Marker size box area
        elif 120 <= y <= 150 and panel_x + 15 <= x <= panel_x + 265:
            self.active_field = 'size'
        # 3. Model selector buttons
        elif 180 <= y <= 210:
            if panel_x + 15 <= x <= panel_x + 135:
                self.detection_mode = "OTSU"
            elif panel_x + 145 <= x <= panel_x + 265:
                self.detection_mode = "YOLO"
        else:
            self.active_field = None

    def handle_key_press(self, key):
        if key == 8:  # Backspace
            if self.active_field == 'focal' and len(self.focal_str) > 0:
                self.focal_str = self.focal_str[:-1]
            elif self.active_field == 'size' and len(self.size_str) > 0:
                self.size_str = self.size_str[:-1]
        elif key in (10, 13):  # Enter
            self.active_field = None
        elif ord('0') <= key <= ord('9') or key == ord('.'):
            char = chr(key)
            if self.active_field == 'focal' and len(self.focal_str) < 6 and char != '.':
                self.focal_str += char
            elif self.active_field == 'size' and len(self.size_str) < 5:
                if char != '.' or '.' not in self.size_str:
                    self.size_str += char

    def render(self, frame_height):
        panel = np.zeros((frame_height, self.width, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)  # Dark sleek background

        cv2.putText(panel, "Camera & AR Settings", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Focal field
        cv2.putText(panel, "Focal Length (px):", (15, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        f_color = (0, 220, 0) if self.active_field == 'focal' else (80, 80, 80)
        cv2.rectangle(panel, (15, 60), (265, 90), f_color, 2)
        cur_f = "|" if self.active_field == 'focal' else ""
        cv2.putText(panel, f"{self.focal_str}{cur_f}", (25, 82), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # ArUco marker size field
        cv2.putText(panel, "ArUco Marker Size (cm):", (15, 115), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        s_color = (0, 220, 0) if self.active_field == 'size' else (80, 80, 80)
        cv2.rectangle(panel, (15, 120), (265, 150), s_color, 2)
        cur_s = "|" if self.active_field == 'size' else ""
        cv2.putText(panel, f"{self.size_str}{cur_s}", (25, 142), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Model Toggle Buttons
        cv2.putText(panel, "Detection Mode:", (15, 175), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        b_otsu = (0, 200, 0) if self.detection_mode == "OTSU" else (60, 60, 60)
        cv2.rectangle(panel, (15, 180), (135, 210), b_otsu, -1)
        cv2.putText(panel, "Otsu", (55, 201), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

        b_yolo = (0, 200, 0) if self.detection_mode == "YOLO" else (60, 60, 60)
        cv2.rectangle(panel, (145, 180), (265, 210), b_yolo, -1)
        cv2.putText(panel, "YOLOv8", (178, 201), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

        # ---------------- TARGET TELEMETRY CARD ----------------
        card_y = 230
        cv2.line(panel, (15, card_y), (265, card_y), (70, 70, 70), 1)
        cv2.putText(panel, "Target Inspection", (15, card_y + 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

        if self.selected_info is not None:
            info = self.selected_info
            # Object Name / Type
            cv2.putText(panel, f"Target: {info['name']}", (15, card_y + 55), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Dimensions
            cv2.putText(panel, f"Width  (W): {info['w_cm']:.1f} cm", (15, card_y + 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 100), 1)
            cv2.putText(panel, f"Height (H): {info['h_cm']:.1f} cm", (15, card_y + 105), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 100), 1)

            # Metric Distance to ArUco Origin
            dist_str = f"{info['dist_cm']:.1f} cm" if info['dist_cm'] is not None else "N/A"
            cv2.putText(panel, f"Dist to Origin: {dist_str}", (15, card_y + 130), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1)

            # ArUco Reference Specs
            z_plane_str = f"{info['z_plane_cm']:.1f} cm" if info['z_plane_cm'] is not None else "N/A"
            cv2.putText(panel, f"ArUco Plane Z: {z_plane_str}", (15, card_y + 160), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
            cv2.putText(panel, f"ArUco Marker: {info['marker_size_cm']:.1f} cm", (15, card_y + 180), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
        else:
            cv2.putText(panel, "Click any object in camera", (15, card_y + 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)
            cv2.putText(panel, "view to lock measurements.", (15, card_y + 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

        # Footer hints
        cv2.putText(panel, "Press 'q' to quit", (15, frame_height - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)

        return panel
