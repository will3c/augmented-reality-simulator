import cv2
import numpy as np

class SettingsPanel:
    def __init__(self, panel_width=280, default_focal="1000", default_size="12"):
        self.width = panel_width
        self.focal_str = default_focal
        self.size_str = default_size
        self.active_field = None
        # Modes: 'OTSU_GLOBAL', 'YOLO_OTSU', 'YOLO_SEG'
        self.detection_mode = "YOLO_SEG"
        self.selected_info = None

    def handle_mouse_click(self, x, y, frame_width):
        """
        Handles mouse clicks inside the sidebar.
        Returns True if a mode switch button was pressed (to clear locked target).
        """
        if x < frame_width:
            self.active_field = None
            return False

        panel_x = frame_width
        mode_changed = False

        # 1. Focal length field
        if 55 <= y <= 85 and panel_x + 15 <= x <= panel_x + 265:
            self.active_field = 'focal'
        # 2. Marker size field
        elif 110 <= y <= 140 and panel_x + 15 <= x <= panel_x + 265:
            self.active_field = 'size'
        # 3. Mode Buttons (Clear lock on switch)
        elif panel_x + 15 <= x <= panel_x + 265:
            if 175 <= y <= 200:
                if self.detection_mode != "OTSU_GLOBAL":
                    self.detection_mode = "OTSU_GLOBAL"
                    mode_changed = True
            elif 205 <= y <= 230:
                if self.detection_mode != "YOLO_OTSU":
                    self.detection_mode = "YOLO_OTSU"
                    mode_changed = True
            elif 235 <= y <= 260:
                if self.detection_mode != "YOLO_SEG":
                    self.detection_mode = "YOLO_SEG"
                    mode_changed = True
            else:
                self.active_field = None
        else:
            self.active_field = None

        return mode_changed

    def handle_key_press(self, key):
        if key == 8:  # Backspace
            if self.active_field == 'focal' and len(self.focal_str) > 0:
                self.focal_str = self.focal_str[:-1]
            elif self.active_field == 'size' and len(self.size_str) > 0:
                self.size_str = self.size_str[:-1]
        elif key in (10, 13):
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
        panel[:] = (30, 30, 30)

        cv2.putText(panel, "Calibrage de la caméra", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Champ de distance focale
        cv2.putText(panel, "Distance focale (px) :", (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        f_color = (0, 220, 0) if self.active_field == 'focal' else (80, 80, 80)
        cv2.rectangle(panel, (15, 55), (265, 85), f_color, 2)
        cur_f = "|" if self.active_field == 'focal' else ""
        cv2.putText(panel, f"{self.focal_str}{cur_f}", (25, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        # Taille du marqueur
        cv2.putText(panel, "Taille du marqueur ArUco (cm) :", (15, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        s_color = (0, 220, 0) if self.active_field == 'size' else (80, 80, 80)
        cv2.rectangle(panel, (15, 110), (265, 140), s_color, 2)
        cur_s = "|" if self.active_field == 'size' else ""
        cv2.putText(panel, f"{self.size_str}{cur_s}", (25, 131), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        # Méthode de détection
        cv2.putText(panel, "Méthode de détection :", (15, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        # Bouton 1 : seuil global d’Otsu
        b1 = (0, 180, 0) if self.detection_mode == "OTSU_GLOBAL" else (60, 60, 60)
        cv2.rectangle(panel, (15, 175), (265, 200), b1, -1)
        cv2.putText(panel, "1. Otsu global (cours)", (25, 192), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)

        # Bouton 2 : YOLO et Otsu local
        b2 = (0, 180, 0) if self.detection_mode == "YOLO_OTSU" else (60, 60, 60)
        cv2.rectangle(panel, (15, 205), (265, 230), b2, -1)
        cv2.putText(panel, "2. YOLO et Otsu local (hybride)", (25, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)

        # Bouton 3 : segmentation YOLO
        b3 = (0, 180, 0) if self.detection_mode == "YOLO_SEG" else (60, 60, 60)
        cv2.rectangle(panel, (15, 235), (265, 260), b3, -1)
        cv2.putText(panel, "3. YOLOv8 (masques IA)", (25, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)

        # --- DONNÉES DE L’OBJET ---
        card_y = 280
        cv2.line(panel, (15, card_y), (265, card_y), (70, 70, 70), 1)
        cv2.putText(panel, "Objet sélectionné", (15, card_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        if self.selected_info is not None:
            info = self.selected_info
            cv2.putText(panel, f"Objet : {info['name']}", (15, card_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.putText(panel, f"Largeur (L) : {info['w_cm']:.1f} cm", (15, card_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 100), 1)
            cv2.putText(panel, f"Hauteur (H) : {info['h_cm']:.1f} cm", (15, card_y + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 100), 1)

            dist_str = f"{info['dist_cm']:.1f} cm" if info.get('dist_cm') is not None else "Non disponible"
            cv2.putText(panel, f"Distance du marqueur : {dist_str}", (15, card_y + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 255), 1)

            z_plane = f"{info['z_plane_cm']:.1f} cm" if info.get('z_plane_cm') is not None else "Non disponible"
            cv2.putText(panel, f"Plan Z : {z_plane}", (15, card_y + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
            cv2.putText(panel, f"Marqueur : {info.get('marker_size_cm', 12.0):.1f} cm", (15, card_y + 180), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
        else:
            cv2.putText(panel, "Cliquez sur un objet dans l’image", (15, card_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)
            cv2.putText(panel, "pour afficher ses mesures.", (15, card_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

        cv2.putText(panel, "Appuyez sur « c » pour désélectionner", (15, frame_height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
        cv2.putText(panel, "Appuyez sur « q » pour quitter", (15, frame_height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

        return panel