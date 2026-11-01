import cv2
import numpy as np

class SettingsPanel:
    def __init__(self, panel_width=240, default_focal="1000", default_size="12"):
        self.width = panel_width
        self.focal_str = default_focal
        self.size_str = default_size
        self.active_field = None  # 'focal', 'size', or None

    def handle_mouse_click(self, x, y, frame_width):
        """Processes mouse click events within the side panel coordinates."""
        if x < frame_width:
            self.active_field = None
            return

        panel_x = frame_width
        # Check Focal Box bounds
        if 65 <= y <= 95 and panel_x + 20 <= x <= panel_x + 220:
            self.active_field = 'focal'
        # Check Size Box bounds
        elif 135 <= y <= 165 and panel_x + 20 <= x <= panel_x + 220:
            self.active_field = 'size'
        else:
            self.active_field = None

    def handle_key_press(self, key):
        """Updates text values based on keyboard inputs (backspace, digits, enter)."""
        if key == 8:  # Backspace
            if self.active_field == 'focal' and len(self.focal_str) > 0:
                self.focal_str = self.focal_str[:-1]
            elif self.active_field == 'size' and len(self.size_str) > 0:
                self.size_str = self.size_str[:-1]
        elif key in (10, 13):  # Enter
            self.active_field = None
        elif ord('0') <= key <= ord('9') or key == ord('.'):
            char = chr(key)
            if self.active_field == 'focal' and len(self.focal_str) < 6:
                if char != '.':
                    self.focal_str += char
            elif self.active_field == 'size' and len(self.size_str) < 5:
                if char != '.' or '.' not in self.size_str:
                    self.size_str += char

    def render(self, frame_height):
        """Draws the dark settings sidebar with current text values."""
        panel = np.zeros((frame_height, self.width, 3), dtype=np.uint8)
        panel[:] = (35, 35, 35)

        cv2.putText(panel, "Camera Settings", (20, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Focal field
        cv2.putText(panel, "Focal Length (px):", (20, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        focal_color = (0, 200, 0) if self.active_field == 'focal' else (90, 90, 90)
        cv2.rectangle(panel, (20, 65), (220, 95), focal_color, 2)
        cursor_f = "|" if self.active_field == 'focal' else ""
        cv2.putText(panel, f"{self.focal_str}{cursor_f}", (30, 87), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Marker size field
        cv2.putText(panel, "Marker Width (cm):", (20, 130), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        size_color = (0, 200, 0) if self.active_field == 'size' else (90, 90, 90)
        cv2.rectangle(panel, (20, 135), (220, 165), size_color, 2)
        cursor_s = "|" if self.active_field == 'size' else ""
        cv2.putText(panel, f"{self.size_str}{cursor_s}", (30, 157), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Footer hints
        cv2.putText(panel, "Click field to edit", (20, frame_height - 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)
        cv2.putText(panel, "Press 'q' to quit", (20, frame_height - 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

        return panel