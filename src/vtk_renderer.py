import queue
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import vtk
from src.physics_3D import BALL_MATERIALS


class PyVTKRenderer:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self._requests = queue.Queue()
        self._ready = threading.Event()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._render_loop,
            name="pyvtk-render-thread",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=20.0):
            self._requests.put(None)
            raise TimeoutError("PyVTK n’a pas initialisé sa fenêtre de rendu.")
        if self._startup_error is not None:
            raise RuntimeError("Impossible d’initialiser le moteur de rendu PyVTK.") from self._startup_error

    def _initialize_vtk(self):
        self.sphere_source = vtk.vtkSphereSource()
        self.sphere_source.SetRadius(2.5)
        self.sphere_source.SetThetaResolution(32)
        self.sphere_source.SetPhiResolution(32)

        self.sphere_texture_map = vtk.vtkTextureMapToSphere()
        self.sphere_texture_map.SetInputConnection(self.sphere_source.GetOutputPort())
        self.sphere_texture_map.SetCenter(0.0, 0.0, 0.0)
        self.sphere_texture_map.PreventSeamOn()

        sphere_mapper = vtk.vtkPolyDataMapper()
        sphere_mapper.SetInputConnection(self.sphere_texture_map.GetOutputPort())
        self.sphere_actor = vtk.vtkActor()
        self.sphere_actor.SetMapper(sphere_mapper)
        sphere_property = self.sphere_actor.GetProperty()
        sphere_property.SetInterpolationToPBR()
        sphere_property.SetColor(*BALL_MATERIALS["rubber"]["color"])
        sphere_property.SetAmbient(0.2)
        sphere_property.SetDiffuse(0.8)
        sphere_property.SetMetallic(0.0)
        sphere_property.SetRoughness(BALL_MATERIALS["rubber"]["roughness"])
        self._create_striped_texture()
        self._create_dotted_texture()

        self.shadow_source = vtk.vtkDiskSource()
        self.shadow_source.SetInnerRadius(0.0)
        self.shadow_source.SetOuterRadius(1.0)
        self.shadow_source.SetCircumferentialResolution(48)
        shadow_mapper = vtk.vtkPolyDataMapper()
        shadow_mapper.SetInputConnection(self.shadow_source.GetOutputPort())
        self.shadow_actor = vtk.vtkActor()
        self.shadow_actor.SetMapper(shadow_mapper)
        shadow_property = self.shadow_actor.GetProperty()
        shadow_property.SetColor(0.0, 0.0, 0.0)
        shadow_property.SetOpacity(0.35)
        shadow_property.LightingOff()

        self.prism_poly_data = vtk.vtkPolyData()
        self.prism_extrusion = vtk.vtkLinearExtrusionFilter()
        self.prism_extrusion.SetInputData(self.prism_poly_data)
        self.prism_extrusion.SetExtrusionTypeToVectorExtrusion()
        self.prism_extrusion.SetVector(0.0, 0.0, 1.0)
        self.prism_extrusion.SetScaleFactor(1.0)
        self.prism_extrusion.CappingOn()
        prism_mapper = vtk.vtkPolyDataMapper()
        prism_mapper.SetInputConnection(self.prism_extrusion.GetOutputPort())
        self.prism_actor = vtk.vtkActor()
        self.prism_actor.SetMapper(prism_mapper)
        prism_property = self.prism_actor.GetProperty()
        prism_property.SetColor(0.08, 0.28, 0.42)
        prism_property.SetOpacity(0.32)
        prism_property.LightingOff()
        self.prism_actor.SetVisibility(False)

        self.prism_base_poly_data = vtk.vtkPolyData()
        base_mapper = vtk.vtkPolyDataMapper()
        base_mapper.SetInputData(self.prism_base_poly_data)
        self.prism_base_actor = vtk.vtkActor()
        self.prism_base_actor.SetMapper(base_mapper)
        base_property = self.prism_base_actor.GetProperty()
        base_property.SetColor(0.96, 0.98, 1.0)
        base_property.SetOpacity(0.72)
        base_property.LightingOff()
        self.prism_base_actor.SetVisibility(False)

        self.prism_outline_poly_data = vtk.vtkPolyData()
        outline_mapper = vtk.vtkPolyDataMapper()
        outline_mapper.SetInputData(self.prism_outline_poly_data)
        self.prism_outline_actor = vtk.vtkActor()
        self.prism_outline_actor.SetMapper(outline_mapper)
        outline_property = self.prism_outline_actor.GetProperty()
        outline_property.SetColor(0.02, 0.12, 0.18)
        outline_property.SetLineWidth(2.0)
        outline_property.LightingOff()
        self.prism_outline_actor.SetVisibility(False)

        self._prism_contour_cache = None
        self._prism_height_cache = None

        self.renderer = vtk.vtkRenderer()
        self.renderer.AddActor(self.prism_actor)
        self.renderer.AddActor(self.prism_base_actor)
        self.renderer.AddActor(self.prism_outline_actor)
        self.renderer.AddActor(self.shadow_actor)
        self.renderer.AddActor(self.sphere_actor)
        self.renderer.SetBackground(0.0, 0.0, 0.0)
        self.renderer.SetBackgroundAlpha(0.0)

        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetOffScreenRendering(1)
        self.render_window.SetAlphaBitPlanes(1)
        self.render_window.SetSize(self.width, self.height)
        self.render_window.AddRenderer(self.renderer)

        self.light = vtk.vtkLight()
        self.light.SetLightTypeToSceneLight()
        self.light.SetPositional(True)
        self.renderer.AddLight(self.light)

        self.window_to_image_filter = vtk.vtkWindowToImageFilter()
        self.window_to_image_filter.SetInput(self.render_window)
        self.window_to_image_filter.SetInputBufferTypeToRGBA()
        self.window_to_image_filter.ReadFrontBufferOff()

    def _create_striped_texture(self):
        texture_source = vtk.vtkImageCanvasSource2D()
        texture_source.SetScalarTypeToUnsignedChar()
        texture_source.SetNumberOfScalarComponents(3)
        texture_source.SetExtent(0, 511, 0, 255, 0, 0)
        texture_source.SetDrawColor(245, 245, 245)
        texture_source.FillBox(0, 511, 0, 255)
        texture_source.SetDrawColor(190, 25, 45)
        for x in range(32, 512, 96):
            texture_source.FillBox(x, min(x + 47, 511), 0, 255)

        self.striped_texture_source = texture_source
        self.striped_texture = vtk.vtkTexture()
        self.striped_texture.SetInputConnection(texture_source.GetOutputPort())
        self.striped_texture.InterpolateOn()

    def _create_dotted_texture(self):
        texture_source = vtk.vtkImageCanvasSource2D()
        texture_source.SetScalarTypeToUnsignedChar()
        texture_source.SetNumberOfScalarComponents(3)
        texture_source.SetExtent(0, 511, 0, 255, 0, 0)
        texture_source.SetDrawColor(245, 245, 245)
        texture_source.FillBox(0, 511, 0, 255)
        texture_source.SetDrawColor(25, 70, 165)
        radius = 12
        for row, center_y in enumerate(range(32, 256, 64)):
            offset = 0 if row % 2 == 0 else 32
            for center_x in range(-32 + offset, 545, 64):
                for dy in range(-radius, radius + 1):
                    half_width = int((radius**2 - dy**2) ** 0.5)
                    texture_source.FillBox(
                        center_x - half_width,
                        center_x + half_width,
                        center_y + dy,
                        center_y + dy,
                    )

        self.dotted_texture_source = texture_source
        self.dotted_texture = vtk.vtkTexture()
        self.dotted_texture.SetInputConnection(texture_source.GetOutputPort())
        self.dotted_texture.InterpolateOn()

    def _render_loop(self):
        try:
            self._initialize_vtk()
        except Exception as error:
            self._startup_error = error
            self._ready.set()
            return

        self._ready.set()
        while True:
            request = self._requests.get()
            if request is None:
                self.render_window.Finalize()
                return

            (
                width,
                height,
                engine,
                occlude_ball,
                occlude_shadow,
                result,
                completed,
            ) = request
            try:
                if (width, height) != (self.width, self.height):
                    self.width, self.height = width, height
                    self.render_window.SetSize(width, height)

                self._update_camera(engine)
                self._update_actors(engine)
                if not engine.active:
                    sphere_visible = self.sphere_actor.GetVisibility()
                    shadow_visible = self.shadow_actor.GetVisibility()
                    try:
                        self.sphere_actor.SetVisibility(False)
                        self.shadow_actor.SetVisibility(False)
                        result["rgba"] = self._capture_rgba()
                    finally:
                        self.sphere_actor.SetVisibility(sphere_visible)
                        self.shadow_actor.SetVisibility(shadow_visible)
                elif occlude_shadow or occlude_ball:
                    prism_visible = self.prism_actor.GetVisibility()
                    base_visible = self.prism_base_actor.GetVisibility()
                    outline_visible = self.prism_outline_actor.GetVisibility()
                    try:
                        self.sphere_actor.SetVisibility(False)
                        self.shadow_actor.SetVisibility(False)
                        if prism_visible or base_visible or outline_visible:
                            result["prism_rgba"] = self._capture_rgba()
                        self.prism_actor.SetVisibility(False)
                        self.prism_base_actor.SetVisibility(False)
                        self.prism_outline_actor.SetVisibility(False)
                        self.shadow_actor.SetVisibility(True)
                        result["shadow_rgba"] = self._capture_rgba()
                        self.shadow_actor.SetVisibility(False)
                        self.sphere_actor.SetVisibility(True)
                        result["ball_rgba"] = self._capture_rgba()
                    finally:
                        self.sphere_actor.SetVisibility(True)
                        self.shadow_actor.SetVisibility(True)
                        self.prism_actor.SetVisibility(prism_visible)
                        self.prism_base_actor.SetVisibility(base_visible)
                        self.prism_outline_actor.SetVisibility(outline_visible)
                else:
                    result["rgba"] = self._capture_rgba()
            except Exception as error:
                result["error"] = error
            finally:
                completed.set()

    def _capture_rgba(self):
        self.render_window.Render()
        self.window_to_image_filter.Modified()
        self.window_to_image_filter.Update()

        vtk_image = self.window_to_image_filter.GetOutput()
        scalars = vtk_image.GetPointData().GetScalars()
        if scalars is None or scalars.GetNumberOfComponents() != 4:
            raise RuntimeError("PyVTK n’a pas produit de tampon RGBA pour la superposition.")

        rgba = np.frombuffer(scalars, dtype=np.uint8).reshape(
            self.height, self.width, 4
        )
        return cv2.flip(rgba, 0).copy()

    def _update_camera(self, engine):
        rotation = engine.table_rotation
        translation = engine.camera_translation_m
        height_sign = engine.height_axis_sign
        camera_position_table = -rotation.T @ translation

        camera_position = camera_position_table.copy()
        camera_position[2] *= height_sign
        camera_position *= 100.0

        camera_direction = rotation.T @ np.array([0.0, 0.0, 1.0])
        camera_direction[2] *= height_sign
        camera_up = rotation.T @ np.array([0.0, -1.0, 0.0])
        camera_up[2] *= height_sign

        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(*camera_position)
        camera.SetFocalPoint(*(camera_position + camera_direction * 100.0))
        camera.SetViewUp(*camera_up)
        camera.SetClippingRange(0.01, 100000.0)

        intrinsic = engine.camera_matrix
        fy = float(intrinsic[1, 1])
        camera.SetViewAngle(
            float(2.0 * np.degrees(np.arctan(self.height / (2.0 * fy))))
        )
        cx = float(intrinsic[0, 2])
        cy = float(intrinsic[1, 2])
        camera.SetWindowCenter(
            2.0 * (cx - self.width / 2.0) / self.width,
            2.0 * (self.height / 2.0 - cy) / self.height,
        )

    def _update_actors(self, engine):
        ball = np.asarray(engine.pos, dtype=np.float64)
        radius = float(engine.radius_cm)
        self.sphere_source.SetRadius(radius)
        self.sphere_actor.SetPosition(*ball)
        material = BALL_MATERIALS.get(
            getattr(engine, "material", "rubber"),
            BALL_MATERIALS["rubber"],
        )
        sphere_property = self.sphere_actor.GetProperty()
        roughness = float(getattr(engine, "roughness", material["roughness"]))
        material_id = getattr(engine, "material", "rubber")
        if material_id in {"striped", "dotted"}:
            sphere_property.SetInterpolationToPhong()
            sphere_property.SetColor(1.0, 1.0, 1.0)
            sphere_property.SetAmbient(0.25)
            sphere_property.SetDiffuse(0.75)
            sphere_property.SetSpecular(0.3)
            sphere_property.SetSpecularPower(max(4.0, (1.0 - roughness) * 96.0))
            texture = (
                self.striped_texture
                if material_id == "striped"
                else self.dotted_texture
            )
            self.sphere_actor.SetTexture(texture)
        else:
            sphere_property.SetInterpolationToPBR()
            sphere_property.SetColor(*material["color"])
            sphere_property.SetRoughness(roughness)
            self.sphere_actor.SetTexture(None)

        light_position = np.array(
            [ball[0] - 60.0, ball[1] - 80.0, ball[2] + 180.0],
            dtype=np.float64,
        )
        self.light.SetPosition(*light_position)
        self.light.SetFocalPoint(*ball)

        shadow_x, shadow_y, shadow_height = self._shadow_surface(
            engine, light_position
        )
        shadow_distance = light_position[2] - ball[2]
        shadow_scale = (
            light_position[2] - shadow_height
        ) / shadow_distance
        self.shadow_actor.SetPosition(shadow_x, shadow_y, shadow_height + 0.01)
        self.shadow_actor.SetScale(
            radius * shadow_scale * 1.5,
            radius * shadow_scale,
            1.0,
        )
        self.shadow_actor.GetProperty().SetOpacity(
            max(0.08, min(0.35, 0.35 / shadow_scale))
        )
        self._update_prism(engine)
        if not getattr(engine, "show_prism", True):
            self.prism_actor.SetVisibility(False)
            self.prism_base_actor.SetVisibility(False)
            self.prism_outline_actor.SetVisibility(False)

    def _update_prism(self, engine):
        contour = getattr(engine, "prism_contour_cm", None)
        height_cm = float(getattr(engine, "prism_height_cm", 0.0))
        if contour is None:
            self.prism_actor.SetVisibility(False)
            self.prism_base_actor.SetVisibility(False)
            self.prism_outline_actor.SetVisibility(False)
            return

        contour = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
        if len(contour) < 3 or not np.isfinite(contour).all():
            raise ValueError("L’empreinte du prisme doit contenir au moins trois points finis.")
        if not np.isfinite(height_cm):
            raise ValueError("La hauteur du prisme doit être une valeur finie.")

        if (
            self._prism_contour_cache is None
            or self._prism_height_cache != height_cm
            or not np.array_equal(self._prism_contour_cache, contour)
        ):
            points = vtk.vtkPoints()
            polygon = vtk.vtkPolygon()
            polygon.GetPointIds().SetNumberOfIds(len(contour))
            for index, (x_cm, y_cm) in enumerate(contour):
                points.InsertNextPoint(float(x_cm), float(y_cm), 0.0)
                polygon.GetPointIds().SetId(index, index)
            polygons = vtk.vtkCellArray()
            polygons.InsertNextCell(polygon)
            self.prism_poly_data.SetPoints(points)
            self.prism_poly_data.SetPolys(polygons)
            self.prism_poly_data.Modified()

            base_points = vtk.vtkPoints()
            base_polygon = vtk.vtkPolygon()
            base_polygon.GetPointIds().SetNumberOfIds(len(contour))
            for index, (x_cm, y_cm) in enumerate(contour):
                base_points.InsertNextPoint(float(x_cm), float(y_cm), 0.05)
                base_polygon.GetPointIds().SetId(index, index)
            base_polygons = vtk.vtkCellArray()
            base_polygons.InsertNextCell(base_polygon)
            self.prism_base_poly_data.SetPoints(base_points)
            self.prism_base_poly_data.SetPolys(base_polygons)
            self.prism_base_poly_data.Modified()

            outline_points = vtk.vtkPoints()
            outline_lines = vtk.vtkCellArray()
            for x_cm, y_cm in contour:
                outline_points.InsertNextPoint(float(x_cm), float(y_cm), 0.06)
            for x_cm, y_cm in contour:
                outline_points.InsertNextPoint(
                    float(x_cm), float(y_cm), max(height_cm, 0.06)
                )
            point_count = len(contour)
            for index in range(point_count):
                next_index = (index + 1) % point_count
                bottom_line = vtk.vtkLine()
                bottom_line.GetPointIds().SetId(0, index)
                bottom_line.GetPointIds().SetId(1, next_index)
                outline_lines.InsertNextCell(bottom_line)
                if height_cm > 0.0:
                    top_line = vtk.vtkLine()
                    top_line.GetPointIds().SetId(0, point_count + index)
                    top_line.GetPointIds().SetId(1, point_count + next_index)
                    outline_lines.InsertNextCell(top_line)
                    vertical_line = vtk.vtkLine()
                    vertical_line.GetPointIds().SetId(0, index)
                    vertical_line.GetPointIds().SetId(1, point_count + index)
                    outline_lines.InsertNextCell(vertical_line)
            self.prism_outline_poly_data.SetPoints(outline_points)
            self.prism_outline_poly_data.SetLines(outline_lines)
            self.prism_outline_poly_data.Modified()

            self.prism_extrusion.SetScaleFactor(height_cm)
            self.prism_extrusion.Update()
            self._prism_contour_cache = contour.copy()
            self._prism_height_cache = height_cm

        self.prism_actor.SetVisibility(height_cm > 0.0)
        self.prism_base_actor.SetVisibility(True)
        self.prism_outline_actor.SetVisibility(True)

    @staticmethod
    def _shadow_position(engine, light_position=None, shadow_height=0.0):
        ball = np.asarray(engine.pos, dtype=np.float64)
        if light_position is None:
            light_position = np.array(
                [ball[0] - 60.0, ball[1] - 80.0, ball[2] + 180.0],
                dtype=np.float64,
            )
        shadow_distance = light_position[2] - ball[2]
        height_fraction = (ball[2] - shadow_height) / shadow_distance
        shadow_x = ball[0] + (ball[0] - light_position[0]) * (
            height_fraction
        )
        shadow_y = ball[1] + (ball[1] - light_position[1]) * (
            height_fraction
        )
        return shadow_x, shadow_y

    @staticmethod
    def _shadow_surface(
        engine,
        light_position=None,
        prism_contour_cm=None,
        prism_height_cm=None,
    ):
        ball = np.asarray(engine.pos, dtype=np.float64)
        if light_position is None:
            light_position = np.array(
                [ball[0] - 60.0, ball[1] - 80.0, ball[2] + 180.0],
                dtype=np.float64,
            )
        if prism_contour_cm is None:
            prism_contour_cm = getattr(engine, "prism_contour_cm", None)
        if prism_height_cm is None:
            prism_height_cm = getattr(engine, "prism_height_cm", 0.0)

        shadow_height = 0.0
        prism_height_cm = float(prism_height_cm)
        if (
            prism_contour_cm is not None
            and prism_height_cm > 0.0
            and ball[2] > prism_height_cm
            and light_position[2] > prism_height_cm
        ):
            contour = np.asarray(prism_contour_cm, dtype=np.float32).reshape(-1, 2)
            if len(contour) >= 3 and np.isfinite(contour).all():
                candidate_x, candidate_y = PyVTKRenderer._shadow_position(
                    engine, light_position, prism_height_cm
                )
                if cv2.pointPolygonTest(
                    contour.reshape(-1, 1, 2),
                    (float(candidate_x), float(candidate_y)),
                    False,
                ) >= 0:
                    return candidate_x, candidate_y, prism_height_cm

        shadow_x, shadow_y = PyVTKRenderer._shadow_position(
            engine, light_position
        )
        return shadow_x, shadow_y, shadow_height

    @staticmethod
    def _camera_depth_cm(point_table_cm, engine):
        point_table_m = np.asarray(point_table_cm, dtype=np.float64).copy() / 100.0
        point_table_m[2] *= engine.height_axis_sign
        point_camera_m = (
            engine.table_rotation @ point_table_m
            + engine.camera_translation_m
        )
        return float(point_camera_m[2] * 100.0)

    @staticmethod
    def _segment_intersects_prism(start, end, contour, height_cm):
        start = np.asarray(start, dtype=np.float64).reshape(3)
        end = np.asarray(end, dtype=np.float64).reshape(3)
        polygon = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
        height_cm = float(height_cm)
        if (
            len(polygon) < 3
            or not np.isfinite(start).all()
            or not np.isfinite(end).all()
            or not np.isfinite(polygon).all()
            or not np.isfinite(height_cm)
            or height_cm <= 0.0
        ):
            return False

        direction = end - start
        if abs(direction[2]) <= 1e-12:
            if not 0.0 <= start[2] <= height_cm:
                return False
            lower_t, upper_t = 0.0, 1.0
        else:
            t_at_base = -start[2] / direction[2]
            t_at_top = (height_cm - start[2]) / direction[2]
            lower_t = max(0.0, min(t_at_base, t_at_top))
            upper_t = min(1.0, max(t_at_base, t_at_top))
            if lower_t >= upper_t:
                return False

        xy_start = start[:2] + direction[:2] * lower_t
        xy_end = start[:2] + direction[:2] * upper_t
        xy_direction = xy_end - xy_start
        cuts = [0.0, 1.0]
        for edge_start, edge_end in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = edge_end - edge_start
            denominator = (
                xy_direction[0] * edge[1] - xy_direction[1] * edge[0]
            )
            if abs(denominator) <= 1e-12:
                continue
            offset = edge_start - xy_start
            segment_t = (
                offset[0] * edge[1] - offset[1] * edge[0]
            ) / denominator
            edge_t = (
                offset[0] * xy_direction[1] - offset[1] * xy_direction[0]
            ) / denominator
            if 0.0 <= segment_t <= 1.0 and 0.0 <= edge_t <= 1.0:
                cuts.append(float(segment_t))

        contour_cv = polygon.astype(np.float32).reshape(-1, 1, 2)
        for fraction in sorted(set(cuts)):
            point = xy_start + xy_direction * fraction
            if cv2.pointPolygonTest(
                contour_cv, (float(point[0]), float(point[1])), False
            ) >= 0:
                hit_t = lower_t + (upper_t - lower_t) * fraction
                if hit_t < 1.0 - 1e-6:
                    return True

        ordered_cuts = sorted(set(cuts))
        for left, right in zip(ordered_cuts, ordered_cuts[1:]):
            fraction = (left + right) * 0.5
            point = xy_start + xy_direction * fraction
            if cv2.pointPolygonTest(
                contour_cv, (float(point[0]), float(point[1])), False
            ) >= 0:
                hit_t = lower_t + (upper_t - lower_t) * fraction
                if hit_t < 1.0 - 1e-6:
                    return True
        return False

    @staticmethod
    def _camera_ray_intersects_prism(ball_table_cm, contour_cm, height_cm, engine):
        camera_position_m = -engine.table_rotation.T @ engine.camera_translation_m
        camera_position_cm = camera_position_m * 100.0
        camera_position_cm[2] *= engine.height_axis_sign
        return PyVTKRenderer._segment_intersects_prism(
            camera_position_cm,
            ball_table_cm,
            contour_cm,
            height_cm,
        )

    @staticmethod
    def composite_layers(
        frame,
        prism_rgba,
        shadow_rgba,
        ball_rgba,
        occluder_contour,
        occlude_shadow,
        occlude_ball,
    ):
        contour = np.asarray(occluder_contour, dtype=np.int32).reshape(-1, 1, 2)
        if len(contour) < 3:
            raise ValueError("Le contour d’occlusion doit contenir au moins trois points.")

        occluder_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(occluder_mask, [contour], 255)
        if prism_rgba is not None:
            overlay_bgr = cv2.cvtColor(prism_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            alpha = prism_rgba[:, :, 3:4].astype(np.float32) / 255.0
            frame[:] = (
                overlay_bgr.astype(np.float32) * alpha
                + frame.astype(np.float32) * (1.0 - alpha)
            ).astype(np.uint8)
        for rgba, should_occlude in (
            (shadow_rgba, occlude_shadow),
            (ball_rgba, occlude_ball),
        ):
            overlay_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
            if should_occlude:
                alpha[occluder_mask > 0] = 0.0
            frame[:] = (
                overlay_bgr.astype(np.float32) * alpha
                + frame.astype(np.float32) * (1.0 - alpha)
            ).astype(np.uint8)
        return frame

    def render_frame(
        self,
        frame,
        engine,
        occluder_contour=None,
        occluder_depth_cm=None,
        prism_contour_cm=None,
        prism_height_cm=None,
    ):
        if not engine.table_mode:
            raise ValueError("PyVTKRenderer nécessite une pose calibrée de la table.")
        if (
            engine.camera_matrix is None
            or engine.table_rotation is None
            or engine.camera_translation_m is None
        ):
            raise ValueError("La pose ArUco et la matrice de caméra sont nécessaires au rendu.")
        if not self._thread.is_alive():
            raise RuntimeError("Le fil de rendu PyVTK n’est plus actif.")

        height, width = frame.shape[:2]
        occlude_ball = False
        occlude_shadow = False
        occluder = None
        if (
            engine.active
            and occluder_contour is not None
            and occluder_depth_cm is not None
        ):
            occluder_depth = float(occluder_depth_cm)
            if np.isfinite(occluder_depth) and occluder_depth > 0.0:
                occluder = np.asarray(occluder_contour, dtype=np.int32).reshape(-1, 1, 2)
                if len(occluder) < 3:
                    raise ValueError("Le contour de l’objet doit contenir au moins trois points.")
                ball_table_cm = np.asarray(engine.pos, dtype=np.float64).copy()
                ball_depth = self._camera_depth_cm(ball_table_cm, engine)
                occlude_ball = ball_depth > occluder_depth
                if (
                    prism_contour_cm is not None
                    and prism_height_cm is not None
                    and float(prism_height_cm) > 0.0
                ):
                    occlude_ball = occlude_ball or self._camera_ray_intersects_prism(
                        ball_table_cm,
                        prism_contour_cm,
                        prism_height_cm,
                        engine,
                    )
                shadow_x, shadow_y, shadow_height = self._shadow_surface(
                    engine,
                    prism_contour_cm=prism_contour_cm,
                    prism_height_cm=prism_height_cm,
                )
                shadow_depth = self._camera_depth_cm(
                    [shadow_x, shadow_y, shadow_height], engine
                )
                occlude_shadow = shadow_depth > occluder_depth
                if not occlude_ball and not occlude_shadow:
                    occluder = None

        material_id = getattr(engine, "material", "rubber")
        material = BALL_MATERIALS.get(material_id, BALL_MATERIALS["rubber"])
        snapshot = SimpleNamespace(
            active=bool(engine.active),
            material=material_id,
            roughness=float(getattr(engine, "roughness", material["roughness"])),
            show_prism=bool(getattr(engine, "show_prism", True)),
            table_mode=True,
            pos=np.asarray(engine.pos, dtype=np.float64).copy(),
            radius_cm=float(engine.radius_cm),
            table_rotation=np.asarray(engine.table_rotation, dtype=np.float64).copy(),
            camera_translation_m=np.asarray(
                engine.camera_translation_m, dtype=np.float64
            ).copy(),
            camera_matrix=np.asarray(engine.camera_matrix, dtype=np.float64).copy(),
            height_axis_sign=float(engine.height_axis_sign),
            prism_contour_cm=(
                np.asarray(prism_contour_cm, dtype=np.float64).reshape(-1, 2).copy()
                if prism_contour_cm is not None
                else None
            ),
            prism_height_cm=(
                float(prism_height_cm) if prism_height_cm is not None else 0.0
            ),
        )

        result = {}
        completed = threading.Event()
        self._requests.put(
            (
                width,
                height,
                snapshot,
                occlude_ball,
                occlude_shadow,
                result,
                completed,
            )
        )
        if not completed.wait(timeout=30.0):
            raise TimeoutError("PyVTK n’a pas terminé le rendu dans le délai prévu.")
        if "error" in result:
            raise RuntimeError("Le rendu de la balle avec PyVTK a échoué.") from result["error"]

        if occluder is not None:
            self.composite_layers(
                frame,
                result.get("prism_rgba"),
                result["shadow_rgba"],
                result["ball_rgba"],
                occluder,
                occlude_shadow,
                occlude_ball,
            )
        else:
            rgba = result["rgba"]
            overlay_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
            frame[:] = (
                overlay_bgr.astype(np.float32) * alpha
                + frame.astype(np.float32) * (1.0 - alpha)
            ).astype(np.uint8)
        return frame

    def close(self):
        if self._thread.is_alive():
            self._requests.put(None)
            self._thread.join(timeout=5.0)

    def close(self):
        if self._thread.is_alive():
            self._requests.put(None)
            self._thread.join(timeout=5.0)
