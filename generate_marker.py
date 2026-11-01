import cv2

# Cargar el diccionario exacto que busca el script
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Generar el marcador con ID 0, de 400x400 píxeles con borde blanco
marker_img = cv2.aruco.generateImageMarker(aruco_dict, id=0, sidePixels=400, borderBits=1)

# Guardar la imagen
cv2.imwrite("marker_id0.png", marker_img)
print("Marcador guardado como 'marker_id0.png'. Ábrelo y muéstralo a la cámara.")