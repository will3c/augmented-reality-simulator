import cv2

# Load the exact dictionary expected by the script.
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Generate marker ID 0 at 400 by 400 pixels with a white border.
marker_img = cv2.aruco.generateImageMarker(aruco_dict, id=0, sidePixels=400, borderBits=1)

# Save the image.
cv2.imwrite("marker_id0.png", marker_img)
print("Marqueur enregistré sous 'marker_id0.png'. Ouvrez-le et montrez-le à la caméra.")