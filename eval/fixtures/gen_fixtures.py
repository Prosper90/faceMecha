import cv2, numpy as np
from pathlib import Path
root = Path(__file__).resolve().parent
# no face
img = np.full((640, 640, 3), 200, dtype=np.uint8)
cv2.putText(img, 'no face', (180, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (50, 50, 50), 3)
cv2.imwrite(str(root / 'no_face.png'), img)
# blurred
lena = cv2.imread(str(root / 'lena.jpg'))
blur = cv2.GaussianBlur(lena, (51, 51), 20)
cv2.imwrite(str(root / 'blurred.png'), blur)
# glasses - draw dark frames over eye region roughly
g = lena.copy()
cv2.rectangle(g, (150, 200), (360, 250), (20, 20, 20), -1)
cv2.rectangle(g, (160, 205), (230, 245), (180, 180, 180), 2)
cv2.rectangle(g, (280, 205), (350, 245), (180, 180, 180), 2)
cv2.line(g, (230, 225), (280, 225), (20, 20, 20), 3)
cv2.imwrite(str(root / 'glasses.png'), g)
print('ok')
