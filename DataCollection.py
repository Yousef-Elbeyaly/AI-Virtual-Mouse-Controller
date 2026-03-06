import cv2
import HandTrackingModuleFinal as htm
import os
import time

wCam, hCam = 640, 480
detector = htm.HandDetector(maxHands = 1)
cap = cv2.VideoCapture(0)

folder = "Right_Click"
data_path = "data"
path = os.path.join(data_path, folder)
if not os.path.exists(path): os.makedirs(path, exist_ok=True)

counter = 0
while True:
    success, img = cap.read()
    if not success:
        continue

    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img)

    cv2.imshow("Main Image", img)
    key = cv2.waitKey(1)

    if len(lmList) != 0:
        x, y, w, h = bbox

        offset = 15
        imgCrop = img[max(0, y - offset) : min(hCam, y + h + offset),
                      max(0, x - offset) : min(wCam, x + w + offset)]

        if imgCrop.size != 0:
            cv2.imshow("Hand Crop", imgCrop)



        if key == ord('s') and len(lmList) != 0:
            counter += 1
            cv2.imwrite(f'{path}/Image_{time.time()}.jpg', imgCrop)
            print(f'Saved {counter} images in folder: {path}')

        if key == ord('q') or counter >= 200:
            break

cap.release()
cv2.destroyAllWindows()