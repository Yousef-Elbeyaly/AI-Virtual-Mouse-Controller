import cv2
import numpy as np
import HandTrackingModuleFinal as htm
import time
import pyautogui
import tensorflow as tf
import autopy
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0
wCam, hCam = 640, 480
frameR = 100
smoothening = 5.5

pTime = 0
plocX,  plocY = 0, 0
clocX, clocY = 0, 0

detector = htm.HandDetector(maxHands = 1)
wScr, hScr = autopy.screen.size()
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

model = tf.keras.models.load_model('models/hand_gesture_model.h5')
categories = ['Left_Click', 'Move', 'Right_Click']

counter = 0
model_decision = "Move"
while True:
    #Find Hand Landmarks
    success, img = cap.read()
    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img)

    # #Get the tip info
    if len(lmList) != 0:
        x1, y1 = lmList[8][1:]
        x2, y2 = lmList[12][1:]

        offset = 15
        counter += 1
        if counter % 10 == 0:
            try:
                x, y, w, h = bbox
                y_start = max(0, y - offset)
                y_end = min(hCam, y + h + offset)
                x_start = max(0, x - offset)
                x_end = min(wCam, x + w + offset)
                imgCrop = img[y_start:y_end, x_start:x_end]

                if imgCrop.size != 0:
                    imgResize = cv2.resize(imgCrop, (128, 128))
                    imgNormalized = imgResize / 255.0
                    imgInput = np.expand_dims(imgNormalized, axis = 0)

                    prediction = model.predict(imgInput, verbose=0)
                    index = np.argmax(prediction)
                    model_decision = categories[index]
                else:
                    model_decision = "None"
            except Exception as e:
                print(f"Error in Cropping: {e}")
                model_decision = "None"

            #Check if fingers up
        fingers = detector.fingersUp()
        cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR),
                      (255, 0, 255), 2)
        color = (0, 255, 0) if model_decision == 'Move' else (0, 0, 255)
        cv2.putText(img, f'Status: {model_decision}', (20, 90),
                    cv2.FONT_HERSHEY_PLAIN, 1, color, 2)
        if fingers[1] == 1 and fingers[2] == 0:
            model_decision = 'Move'

        elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0:
            if model_decision in ['Left_Click', 'Move']:
                model_decision = 'Left_Click'

        elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
            if model_decision in ['Right_Click', 'Move']:
                model_decision = 'Right_Click'

        #Check if only index finger is up
        if model_decision == 'Move' and fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0:
            #Convert coordinates
            x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))
            y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))

            #Smoothen Values
            clocX = plocX + (x3 - plocX) / smoothening
            clocY = plocY + (y3 - plocY) / smoothening
            #Move Mouse
            autopy.mouse.move(wScr - clocX, clocY)
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            plocX, plocY = clocX, clocY
        #Chech if both fingers are up
        elif model_decision == "Left_Click" and fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0:
            #Find the distance
            length, img, lineInfo = detector.findDistance(8, 12, img)
            #Click mouse
            if length < 40:
                cv2.circle(img, (lineInfo[4], lineInfo[5]),
                           10, (0, 255, 0), cv2.FILLED)
                if model_decision == 'Left_Click':
                    pyautogui.click()
                    time.sleep(0.15)
        elif model_decision == "Right_Click" and  fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
            cv2.circle(img, (lmList[8][1], lmList[8][2]), 15, (255, 0, 255), cv2.FILLED)

            # Find the distance
            length, img, lineInfo = detector.findDistance(12, 16, img)
            # Click mouse
            if length < 40:
                cv2.circle(img, (lineInfo[4], lineInfo[5]),
                           15, (0, 0, 255), cv2.FILLED)
                if model_decision == 'Right_Click':
                    pyautogui.rightClick()
                    time.sleep(0.25)
                    pass

    #Frame rate
    cTime = time.time()
    fps = 1/(cTime - pTime)
    pTime = cTime
    cv2.putText(img, str(int(fps)), (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)

    #Display
    cv2.imshow("Image", img)
    cv2.waitKey(1)