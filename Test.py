import cv2
import numpy as np
import tensorflow as tf
from cvzone.HandTrackingModule import HandDetector

# 1. تحميل الموديل من فولدر models
model = tf.keras.models.load_model('models/hand_gesture_model.h5')
# الترتيب الأبجدي للفولدرات (تأكد إنه نفس ترتيب فولدراتك)
categories = ['Left_Click', 'Move', 'Right_Click']

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
offset = 20
imgSize = 224

print("بدء التشغيل... اضغط 'q' للخروج")

while True:
    success, img = cap.read()
    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        try:
            # قص ومعالجة الصورة بنفس طريقة التدريب
            imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]
            imgResize = cv2.resize(imgCrop, (imgSize, imgSize))
            imgNormalized = imgResize / 255.0
            imgInput = np.expand_dims(imgNormalized, axis=0)

            # التوقع
            prediction = model.predict(imgInput, verbose=0)
            index = np.argmax(prediction)
            prob = np.max(prediction)  # نسبة الثقة

            final_move = categories[index]

            # عرض النتيجة على الشاشة
            color = (0, 255, 0) if prob > 0.8 else (0, 0, 255)
            cv2.rectangle(imgOutput, (x - offset, y - offset - 50),
                          (x - offset + 200, y - offset), color, cv2.FILLED)
            cv2.putText(imgOutput, f'{final_move} {int(prob * 100)}%', (x - offset + 5, y - offset - 10),
                        cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 2)
            cv2.rectangle(imgOutput, (x - offset, y - offset), (x + w + offset, y + h + offset), color, 4)

        except Exception as e:
            pass

    cv2.imshow("AI Virtual Mouse - Test Mode", imgOutput)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()