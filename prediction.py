import cv2
import numpy as np
import json
from cvzone.HandTrackingModule import HandDetector
import tensorflow as tf


model = tf.keras.models.load_model("sign_language_model.keras", compile=False)

with open("real_labels.json", "r") as f:
    labels = json.load(f)



cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

offset = 30
DATA_IMAGE_SIZE = 500
MODEL_INPUT_SIZE = 128

while True:
    success, img = cap.read()
    if not success:
        continue

    hands, img = detector.findHands(img)


    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgHeight, imgWidth, _ = img.shape

        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(imgWidth, x + w + offset)
        y2 = min(imgHeight, y + h + offset)

        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size != 0:
            imageResize = cv2.resize(imgCrop, (500, 500))

            imageWhite = np.ones((500, 500, 3), np.uint8) * 255
            imageWhite[:, :] = imageResize

            cv2.imshow("ImageWhite", imageWhite)

            imgInput = cv2.resize(imageWhite, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE))

            imgInput = imgInput.astype("float32")
            imgInput = np.expand_dims(imgInput, axis=0)


            prediction = model.predict(imgInput, verbose=0)

            index = np.argmax(prediction)
            confidence = prediction[0][index]


            letter = labels[index]

            text = f"{letter} {confidence * 100:.1f}%"

            cv2.putText(img, text, (x1, y1 - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 0), 3)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)

    cv2.imshow("Sign Language", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()