import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import time

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

offset = 30
imageSize = 500
counter = 0

folder = "Letters/Sh"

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

        imageCrop = img[y1:y2, x1:x2]

        if imageCrop.size != 0:
            imageResize = cv2.resize(imageCrop, (imageSize, imageSize))
            imageWhite = np.ones((imageSize, imageSize, 3), np.uint8) * 255
            imageWhite[:, :] = imageResize

            cv2.imshow("ImageCrop", imageCrop)
            cv2.imshow("ImageWhite", imageWhite)


    cv2.imshow("Sign Language Detector", img)
    key = cv2.waitKey(1)
    if key == ord("s"):
        counter += 1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg', imageWhite)
        print(counter)