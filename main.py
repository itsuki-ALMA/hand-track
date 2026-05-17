import cv2

from camera.webcam import Webcam
from tracking.hand_tracker import HandTracker

webcam = Webcam()
tracker = HandTracker()

while True:

    frame = webcam.read()

    if frame is None:
        break

    frame, landmarks = tracker.process(frame)

    cv2.imshow("Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

webcam.release()
cv2.destroyAllWindows()