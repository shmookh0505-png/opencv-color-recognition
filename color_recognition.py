import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # الأحمر
    lower_red1 = np.array([0,120,70])
    upper_red1 = np.array([10,255,255])

    lower_red2 = np.array([170,120,70])
    upper_red2 = np.array([180,255,255])

    red_mask = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)

    # الأخضر
    lower_green = np.array([36,50,70])
    upper_green = np.array([89,255,255])

    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # الأزرق
    lower_blue = np.array([90,50,70])
    upper_blue = np.array([128,255,255])

    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    colors = [
        (red_mask, "Red", (0,0,255)),
        (green_mask, "Green", (0,255,0)),
        (blue_mask, "Blue", (255,0,0))
    ]

    for mask, name, color in colors:
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) > 500:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                cv2.putText(frame, name, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, color, 2)

    cv2.imshow("Color Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()