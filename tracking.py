import cv2
import numpy as np

cap = cv2.VideoCapture(0)

# Color ranges in HSV
colors = {
    "Red": ([0, 120, 70], [10, 255, 255]),
    "Green": ([36, 50, 70], [89, 255, 255]),
    "Blue": ([90, 50, 70], [128, 255, 255]),
    "Yellow": ([20, 100, 100], [30, 255, 255]),
 
}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    detected_color = "None"

    for color_name, (lower, upper) in colors.items():
        lower = np.array(lower)
        upper = np.array(upper)

        mask = cv2.inRange(hsv, lower, upper)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)

            if cv2.contourArea(largest) > 1000:  # small noise ignore
                x, y, w, h = cv2.boundingRect(largest)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, f"Color: {color_name}",
                            (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0,255,0), 2)

                detected_color = color_name
                break  # only ONE object track kare

    cv2.imshow("Object Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
