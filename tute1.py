from ultralytics import YOLO
import cv2


model = YOLO("yolov8n.pt")


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    
    results = model(frame)

    person_detected = False
    phone_detected = False

    for result in results:
        boxes = result.boxes

        for box in boxes:
            cls = int(box.cls[0])

            
            class_name = model.names[cls]

            if class_name == "person":
                person_detected = True

            if class_name == "cell phone":
                phone_detected = True

   
    if person_detected and phone_detected:
        cv2.putText(
            frame,
            "WARNING: Phone Usage Detected!",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    
    annotated_frame = results[0].plot()


    if person_detected and phone_detected:
        cv2.putText(
            annotated_frame,
            "WARNING: Phone band kar!",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    cv2.imshow("Phone Detector", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()