from ultralytics import YOLO
import cv2

# -----------------------
# Load YOLO Model
# -----------------------
model = YOLO("yolov8m.pt")

# -----------------------
# Open Webcam
# -----------------------
cap = cv2.VideoCapture(0)

while True:

    # Read frame
    ret, frame = cap.read()

    if not ret:
        break

    # -----------------------
    # Run YOLO Detection
    # -----------------------
    results = model(frame)

    # -----------------------
    # Process Results
    # -----------------------
    for result in results:

        for box in result.boxes:

            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Confidence score
            confidence = float(box.conf[0])

            # Ignore weak detections
            if confidence < 0.5:
                continue

            # Class ID
            class_id = int(box.cls[0])

            # Class name
            class_name = model.names[class_id]

            # Create label
            label = f"{class_name} {confidence:.2f}"

            print(label)

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw text
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # -----------------------
    # Show Webcam
    # -----------------------
    cv2.imshow("YOLO Real-Time Detection", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------
# Cleanup
# -----------------------
cap.release()
cv2.destroyAllWindows()