from ultralytics import YOLO
import pyttsx3
import cv2


model = YOLO(r"C:\Users\91964\OneDrive\Desktop\sing_language\best.pt")


engine = pyttsx3.init()


cap = cv2.VideoCapture(0)


last_spoken = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    
    results = model(frame)


    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            
            if label != last_spoken:
                print(f"Detected: {label}")
                engine.say(label)
                engine.runAndWait()
                last_spoken = label

            
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
            cv2.putText(frame, label, (xyxy[0], xyxy[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("YOLO Live Detection with Voice", frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
