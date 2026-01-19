from ultralytics import YOLO
import cv2
import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

sock.connect(("192.168.50.57", 5005))


# Ladda YOLOv8 nano med tracking (fungerar med default tracker)
model = YOLO("yolov8n.pt")  

cap = cv2.VideoCapture(0)

imgsz = (416, 416)
frame_width = 416

max_rotation = 90 #degrees

while True: 
    ret, frame = cap.read()
    if not ret:
        break

    cropped_frame = frame[
        (frame.shape[0] - imgsz[1]) // 2 : (frame.shape[0] + imgsz[1]) // 2,
        (frame.shape[1] - imgsz[0]) // 2 : (frame.shape[1] + imgsz[0]) // 2,
    ]

    frame = cropped_frame

    # Kör YOLO med tracking
    results = model.track(frame, persist=True, imgsz=imgsz, max_det=1, int8=True, tracker="bytetrack.yaml")  # persist=True håller ID på objekt

    for result in results:  # results innehåller alla rutor
        boxes = result.boxes.xyxy  # [x1, y1, x2, y2]
        for box in boxes:
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)  # centrum X
            cy = int((y1 + y2) / 2)  # centrum Y
            print(f"Centrum X: ({cx})")

            # Rita rutan + centrum
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)
            cv2.line(frame, (frame.shape[1]//3, 0), (frame.shape[1]//3, frame.shape[0]), (255,0,0), 2)

            mid_x = frame.shape[1] // 2

            cx_relative = (cx / frame_width) * 100

            servo_angle = (cx_relative / 100) * max_rotation

            if servo_angle > max_rotation:
                servo_angle = max_rotation
            
            servo_angle = max_rotation - servo_angle

            print(f"Servo angle: {servo_angle:.2f}")
            sock.sendall(f"{servo_angle:.2f}".encode())

    cv2.imshow("Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
sock.close()

