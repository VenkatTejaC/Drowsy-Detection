import cv2
import os

label = "awake"   # change to "drowsy"
save_path = f"dataset/val/{label}"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0


while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Collecting Data", frame)

    key = cv2.waitKey(1)
    if key == ord('s'):
        cv2.imwrite(f"{save_path}/{count}.jpg", frame)
        print("Saved", count)
        count += 1
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()