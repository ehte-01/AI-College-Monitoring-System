import cv2
import time

def main():
    cam_index = 0   # Start with 0, if not working try 1 or 2
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"Cannot open camera index {cam_index}. Try other indices (0,1,2).")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame not received. Check camera.")
            break

        frame = cv2.resize(frame, (960, 540))
        cv2.imshow("iPhone Iriun Feed", frame)

        if cv2.waitKey(1) & 0xFF == 27:   # ESC key
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
