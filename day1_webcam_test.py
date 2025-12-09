import cv2

def main():
    cap = cv2.VideoCapture(0)   # Open webcam (0 = default camera)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to grab frame.")
            break

        cv2.imshow("Day 1 - Webcam Feed", frame)

        # Quit using q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
