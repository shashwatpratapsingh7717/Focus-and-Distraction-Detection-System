import cv2
import mediapipe as mp
import time

mp_face = mp.solutions.face_mesh

LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]

cap = cv2.VideoCapture(0)

distract_start = None
FOCUS_THRESHOLD = 2  # seconds


with mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True) as face:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face.process(rgb)

        status = "No Face"

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0]

            # Eye centers
            left_x = (lm.landmark[33].x + lm.landmark[133].x) / 2 * w
            right_x = (lm.landmark[362].x + lm.landmark[263].x) / 2 * w
            eye_center = (left_x + right_x) / 2

            if eye_center < w * 0.40:
                gaze = "LEFT"
            elif eye_center > w * 0.60:
                gaze = "RIGHT"
            else:
                gaze = "CENTER"

            # Focus logic
            if gaze == "CENTER":
                status = "FOCUSED"
                distract_start = None
            else:
                if distract_start is None:
                    distract_start = time.time()
                elif time.time() - distract_start >= FOCUS_THRESHOLD:
                    status = "DISTRACTED"

        # Display
        cv2.putText(frame, status, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 3)

        cv2.imshow("Focus Detector", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
