import cv2
import mediapipe as mp

mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]

with mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True) as face:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face.process(rgb)

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0]

            # Get eye positions
            left_x = (lm.landmark[33].x + lm.landmark[133].x) / 2 * w
            right_x = (lm.landmark[362].x + lm.landmark[263].x) / 2 * w

            # Average center for both eyes
            eye_center = (left_x + right_x) / 2

            # Simple gaze rule
            if eye_center < w * 0.40:
                status = "Looking LEFT"
            elif eye_center > w * 0.60:
                status = "Looking RIGHT"
            else:
                status = "Looking CENTER"

            cv2.putText(frame, status, (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

        cv2.imshow("Eye Focus", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
