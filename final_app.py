import cv2
import mediapipe as mp
import time
import winsound
from deepface import DeepFace

mp_face = mp.solutions.face_mesh

cap = cv2.VideoCapture(0)

distract_start = None
FOCUS_THRESHOLD = 2
distraction_count = 0

with mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True) as face:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        cv2.putText(frame, time.strftime("%d-%m-%Y  %H:%M:%S"), (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face.process(rgb)

        status = "No Face"
        emotion = "Detecting..."

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0]

            left_x = (lm.landmark[33].x + lm.landmark[133].x) / 2 * w
            right_x = (lm.landmark[362].x + lm.landmark[263].x) / 2 * w
            eye_center = (left_x + right_x) / 2

            if eye_center < w * 0.40:
                gaze = "LEFT"
            elif eye_center > w * 0.60:
                gaze = "RIGHT"
            else:
                gaze = "CENTER"

            if gaze == "CENTER":
                status = "FOCUSED"
                distract_start = None
            else:
                if distract_start is None:
                    distract_start = time.time()
                elif time.time() - distract_start >= FOCUS_THRESHOLD:
                    status = "DISTRACTED"
                    winsound.Beep(1000, 300)
                    distraction_count += 1
                    distract_start = None

            try:
                analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                emotion = analysis[0]['dominant_emotion']
            except:
                pass

        cv2.putText(frame, f"Status: {status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Distractions: {distraction_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.putText(frame, f"Emotion: {emotion}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("AI Student Focus & Emotion Monitor", frame)


        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
