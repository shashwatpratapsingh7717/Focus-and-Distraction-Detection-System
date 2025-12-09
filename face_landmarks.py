import cv2
import mediapipe as mp

mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True) as face:
    while True:
        ret, frame = cap.read()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face.process(rgb)

        if result.multi_face_landmarks:
            for lm in result.multi_face_landmarks:
                mp_draw.draw_landmarks(
                    frame, lm, mp_face.FACEMESH_TESSELATION
                )

        cv2.imshow("Live Face Mesh", frame)

        if cv2.waitKey(1) & 0xFF == 27:   # ESC key
            break

cap.release()
cv2.destroyAllWindows()
