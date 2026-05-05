import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ===== MODEL =====
base_options = python.BaseOptions(
    model_asset_path="C:/Users/Mercy Rachel/Desktop/AirDrawingProject/hand_landmarker.task"
)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
landmarker = vision.HandLandmarker.create_from_options(options)

# ===== CAMERA =====
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

cv2.namedWindow("Air Drawing", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Air Drawing", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# ===== DRAW SETTINGS =====
objects = []
current_object = []

prev_x, prev_y = 0, 0
smooth = 0.10         # less smoothing → less delay
DRAW_THICKNESS = 4       # thin line

drawing = False
moving = False

prev_move_x, prev_move_y = 0, 0

# allow small detection loss without breaking line
lost_frames = 0
MAX_LOST = 5

# ===== FULL HAND SKELETON =====
connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)  # palm base
]

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if result.hand_landmarks:
        lost_frames = 0  # reset loss

        for hand_landmarks in result.hand_landmarks:
            h, w, _ = frame.shape

            # ===== DRAW FULL SKELETON =====
            pts = []
            for lm in hand_landmarks:
                cx = int(lm.x * w)
                cy = int(lm.y * h)
                pts.append((cx, cy))

            # draw connections (lines)
            for c in connections:
                cv2.line(frame, pts[c[0]], pts[c[1]], (0, 255, 0), 2)

            # draw joints (dots)
            for p in pts:
                cv2.circle(frame, p, 3, (0, 255, 0), -1)

            # ===== FINGER STATES =====
            index_tip = hand_landmarks[8]
            index_pip = hand_landmarks[6]

            middle_tip = hand_landmarks[12]
            middle_pip = hand_landmarks[10]

            ring_tip = hand_landmarks[16]
            ring_pip = hand_landmarks[14]

            pinky_tip = hand_landmarks[20]
            pinky_pip = hand_landmarks[18]

            index_up = index_tip.y < index_pip.y - 0.02
            middle_up = middle_tip.y < middle_pip.y - 0.02
            ring_up = ring_tip.y < ring_pip.y - 0.02
            pinky_up = pinky_tip.y < pinky_pip.y - 0.02

            # ===== INDEX POSITION =====
            x = int(index_tip.x * w)
            y = int(index_tip.y * h)

            # smoothing
            x = int(prev_x * smooth + x * (1 - smooth))
            y = int(prev_y * smooth + y * (1 - smooth))

            # distance check (avoid sudden jumps)
            dist = abs(x - prev_x) + abs(y - prev_y)

            prev_x, prev_y = x, y

            # ===== MOVE (✌️) =====
            if index_up and middle_up and not ring_up and not pinky_up and objects:
                moving = True
                drawing = False

                if current_object:
                    objects.append(current_object)
                    current_object = []

                dx = x - prev_move_x
                dy = y - prev_move_y

                for i in range(len(objects[-1])):
                    px, py = objects[-1][i]
                    objects[-1][i] = (px + dx, py + dy)

                prev_move_x, prev_move_y = x, y

            # ===== DRAW (☝️) =====
            elif index_up and not middle_up and not ring_up and not pinky_up:
                drawing = True
                moving = False

                if dist < 60:  # prevent broken lines
                    current_object.append((x, y))

            # ===== CLEAR (🖐️) =====
            elif index_up and middle_up and ring_up and pinky_up:
                objects = []
                current_object = []
                drawing = False
                moving = False

            # ===== STOP (✊) =====
            else:
                if drawing and current_object:
                    objects.append(current_object)
                    current_object = []
                drawing = False
                moving = False
                prev_move_x, prev_move_y = x, y

            # fingertip highlight
            cv2.circle(frame, (x, y), 8, (0, 255, 255), -1)

    else:
        # handle small tracking loss
        lost_frames += 1
        if lost_frames > MAX_LOST:
            if drawing and current_object:
                objects.append(current_object)
                current_object = []
            drawing = False

    # ===== DRAW LINES =====
    for obj in objects:
        for i in range(1, len(obj)):
            cv2.line(frame, obj[i-1], obj[i], (0, 255, 255), DRAW_THICKNESS)

    for i in range(1, len(current_object)):
        cv2.line(frame, current_object[i-1], current_object[i], (0, 255, 255), DRAW_THICKNESS)

    cv2.imshow("Air Drawing", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()