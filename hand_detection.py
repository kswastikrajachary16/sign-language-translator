import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

tip_ids = [4, 8, 12, 16, 20]

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    # Flip for natural view
    img = cv2.flip(img, 1)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks and results.multi_handedness:
        for handLms, handType in zip(results.multi_hand_landmarks, results.multi_handedness):

            lm_list = []
            h, w, c = img.shape

            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            fingers = []

            label = handType.classification[0].label

            # 🔥 Detect Palm or Back
            if lm_list[5][2] < lm_list[17][2]:
                palm_facing = True
            else:
                palm_facing = False

            # 🔥 Smart Thumb Logic (orientation-aware)
            if label == "Right":
                if palm_facing:
                    fingers.append(1 if lm_list[4][1] > lm_list[2][1] + 10 else 0)
                else:
                    fingers.append(1 if lm_list[4][1] < lm_list[2][1] - 10 else 0)
            else:  # Left hand
                if palm_facing:
                    fingers.append(1 if lm_list[4][1] < lm_list[2][1] - 10 else 0)
                else:
                    fingers.append(1 if lm_list[4][1] > lm_list[2][1] + 10 else 0)

            # Other fingers
            for i in range(1, 5):
                if lm_list[tip_ids[i]][2] < lm_list[tip_ids[i] - 2][2]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            total_fingers = fingers.count(1)

            # Display
            cv2.putText(img, f"{label}: {total_fingers}",
                        (50, 100 if label == "Right" else 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                        (0, 255, 0), 3)

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Finger Counter AI", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()