import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

file_name = "data.csv"

# Create CSV if not exists
if not os.path.exists(file_name):
    with open(file_name, mode='w', newline='') as f:
        writer = csv.writer(f)
        header = ["label"]
        for i in range(21):
            header.append(f"x{i}")
        for i in range(21):
            header.append(f"y{i}")
        writer.writerow(header)

label = input("Enter label (0–5): ")

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            row = [label]

            for lm in handLms.landmark:
                row.append(lm.x)
            for lm in handLms.landmark:
                row.append(lm.y)

            with open(file_name, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)

            cv2.putText(img, f"Collecting: {label}", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)

    cv2.imshow("Data Collection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()