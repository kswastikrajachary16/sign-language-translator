import cv2
import mediapipe as mp
import pickle
import numpy as np

# Load model
with open("alpha_model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            data = []

            # Collect x values
            for lm in handLms.landmark:
                data.append(lm.x)

            # Collect y values
            for lm in handLms.landmark:
                data.append(lm.y)

            data = np.array(data).reshape(1, -1)

            prediction = model.predict(data)[0]

            # Display result
            cv2.putText(img, f"Letter: {prediction}", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                        (0, 255, 0), 3)

    cv2.imshow("Simple Alphabet Prediction", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
