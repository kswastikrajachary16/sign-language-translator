import cv2
import mediapipe as mp
import pickle
import numpy as np
from gtts import gTTS
from playsound import playsound
import os
import tkinter as tk
from PIL import Image, ImageTk
import threading
import time
from queue import Queue

# ================= VOICE QUEUE =================
voice_queue = Queue()

def voice_worker():
    while True:
        text = voice_queue.get()

        if text is None:
            break

        filename = f"voice_{int(time.time()*1000)}.mp3"

        try:
            tts = gTTS(text=str(text), lang='en')
            tts.save(filename)
            playsound(filename)
            os.remove(filename)
        except:
            pass

        voice_queue.task_done()

threading.Thread(target=voice_worker, daemon=True).start()

def speak(text):
    voice_queue.put(text)

# ================= MODEL =================
with open("alpha_model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

# ================= VARIABLES =================
running = False
prev = ""
word = ""
sentence = ""
hand_present = False

# ================= FRAME UPDATE =================
def update_frame():
    global prev, running, word, sentence, hand_present

    if not running:
        return

    success, img = cap.read()
    if not success:
        return

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        hand_present = True

        for handLms in results.multi_hand_landmarks:

            data = []

            for lm in handLms.landmark:
                data.append(lm.x)
            for lm in handLms.landmark:
                data.append(lm.y)

            data = np.array(data).reshape(1, -1)

            prediction = model.predict(data)[0]

            prob = model.predict_proba(data)[0]
            confidence = max(prob)

            result_var.set(f"{prediction} ({confidence:.2f})")

            if prediction != prev:
                word += prediction
                word_var.set(word)
                prev = prediction

    else:
        # 🔥 Hand removed → finalize word
        if hand_present and word != "":
            sentence += word + " "
            sentence_var.set(sentence)
            word = ""

        hand_present = False

    # UI update
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img = img.resize((500, 350))
    imgtk = ImageTk.PhotoImage(image=img)

    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    video_label.after(30, update_frame)

# ================= CONTROLS =================
def start():
    global running
    running = True
    status_var.set("Running")
    status_label.config(fg="green")
    update_frame()

def stop():
    global running
    running = False
    status_var.set("Stopped")
    status_label.config(fg="red")

def reset():
    global word, prev, sentence
    word = ""
    sentence = ""
    prev = ""

    word_var.set("")
    sentence_var.set("")
    result_var.set("-")

def speak_sentence():
    global sentence

    if sentence.strip():
        text = sentence.lower()

        corrections = {
            "helo": "hello",
            "wrld": "world"
        }

        words = text.split()
        corrected = [corrections.get(w, w) for w in words]

        final_text = " ".join(corrected)

        speak(final_text)

# ================= UI =================
root = tk.Tk()
root.title("AI Sign Language Translator")
root.geometry("900x700")
root.configure(bg="#0f172a")

# Title
tk.Label(root, text="AI SIGN LANGUAGE TRANSLATOR",
         font=("Arial", 26, "bold"),
         fg="#38bdf8", bg="#0f172a").pack(pady=10)

# Status
status_var = tk.StringVar()
status_var.set("Stopped")

status_label = tk.Label(root, textvariable=status_var,
                        font=("Arial", 12),
                        fg="red", bg="#0f172a")
status_label.pack()

# Camera
frame = tk.Frame(root, bg="#1e293b")
frame.pack(pady=15)

video_label = tk.Label(frame)
video_label.pack()

# Prediction
result_var = tk.StringVar()
result_var.set("-")

tk.Label(root, textvariable=result_var,
         font=("Arial", 40, "bold"),
         fg="#22c55e", bg="#0f172a").pack(pady=10)

# Word
word_var = tk.StringVar()
word_var.set("")

tk.Label(root, textvariable=word_var,
         font=("Arial", 22),
         fg="white", bg="#0f172a").pack(pady=5)

# Sentence
sentence_var = tk.StringVar()
sentence_var.set("")

tk.Label(root, textvariable=sentence_var,
         font=("Arial", 18),
         fg="#94a3b8", bg="#0f172a").pack(pady=5)

# Buttons
btn_frame = tk.Frame(root, bg="#0f172a")
btn_frame.pack(pady=15)

tk.Button(btn_frame, text="▶ START", width=12,
          bg="#22c55e", fg="white",
          command=start).grid(row=0, column=0, padx=10)

tk.Button(btn_frame, text="⏹ STOP", width=12,
          bg="#ef4444", fg="white",
          command=stop).grid(row=0, column=1, padx=10)

tk.Button(btn_frame, text="🔄 RESET", width=12,
          bg="#f59e0b", fg="black",
          command=reset).grid(row=0, column=2, padx=10)

tk.Button(btn_frame, text="🔊 SPEAK SENTENCE", width=18,
          bg="#3b82f6", fg="white",
          command=speak_sentence).grid(row=0, column=3, padx=10)

root.mainloop()