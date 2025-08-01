import cv2
import winsound
import mediapipe as mp
import pyautogui
from deepface import DeepFace
import speech_recognition as sr
import webbrowser
import pyttsx3
import requests
import threading
import wikipedia
import audio_book

# Initialize the speech recognizer and text-to-speech engine
recognizer = sr.Recognizer()
engine = pyttsx3.init()

# Initialize face detector and hand detector
face_cascade = cv2.CascadeClassifier('haarcascade.xml')
my_hands = mp.solutions.hands.Hands()
drawing_utils = mp.solutions.drawing_utils

# API for fetching news
newsapi = "8e9a45f8eb9b4b00a50ee894124ec009"

# Global variable to prevent resource conflicts
mic_event = threading.Event()

# Voice Assistant Functions
def speak(text):
    engine.say(text)
    engine.runAndWait()

def processCommand(command):
    command = command.lower()
    print(f"Processing command: {command}")
    
    if "open google" in command:
        speak("Opening Google")
        webbrowser.open("https://google.com")
    elif "open facebook" in command:
        speak("Opening Facebook")
        webbrowser.open("https://facebook.com")
    elif "open youtube" in command:
        speak("Opening YouTube")
        webbrowser.open("https://youtube.com")
    elif "open linkedin" in command:
        speak("Opening LinkedIn")
        webbrowser.open("https://linkedin.com")
    elif command.startswith("play"):
        song = command.split(" ", 1)[1]
        speak(f"Playing {song}")
        webbrowser.open(f"https://www.youtube.com/results?search_query={song}")

    elif command.lower().startswith("audio"):
        song = command.lower().split(" ")[1]
        link = audio_book.music[song]
        webbrowser.open(link)

    elif "news" in command:
        r = requests.get(f"https://newsapi.org/v2/top-headlines?country=us&apiKey={newsapi}")
        if r.status_code == 200:
            data = r.json()
            for article in data.get('articles', []):
                speak(article['title'])
    elif command.startswith("search"):
        try:
            query = command.replace("search", "").strip()
            speak(f"Searching Wikipedia for {query}")
            result = wikipedia.summary(query, sentences=2)
            speak(f"According to Wikipedia, {result}")
        except wikipedia.exceptions.DisambiguationError as e:
            speak("There are multiple results for your search. Please be more specific.")
        except wikipedia.exceptions.PageError:
            speak("I couldn't find anything related to your search.")
        except Exception as e:
            speak("Something went wrong while searching.")
        else:
            speak("I did not understand the command.")

def voice_assistant():
    """Voice assistant that listens for wake word 'Jarvis' and processes commands"""
    speak("Jarvis is ready!")
    while True:
        try:
            with sr.Microphone() as source:
                print("Listening for wake word...")
                recognizer.adjust_for_ambient_noise(source, duration=1)
                audio = recognizer.listen(source, timeout=10, phrase_time_limit=5)

                try:
                    command = recognizer.recognize_google(audio)
                    print(f"Detected: {command}")

                    if "jarvis" in command.lower():
                        speak("Yes, Kamal. How can I assist you?")
                        
                        # Listen for a command after wake word
                        with sr.Microphone() as source:
                            recognizer.adjust_for_ambient_noise(source, duration=1)
                            print("Listening for your command...")
                            mic_event.set()  # Ensure microphone is used only when needed
                            audio = recognizer.listen(source, timeout=10, phrase_time_limit=10)
                            mic_event.clear()  # Release microphone when done
                            
                            try:
                                command = recognizer.recognize_google(audio)
                                print(f"Command: {command}")
                                processCommand(command)
                            except sr.UnknownValueError:
                                speak("Sorry, I didn't catch that.")
                            except sr.RequestError as e:
                                speak(f"Speech recognition service failed: {e}")

                except sr.UnknownValueError:
                    print("Wake word not detected. Listening again...")
                except sr.RequestError as e:
                    print(f"Error with speech recognition service: {e}")

        except Exception as e:
            print(f"Voice assistant error: {e}")

# Webcam and AI Detection Functions
def webcam_ai_detection():
    cam = cv2.VideoCapture(0)
    x1 = y1 = x2 = y2 = 0

    while cam.isOpened():
        ret, frame1 = cam.read()
        ret, frame2 = cam.read()

        if not ret:
            print("Failed to grab frame")
            break

        # Motion detection
        diff = cv2.absdiff(frame1, frame2)
        gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresh, None, iterations=3)
        contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            if cv2.contourArea(c) < 5000:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)
            winsound.PlaySound('alert.wav', winsound.SND_ASYNC)

        # Flip the image for better hand gesture detection
        frame1 = cv2.flip(frame1, 1)
        frame_height, frame_width, _ = frame1.shape

        # Face detection and emotion analysis
        gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.5, minNeighbors=4)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 3)

            # Extract the face region
            face_region = frame1[y:y + h, x:x + w]

            # Detect emotion on the face
            try:
                result = DeepFace.analyze(face_region, actions=['emotion'], enforce_detection=False)
                dominant_emotion = result[0]['dominant_emotion']
                cv2.putText(frame1, dominant_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

                if dominant_emotion == "happy":
                    print("User is happy!")
                elif dominant_emotion == "sad":
                    print("User is sad.")
                elif dominant_emotion == "angry":
                    print("User is angry.")

            except Exception as e:
                print(f"Emotion detection error: {e}")

        # Hand detection and volume control
        rgb_image = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
        output = my_hands.process(rgb_image)
        hands = output.multi_hand_landmarks

        if hands:
            for hand in hands:
                drawing_utils.draw_landmarks(frame1, hand)
                landmarks = hand.landmark

                for id, landmark in enumerate(landmarks):
                    x = int(landmark.x * frame_width)
                    y = int(landmark.y * frame_height)
                    if id == 8:  # Forefinger
                        cv2.circle(frame1, (x, y), 8, (0, 255, 255), 3)
                        x1 = x
                        y1 = y
                    if id == 4:  # Thumb
                        cv2.circle(frame1, (x, y), 8, (0, 0, 255), 3)
                        x2 = x
                        y2 = y

                dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 // 4
                cv2.line(frame1, (x1, y1), (x2, y2), (0, 255, 0), 5)

                if dist > 50:
                    pyautogui.press("volumeup")
                else:
                    pyautogui.press("volumedown")

        # Display the result
        cv2.imshow("Detection", frame1)

        # Break the loop if 'Esc' is pressed
        if cv2.waitKey(10) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()

# Start webcam detection in a separate thread
webcam_thread = threading.Thread(target=webcam_ai_detection)
webcam_thread.start()

# Start voice assistant in the main thread
voice_assistant()
