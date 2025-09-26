import cv2
import face_recognition
import pickle
import pandas as pd
from datetime import datetime

# Load encodings
with open("../models/encodings.pkl", "rb") as f:
    data = pickle.load(f)
known_encodings = data["encodings"]
known_names = data["names"]

# Start webcam
cap = cv2.VideoCapture(0)
print("🎥 Starting face recognition. Press 'q' to stop.")

# Set to track recognized people to avoid duplicate logs per session
recognized_session = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(frame_rgb)
    face_encodings = face_recognition.face_encodings(frame_rgb, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Compare
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        name = "Unknown"

        if True in matches:
            first_match_index = matches.index(True)
            name = known_names[first_match_index]

            # Log attendance if not already in session
            if name not in recognized_session:
                recognized_session.add(name)
                # Log to CSV
                now = datetime.now()
                date_str = now.strftime("%Y-%m-%d")
                time_str = now.strftime("%H:%M:%S")
                # Load existing CSV or create
                try:
                    df = pd.read_csv("../output/attendance.csv")
                except FileNotFoundError:
                    df = pd.DataFrame(columns=["Name", "Date", "Time"])
                new_row = {"Name": name, "Date": date_str, "Time": time_str}
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                df.to_csv("../output/attendance.csv", index=False)
                print(f"✅ Logged attendance for {name}")

        # Draw rectangle and name
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Recognition stopped.")
