import cv2
import os
import face_recognition

# ✅ Ask for person name dynamically
person_name = input("Enter person name (e.g., Karthik, Adhi): ").strip()
dataset_dir = f"../dataset/{person_name}"

# Create folder if not exists
os.makedirs(dataset_dir, exist_ok=True)

# Start webcam
cap = cv2.VideoCapture(0)
count = 0
saved_count = 0

print(f"📸 Starting face capture for {person_name}. Press 'q' to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to RGB for face_recognition
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(frame_rgb)

    # Display frame with face count
    cv2.putText(frame, f"Faces detected: {len(face_locations)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow(f"Capturing Faces - {person_name}", frame)

    # Save frame only if faces are detected and every 10th frame
    if face_locations and count % 10 == 0:
        img_path = os.path.join(dataset_dir, f"{person_name}_{saved_count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Saved: {img_path}")
        saved_count += 1

    count += 1

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Face capture completed for {person_name}. Saved {saved_count} images.")
