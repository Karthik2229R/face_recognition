import os
import face_recognition
import pickle

# Path to dataset
dataset_path = "models/dataset"

# Lists to store encodings and names
known_encodings = []
known_names = []

print(f"Dataset path: {dataset_path}")
print(f"Contents: {os.listdir(dataset_path) if os.path.exists(dataset_path) else 'Path not found'}")

# Loop through each person folder
for person_name in os.listdir(dataset_path):
    person_dir = os.path.join(dataset_path, person_name)
    if os.path.isdir(person_dir):
        print(f"Processing folder: {person_name}")
        for img_file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_file)
            print(f"Loading image: {img_path}")
            # Load image
            image = face_recognition.load_image_file(img_path)
            # Get encodings
            encodings = face_recognition.face_encodings(image)
            print(f"Encodings found: {len(encodings)}")
            if encodings:
                known_encodings.append(encodings[0])  # Assume one face per image
                known_names.append(person_name)

print(f"Total encodings: {len(known_encodings)}")

# Save to pickle
with open("../models/encodings.pkl", "wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names}, f)

print(f"✅ Training completed. Saved {len(known_encodings)} encodings.")
