import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import datetime
import time

# ✅ Load the pre-trained emotion detection model
model = load_model('emotion_model.h5')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ✅ Emotion labels (Make sure order matches your model output)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ✅ Start video capture
cap = cv2.VideoCapture(0)

# ✅ Dictionary to store counts of emotions
emotion_counts = {label: 0 for label in emotion_labels}

# ✅ Track timing
start_time = time.time()
last_summary_time = start_time

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Extract face ROI
        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float') / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        # Predict emotion
        prediction = model.predict(roi, verbose=0)[0]
        max_index = np.argmax(prediction)
        emotion_label = emotion_labels[max_index]
        confidence = prediction[max_index] * 100

        # Update emotion counts
        emotion_counts[emotion_label] += 1

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        label = f"{emotion_label} ({confidence:.2f}%)"
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

        # Log each detection
        with open("emotion_log.txt", "a") as log_file:
            log_file.write(f"{datetime.datetime.now()}: {label}\n")

    # ✅ Display the video frame
    cv2.imshow('Emotion Detection', frame)

    # ✅ Save summary every 30 seconds
    current_time = time.time()
    if current_time - last_summary_time >= 30:
        with open("emotion_summary.txt", "a") as summary_file:
            summary_file.write(f"\nSummary at {datetime.datetime.now()}:\n")
            for emotion, count in emotion_counts.items():
                summary_file.write(f"{emotion}: {count}\n")
            summary_file.write("-" * 40 + "\n")
        print(f"📊 Summary saved at {datetime.datetime.now()}")
        last_summary_time = current_time

    # ✅ Capture every 30 milliseconds (33 FPS approx.)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# ✅ Cleanup
cap.release()
cv2.destroyAllWindows()

# ✅ Final summary
with open("emotion_summary.txt", "a") as summary_file:
    summary_file.write(f"\nFinal Summary at {datetime.datetime.now()}:\n")
    for emotion, count in emotion_counts.items():
        summary_file.write(f"{emotion}: {count}\n")
    summary_file.write("=" * 50 + "\n")

print("\n✅ Emotion detection ended. All summaries saved successfully.")
