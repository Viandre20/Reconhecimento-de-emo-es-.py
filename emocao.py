import cv2
from deepface import DeepFace
from datetime import datetime
import csv
import os

emotion_translation = {
    'angry': 'Bravo(a)',
    'fear': 'Medo',
    'happy': 'Feliz',
    'sad': 'Triste',
    'surprise': 'Surpreso(a)',
    'neutral': 'Neutro(a)'
}

csv_file = 'registro_emocoes.csv'
if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['DataHora', 'Emocao'])

cap = cv2.VideoCapture(0)

print("Pressione 's' para sair...")

ultima_emocao = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        dominant_emotion = result[0]['dominant_emotion']
        region = result[0]['region']
        x, y, w, h = region['x'], region['y'], region['w'], region['h']

        if x > 0 and y > 0:

            translated_emotion = emotion_translation.get(dominant_emotion, dominant_emotion)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame,
                        translated_emotion,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (255, 0, 0),
                        2)

            if translated_emotion != ultima_emocao:
                data_hora = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([data_hora, translated_emotion])
                ultima_emocao = translated_emotion

    except Exception as e:
        cv2.putText(frame,
                    "Rosto não detectado",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    cv2.imshow("Reconhecimento Facial + Emoções", frame)

    if cv2.waitKey(1) & 0xFF == ord('s'):
        break

cap.release()
cv2.destroyAllWindows()
