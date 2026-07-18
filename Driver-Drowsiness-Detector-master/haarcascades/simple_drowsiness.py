import cv2
import pygame

# --- INITIALIZATION ---
pygame.mixer.init()
try:
    pygame.mixer.music.load('audio/alert.wav')
except:
    print("Warning: Audio file nahi mili.")

# Load Cascades (Ye files tumhare haarcascades folder mein honi chahiye)
face_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_eye.xml')

cap = cv2.VideoCapture(0)
score = 0
ALARM_ON = False

print("Project Start! (Simple Version)")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Chehra dhoondo
    faces = face_cascade.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
    
    # Background ko kala kar do (Cool look ke liye)
    cv2.rectangle(frame, (0,height-50) , (200,height) , (0,0,0) , thickness=cv2.FILLED)
    
    eyes_detected = False

    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y) , (x+w,y+h) , (100,100,100) , 1)
        
        # Sirf chehre ke andar ankhein dhoondo
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        eyes = eye_cascade.detectMultiScale(roi_gray)
        
        # Agar ankhein mili toh...
        if len(eyes) > 0:
            eyes_detected = True
            for (ex,ey,ew,eh) in eyes:
                # Ankho par box banao
                cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)

    # Logic: Agar ankhein nahi dikhin = So raha hai
    if not eyes_detected and len(faces) > 0:
        score += 1
        cv2.putText(frame, "Closed", (10, height-20), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255,255,255), 1, cv2.LINE_AA)
    else:
        score = -1 # Score kam karo agar ankhein khuli hain
        cv2.putText(frame, "Open", (10, height-20), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255,255,255), 1, cv2.LINE_AA)
    
    if score < 0:
        score = 0
        
    cv2.putText(frame, f'Score: {score}', (100, height-20), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (255,255,255), 1, cv2.LINE_AA)
    
    # Agar Score 15 se zyada hua toh ALARM!
    if score > 15:
        cv2.putText(frame, "UTH JAO!!", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        if not ALARM_ON:
            ALARM_ON = True
            try:
                pygame.mixer.music.play(-1)
            except:
                pass
    else:
        ALARM_ON = False
        pygame.mixer.music.stop()

    cv2.imshow('Simple Drowsiness Detector', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()