import streamlit as st
import os
import cv2
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime
import csv

st.set_page_config(page_title="Mobile Face Attendance", page_icon="🛡️", layout="wide")
st.title("🛡️ Mobile Face Attendance")

os.makedirs("known_faces", exist_ok=True)
csv_file = "attendance_history.csv"

if not os.path.exists(csv_file):
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Name','Time','Date','Status'])

def mark_attendance(name):
    now = datetime.now()
    time_str = now.strftime('%I:%M %p')
    date_str = now.strftime('%d %b %Y')
    try:
        df = pd.read_csv(csv_file)
        if name in df[df['Date'] == date_str]['Name'].tolist():
            return False
    except: pass
    with open(csv_file, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, time_str, date_str, 'Present'])
    return True

# Load faces for LBPH
def get_train_data():
    faces, labels, names = [], [], {}
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    idx = 0
    for file in os.listdir("known_faces"):
        path = os.path.join("known_faces", file)
        name = os.path.splitext(file)[0]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        detected = face_cascade.detectMultiScale(img, 1.1, 4)
        for (x,y,w,h) in detected:
            faces.append(img[y:y+h, x:x+w])
            labels.append(idx)
        names[idx] = name
        idx += 1
    return faces, labels, names

menu = st.sidebar.selectbox("MENU", ["Attendance Lagao", "Naya Face Add Karo", "Records"])

if menu == "Attendance Lagao":
    st.markdown("#### 🟢 Camera Active - Face Detected")
    pic = st.camera_input("Live Camera - Face Detection")

    if pic:
        img_pil = Image.open(pic)
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        
        faces, labels, name_map = get_train_data()

        if len(faces) == 0:
            st.warning("Pehle 'Naya Face Add Karo' se face add karo!")
        else:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.train(faces, np.array(labels))
            
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            detected = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(detected) == 0:
                st.error("Face detect nahi hua, light me aao")
            else:
                for (x,y,w,h) in detected:
                    roi = gray[y:y+h, x:x+w]
                    label, conf = recognizer.predict(roi)
                    # conf low = better match
                    if conf < 80:
                        matched_name = name_map[label]
                        cv2.rectangle(img_cv, (x,y), (x+w, y+h), (0,255,0), 2)
                        if mark_attendance(matched_name):
                            st.success(f"✅ ATTENDANCE MARKED: {matched_name} (Conf: {int(100-conf)}%)")
                            st.balloons()
                        else:
                            st.warning(f"⚠️ {matched_name} ka attendance aaj ho chuka hai")
                        st.caption(f"Marked at {datetime.now().strftime('%I:%M %p - %d %b %Y')}")
                    else:
                        st.error(f"❌ Unknown Face (Conf: {int(conf)})")

    st.markdown("### 🕒 Attendance History - Aaj ki list")
    if os.path.exists(csv_file):
        try:
            df = pd.read_csv(csv_file)
            if not df.empty:
                today = datetime.now().strftime('%d %b %Y')
                today_df = df[df['Date'] == today]
                st.dataframe(today_df[['Name','Time','Status']], use_container_width=True)
            else:
                st.write("Abhi koi record nahi")
        except:
            st.write("No records")

elif menu == "Naya Face Add Karo":
    st.subheader("Add New Face")
    name = st.text_input("Naam likho (Durga)")
    pic = st.camera_input("Camera se photo lo")
    if pic and name:
        img = Image.open(pic)
        st.image(img, width=200, caption="Preview")
        if st.button("✅ Save Face", type="primary"):
            img.save(f"known_faces/{name}.jpg")
            st.success(f"{name} save ho gaya!")

else:
    st.subheader("All Records")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        st.dataframe(df, use_container_width=True)
