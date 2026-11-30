import streamlit as st
from deepface import DeepFace
import os
from PIL import Image
import pandas as pd
from datetime import datetime
import csv

st.set_page_config(page_title="Mobile Face Attendance", page_icon="📱", layout="wide")

# Dark theme custom CSS
st.markdown("""
<style>
.stApp { background-color: #0e1117; }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Mobile Face Attendance")

os.makedirs("known_faces", exist_ok=True)
csv_file = "attendance_history.csv"

# Create CSV if not exists
if not os.path.exists(csv_file):
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Name','Time','Date','Status'])

def mark_attendance(name):
    now = datetime.now()
    time_str = now.strftime('%I:%M %p')
    date_str = now.strftime('%d %b %Y')
    
    # Check duplicate today
    df = pd.read_csv(csv_file)
    today_names = df[df['Date'] == date_str]['Name'].tolist()
    if name in today_names:
        return False
    
    with open(csv_file, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, time_str, date_str, 'Present'])
    return True

menu = st.sidebar.selectbox("MENU", ["Attendance Lagao", "Naya Face Add Karo", "Records"])

# ---- 1. ATTENDANCE LAGAO (First UI) ----
if menu == "Attendance Lagao":
    col1, col2 = st.columns([1,2])
    
    with col1:
        st.info("📷 Camera Active")
    
    with col2:
        pic = st.camera_input("Live Camera - Face Detection")
        
        if pic:
            img = Image.open(pic)
            temp_path = "temp.jpg"
            img.save(temp_path)
            
            if len(os.listdir("known_faces")) == 0:
                st.warning("Pehle Naya Face Add Karo!")
            else:
                with st.spinner("Face Detected - 98% CONFIDENCE check..."):
                    try:
                        result = DeepFace.find(img_path=temp_path, db_path="known_faces", enforce_detection=False, silent=True)
                        if len(result[0]) > 0:
                            matched = result[0].iloc[0]['identity'].split('/')[-1].split('.')[0]
                            if mark_attendance(matched):
                                st.success(f"✅ ATTENDANCE MARKED: {matched}")
                                st.balloons()
                            else:
                                st.warning(f"⚠️ {matched} ka aaj ka attendance already hai")
                            st.caption(f"Marked at {datetime.now().strftime('%I:%M %p - %d %b %Y')}")
                        else:
                            st.error("❌ Unknown Face")
                    except Exception as e:
                        st.error("Face clear nahi aaya, dobara try karo")

    # ---- HISTORY TABLE ----
    st.markdown("### 🕒 Attendance History - Aaj ki list")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        if not df.empty:
            # Aaj ka data
            today = datetime.now().strftime('%d %b %Y')
            today_df = df[df['Date'] == today].sort_values(by='Time', ascending=False)
            st.dataframe(today_df[['Name','Time','Status']], use_container_width=True)
        else:
            st.write("Abhi koi record nahi")
    
# ---- 2. NAYA FACE ADD ----
elif menu == "Naya Face Add Karo":
    st.subheader("Add New Face")
    st.write("Register a new face for attendance tracking")
    name = st.text_input("Naam likho")
    pic = st.camera_input("Camera se photo lo")
    
    if pic and name:
        img = Image.open(pic)
        st.image(img, width=200)
        if st.button("✅ Save Face", type="primary"):
            img.save(f"known_faces/{name}.jpg")
            st.success(f"{name} save ho gaya!")

# ---- 3. RECORDS ----
else:
    st.subheader("All Records")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", data=df.to_csv().encode(), file_name="attendance.csv")
