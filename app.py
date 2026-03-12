import streamlit as st
import pickle
import cv2
from skimage.feature import hog
import numpy as np

model=pickle.load(open("model.pkl","rb"))

st.title("Radiology Image Analysis")

uploaded=st.file_uploader("Upload Chest X-ray")

if uploaded:

    file_bytes=np.asarray(bytearray(uploaded.read()),dtype=np.uint8)

    img=cv2.imdecode(file_bytes,1)

    img=cv2.resize(img,(128,128))

    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    features,_=hog(gray,
                    orientations=9,
                    pixels_per_cell=(8,8),
                    cells_per_block=(2,2),
                    visualize=True)

    prediction=model.predict([features])

    st.image(img,caption="Uploaded X-ray")

    st.write("Prediction:",prediction[0])