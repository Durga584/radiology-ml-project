from preprocessing import preprocess_image
from backend.ml.features import extract_hog_features, hog_config_dict
import os
import numpy as np

X=[]
y=[]

dataset_path="dataset/train"

for label in ["NORMAL","PNEUMONIA"]:
    
    path=os.path.join(dataset_path,label)

    for img in os.listdir(path):

        image_path=os.path.join(path,img)

        try:
            image=preprocess_image(image_path)
            features = extract_hog_features(image)

            X.append(features)

            y.append(label)

        except:
            continue

X=np.array(X)
y=np.array(y)

np.save("features.npy",X)
np.save("labels.npy",y)

print("Feature extraction completed")
print("HOG config:", hog_config_dict())