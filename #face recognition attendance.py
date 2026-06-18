#face recognition attendance
import os
import face_recognition

dataset_dir = "dataset"  
images, labels = [], []

for person in os.listdir(dataset_dir):
    person_dir = os.path.join(dataset_dir, person)
    if not os.path.isdir(person_dir):
        continue
    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        image = face_recognition.load_image_file(img_path)
        images.append(image)
        labels.append(person)
