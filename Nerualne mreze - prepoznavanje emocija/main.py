import keras.models
import tensorflow as tf
import logging
import numpy as np
import matplotlib.pyplot as plt
import cv2

tf.get_logger().setLevel(logging.ERROR)

main_path = './NMprojekat/'
#size je bio 64
img_size = (64, 64)
batch_size=32
N=10
from keras.utils import image_dataset_from_directory
Xtrain = image_dataset_from_directory(main_path, subset='training', validation_split=0.2, image_size=img_size, batch_size=batch_size, seed=123)
Xval = image_dataset_from_directory(main_path, subset='validation', validation_split=0.2, image_size=img_size, batch_size=batch_size, seed=123)

classes = Xtrain.class_names
print(classes)
from keras import layers
from keras import Sequential
data_augmentation = Sequential(
[
    layers.RandomFlip("horizontal", input_shape=(img_size[0], img_size[1], 3)),
    layers.RandomRotation(0.25),
    layers.RandomZoom(0.1),
]
)
N=10
import os
# specify the directory where the folders are located
directory = main_path

# create a dictionary to store the number of pictures in each folder
folder_count = {}

# loop through all the folders in the directory
for folder in os.listdir(directory):
    # get the path to the current folder
    folder_path = os.path.join(directory, folder)
    # check if the current item is a folder
    if os.path.isdir(folder_path):
        # count the number of pictures in the folder
        num_pictures = len([f for f in os.listdir(folder_path)])
        # add the number of pictures to the dictionary
        folder_count[folder] = num_pictures

# create a bar graph of the number of pictures in each folder
plt.bar(folder_count.keys(), folder_count.values())
plt.show()

plt.figure()
for img, lab in Xtrain.take(7):
    for i in range(N):
        plt.subplot(2, int(N/2), i+1)
        plt.imshow(img[i].numpy().astype('uint8'))
        plt.title(classes[lab[i]])
        plt.axis('off')

plt.show()
"""
from keras import layers
from keras import Sequential
data_augmentation = Sequential(
[
layers.RandomFlip("horizontal", input_shape=(img_size[0], img_size[1], 3)),
layers.RandomRotation(0.25),
layers.RandomZoom(0.1),
]
)
plt.figure()
N=10
for img, lab in Xtrain.take(1):
    plt.title(classes[lab[0]])
for i in range(N):
    aug_img = data_augmentation(img)
    plt.subplot(2, int(N/2), i+1)
    plt.imshow(aug_img[0].numpy().astype('uint8'))
    plt.axis('off')

plt.show()
"""

""" Kod korisnjen za povecanje dataseta, zato sto je klasa 'Disgust' imala mnogo manje slika od svih ostalih klasa te bi je model uvek pogresno klasifikovao: 


sec_path='./nf/'
import os



import imageio
from imgaug import augmenters as iaa
#iaa.seed(2)
seq = iaa.Sequential([
    iaa.Fliplr(1),
    iaa.Crop(percent=(0, 0.025)),
    iaa.Affine(rotate=(-10, 10))
], random_order=True)

for folder in os.listdir(sec_path):
    i = 0
    for fname in os.listdir(sec_path + '\\' + folder):
        img = imageio.imread(sec_path + '\\' + folder + '\\' + fname)
        #print('Original:')
        #ia.imshow(img)
        img_aug = seq.augment_image(img)
        #print('Augmented:')
        #iaa.imshow(img_aug)

        imageio.imwrite(os.path.join(sec_path + '\\' + folder + '\\' + folder + 'dt' + "%06d.png" % (i,)), img_aug)
        i += 1


"""

from keras import Sequential
from keras import layers
from keras.optimizers import Adam
from keras.losses import SparseCategoricalCrossentropy
num_classes = len(classes)
"""  KOD ZA UCITAVANJE GOTOVOG MODELA KOJI JE POKAZAO NAJBOLJE PEROFROMANSE
model=keras.models.load_model('./fajlZaCuvanjeModela/')
Xcheck=image_dataset_from_directory('./slikaJedna/',image_size=img_size)
#s=model.predict(Xcheck)

#print(s)

import os
import keras
import numpy as np
from keras import Sequential
from keras.utils import load_img, img_to_array, image_dataset_from_directory

img_path = "./slikaJedna/Loše klasifikovane"

images = []
for img in os.listdir(img_path):
	img = os.path.join(img_path, img)
	img = load_img(img, target_size=(64, 64))
	img = img_to_array(img)
	img = np.expand_dims(img, axis=0)
	images.append(img)


def print_top_5(prediction):
	indices = prediction.argsort()[-5:][::-1]
	for i in indices:
		print(f"{classes[i]}: {prediction[i] * 100:.2f}%", end='\t')
	print()


images = np.vstack(images)
predictions = model.predict(images, batch_size=10)
for prediction in predictions:
	print_top_5(prediction)

"""
"""
labels = np.array([])
pred = np.array([])
for img, lab in Xtrain:
    labels = np.append(labels, lab)
    pred = np.append(pred, np.argmax(model.predict(img, verbose=0), axis=1))
from sklearn.metrics import accuracy_score
print('Tačnost modela je: ' + str(100*accuracy_score(labels, pred)) + '%')
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(labels, pred, normalize='true')
cmDisplay = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
cmDisplay.plot()
plt.show()"""

model = Sequential([ data_augmentation,
                     #prva dva su bila 64
                    layers.Rescaling(1./227, input_shape=(64, 64, 2)),
                    layers.Conv2D(16, 3, padding='same', activation='relu'),
                    layers.MaxPooling2D(),
                    layers.Conv2D(32, 3, padding='same', activation='relu'),
                    layers.MaxPooling2D(),
                    layers.Conv2D(64, 3, padding='same', activation='relu'),
                    layers.MaxPooling2D(),
                    layers.Dropout(0.3),
                    layers.Flatten(),
                    layers.Dense(512, activation='relu'),
                    layers.Dense(256, activation='relu'),
                    layers.Dense(128, activation='tanh'),
                    layers.Dense(num_classes, activation='softmax')
                ])
model.summary()
#model.save('./proba/')
model.compile(Adam(learning_rate=0.001),
loss=SparseCategoricalCrossentropy(),
metrics='accuracy')
history = model.fit(Xtrain,
epochs=30,
validation_data=Xval,
verbose=1)

model.save('./modelProba100/')

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
plt.figure()
plt.subplot(121)
plt.plot(acc)
plt.plot(val_acc)
plt.title('Accuracy')
plt.subplot(122)
plt.plot(loss)
plt.plot(val_loss)
plt.show()