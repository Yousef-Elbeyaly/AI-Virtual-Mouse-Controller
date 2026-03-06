import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os

data_dir = 'data'
img_size = (128, 128)
batch_size = 32

data_gen = ImageDataGenerator(
    rescale = 1. / 255,
    validation_split = 0.2,
    rotation_range = 20,
    horizontal_flip = True,
    brightness_range = [0.5, 1.2]
)

train_generator = data_gen.flow_from_directory(
    data_dir, target_size=img_size, batch_size=batch_size,
    class_mode = 'categorical', subset = 'training')

val_generator = data_gen.flow_from_directory(
    data_dir, target_size=img_size, batch_size=batch_size,
    class_mode = 'categorical', subset = 'validation')

base_model = tf.keras.applications.MobileNetV2(input_shape = (128, 128, 3),
                                              include_top = False, weights = 'imagenet')
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(3, activation = 'softmax'),
])

model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])

print("Starting Training...")
model.fit(train_generator, validation_data=val_generator, epochs = 10)

model.save('hand_gesture_model.h5')
print("Model saved as hand_gesture_model.h5")