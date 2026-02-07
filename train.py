import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

img_size = 224
batch = 16

train_gen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

train = train_gen.flow_from_directory(
    "chest_xray/train",
    target_size=(224,224),
    batch_size=batch,
    class_mode="categorical",
    subset="training"
)

val = train_gen.flow_from_directory(
    "chest_xray/train",
    target_size=(224,224),
    batch_size=batch,
    class_mode="categorical",
    subset="validation"
)

base = tf.keras.applications.ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

base.trainable = False

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(train, validation_data=val, epochs=5)

model.save("pneumonia_model.h5")
