import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os

# ====================================
# 📁 Ensure model folder exists
# ====================================
os.makedirs('model', exist_ok=True)

# ====================================
# 🧹 Strong Augmentation (IMPORTANT)
# ====================================
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=40,
    zoom_range=0.4,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.3
)

train_set = datagen.flow_from_directory(
    'dataset',
    target_size=(128, 128),
    batch_size=4,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_set = datagen.flow_from_directory(
    'dataset',
    target_size=(128, 128),
    batch_size=4,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("\n✅ Class indices:", train_set.class_indices)

# ====================================
# 🧠 MobileNetV2 (FULLY FROZEN)
# ====================================
base_model = MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False  # 🔥 IMPORTANT — no overfitting

# ====================================
# 🧩 Custom Layers
# ====================================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(train_set.num_classes, activation='softmax')
])

# ====================================
# ⚙️ Compile
# ====================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=4e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ====================================
# 🧩 Callbacks
# ====================================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'model/skin_cnn_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

lr_reduce = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

# ====================================
# 🏋️ Train Model
# ====================================
history = model.fit(
    train_set,
    validation_data=val_set,
    epochs=25,
    callbacks=[early_stop, checkpoint, lr_reduce],
    verbose=1
)

# ====================================
# 📊 Evaluate
# ====================================
val_loss, val_acc = model.evaluate(val_set)
print(f"\n🎯 Final Validation Accuracy: {val_acc * 100:.2f}%")

print("\n✅ Model trained & saved successfully at: model/skin_cnn_model.h5")
