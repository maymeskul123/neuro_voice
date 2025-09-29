import os
import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tqdm import tqdm
from tensorflow.keras.callbacks import Callback


class TQDMProgressBar(Callback):
    def on_train_begin(self, logs=None):
        self.epochs = self.params['epochs']
        self.progress_bar = tqdm(total=self.epochs, desc="Обучение", ncols=100)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        acc = logs.get("accuracy", 0)
        val_acc = logs.get("val_accuracy", 0)
        loss = logs.get("loss", 0)
        val_loss = logs.get("val_loss", 0)

        self.progress_bar.set_postfix({
            "loss": f"{loss:.4f}",
            "acc": f"{acc:.4f}",
            "val_loss": f"{val_loss:.4f}",
            "val_acc": f"{val_acc:.4f}"
        })
        self.progress_bar.update(1)

    def on_train_end(self, logs=None):
        self.progress_bar.close()
        print("✅ Обучение завершено!")


class VoiceRecognizer:
    def __init__(self, dataset_path="dataset", model_path="voice_model.keras"):
        self.dataset_path = dataset_path
        self.model_path = model_path
        self.sr = 16000
        os.makedirs(dataset_path, exist_ok=True)
        self.model = None

    def record_audio(self, filename, duration=2):
        print(f"🎤 Запись {duration} секунд... Говорите слово!")
        audio = sd.rec(int(duration * self.sr), samplerate=self.sr, channels=1)
        sd.wait()
        sf.write(filename, audio.flatten(), self.sr)

    def extract_features(self, file_path):
        y, sr = librosa.load(file_path, sr=self.sr)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        return np.mean(mfcc.T, axis=0)

    def load_dataset(self):
        features, labels = [], []
        label_map = {}
        for i, word in enumerate(os.listdir(self.dataset_path)):
            word_dir = os.path.join(self.dataset_path, word)
            if not os.path.isdir(word_dir):
                continue
            label_map[i] = word
            for file in os.listdir(word_dir):
                if file.endswith(".wav"):
                    path = os.path.join(word_dir, file)
                    feat = self.extract_features(path)
                    features.append(feat)
                    labels.append(i)
        return np.array(features), np.array(labels), label_map

    def build_model(self, input_shape, num_classes):
        model = Sequential([
            Dense(256, activation="relu", input_shape=(input_shape,)),
            Dropout(0.3),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax")
        ])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def train(self, epochs=20):
        features, labels, label_map = self.load_dataset()
        if len(np.unique(labels)) < 2:
            print("⚠ Нужно минимум 2 разных слова для обучения")
            return

        self.model = self.build_model(features.shape[1], len(label_map))
        self.model.fit(
            features,
            labels,
            epochs=epochs,
            batch_size=8,
            validation_split=0.2,
            callbacks=[TQDMProgressBar()]
        )

        self.model.save(self.model_path)
        print(f"✅ Модель сохранена: {self.model_path}")

    def predict(self, file_path):
        if self.model is None:
            self.model = tf.keras.models.load_model(self.model_path)
        feat = self.extract_features(file_path)
        feat = np.expand_dims(feat, axis=0)
        prediction = np.argmax(self.model.predict(feat), axis=1)
        return prediction[0]
