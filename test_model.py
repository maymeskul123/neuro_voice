from voice_recognizer import VoiceRecognizer

def main():
    recognizer = VoiceRecognizer()

    print("🎤 Скажи слово для проверки...")
    audio, sr = recognizer.record_audio()

    label_id, confidence = recognizer.predict(audio, sr)
    features, labels, label_map = recognizer.load_dataset()

    print(f"➡ Результат: {label_map[label_id]} (уверенность {confidence:.2f})")

if __name__ == "__main__":
    main()
