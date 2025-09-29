import os
from voice_recognizer import VoiceRecognizer

def main():
    recognizer = VoiceRecognizer()

    while True:
        print("\nВыберите действие:")
        print("1. Добавить новое слово")
        print("2. Обучить/дообучить модель")
        print("3. Тест распознавания")
        print("4. Выход")

        choice = input("Введите номер: ")

        if choice == "1":
            word = input("Введите слово: ").strip()
            word_dir = os.path.join(recognizer.dataset_path, word)
            os.makedirs(word_dir, exist_ok=True)
            filename = os.path.join(word_dir, f"{len(os.listdir(word_dir))}.wav")
            recognizer.record_audio(filename)
            print(f"✅ Слово '{word}' записано в {filename}")

        elif choice == "2":
            recognizer.train()

        elif choice == "3":
            test_file = input("Введите путь к WAV файлу для теста: ").strip()
            predicted_word = recognizer.predict(test_file)
            print(f"🎯 Распознано слово: {predicted_word}")

        elif choice == "4":
            break
        else:
            print("❌ Неверный выбор")

if __name__ == "__main__":
    main()