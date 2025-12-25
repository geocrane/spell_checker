import sys
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import difflib
from colorama import init, Fore, Style
import re

# Инициализация colorama для цветного вывода
init(autoreset=True)

MODEL_NAME = "ai-forever/sage-fredt5-large"
# Альтернатива поменьше, если large будет тормозить:
# MODEL_NAME = "ai-forever/sage-fredt5-distilled-95m" 

def get_device():
    """Определяет доступное устройство для вычислений."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        # Для Apple Silicon (M1/M2/...)
        return torch.device("mps")
    else:
        return torch.device("cpu")

def load_model():
    """Загружает модель и токенизатор."""
    print(f"{Fore.CYAN}Загрузка модели {MODEL_NAME}... Это может занять время при первом запуске.")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        
        device = get_device()
        print(f"{Fore.GREEN}Модель загружена. Используемое устройство: {device}")
        model.to(device)
        return tokenizer, model, device
    except Exception as e:
        print(f"{Fore.RED}Ошибка при загрузке модели: {e}")
        sys.exit(1)

def split_into_sentences(text):
    """Простое разбиение текста на предложения."""
    # Это упрощенная регулярка, для продакшена лучше использовать nltk или razdel
    sentence_endings = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s')
    return sentence_endings.split(text)

def correct_text(text, tokenizer, model, device):
    """Исправляет текст с помощью модели."""
    # Разбиваем на предложения, так как модель имеет лимит на длину входа
    sentences = split_into_sentences(text)
    corrected_sentences = []

    for sentence in sentences:
        if not sentence.strip():
            corrected_sentences.append(sentence)
            continue
            
        # Подготовка входа
        inputs = tokenizer(sentence, max_length=512, truncation=True, return_tensors="pt").to(device)
        
        # Генерация исправления
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,
                num_beams=5, # Beam search для лучшего качества
                early_stopping=True
            )
        
        corrected_sentence = tokenizer.decode(outputs[0], skip_special_tokens=True)
        corrected_sentences.append(corrected_sentence)
    
    return " ".join(corrected_sentences)

def print_diff(original, corrected):
    """Выводит разницу между оригиналом и исправлением."""
    print(f"\n{Style.BRIGHT}Результат проверки:{Style.RESET_ALL}")
    
    if original.strip() == corrected.strip():
        print(f"{Fore.GREEN}Ошибок не найдено.")
        return

    # Разбиваем по словам для сравнения
    # Используем difflib для наглядности
    matcher = difflib.SequenceMatcher(None, original, corrected)
    
    output = []
    for opcode, a0, a1, b0, b1 in matcher.get_opcodes():
        if opcode == 'equal':
            output.append(original[a0:a1])
        elif opcode == 'insert':
            output.append(f"{Fore.GREEN}{corrected[b0:b1]}{Style.RESET_ALL}")
        elif opcode == 'delete':
            output.append(f"{Fore.RED}{original[a0:a1]}{Style.RESET_ALL}")
        elif opcode == 'replace':
            output.append(f"{Fore.RED}{original[a0:a1]}{Style.RESET_ALL} -> {Fore.GREEN}{corrected[b0:b1]}{Style.RESET_ALL}")
            
    print("".join(output))
    print("-" * 40)
    print(f"{Fore.CYAN}Исправленный текст полностью:{Style.RESET_ALL}")
    print(corrected)

def main():
    if len(sys.argv) < 2:
        print("Использование: python spell_check.py <текст или путь к файлу>")
        # Пример для теста
        print("\nПример запуска:")
        print('python spell_check.py "Превет мир! Это текс с ашибками."')
        return

    input_data = " ".join(sys.argv[1:])
    
    # Проверка, является ли аргумент путем к файлу
    try:
        with open(input_data, 'r', encoding='utf-8') as f:
            text = f.read()
            print(f"{Fore.YELLOW}Прочитан файл: {input_data}")
    except (FileNotFoundError, OSError):
        # Если не файл, считаем это текстом
        text = input_data

    tokenizer, model, device = load_model()
    
    print(f"{Fore.YELLOW}Анализ текста...{Style.RESET_ALL}")
    corrected_text = correct_text(text, tokenizer, model, device)
    
    print_diff(text, corrected_text)

if __name__ == "__main__":
    main()
