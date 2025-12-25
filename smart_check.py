import sys
import difflib
import ollama
from colorama import init, Fore, Style

# Инициализация colorama
init(autoreset=True)

# Модель, которую мы будем использовать в Ollama
# qwen3 - обычно указывает на последнюю базовую версию (часто 7b или MoE)
MODEL_NAME = "qwen3" 

SYSTEM_PROMPT = """
Ты — профессиональный литературный редактор и корректор русского языка с энциклопедическими знаниями.
Твоя задача — исправить орфографические, пунктуационные и грамматические ошибки в тексте пользователя.

ВАЖНЫЕ ПРАВИЛА:
1. Если текст содержит известные цитаты, стихи или идиомы (даже с устаревшими формами слов, например, "из лесу" у Некрасова), НЕ исправляй их на современную норму, если это нарушает ритм или оригинальный авторский стиль. Сохраняй авторскую задумку.
2. Исправляй только реальные ошибки (опечатки, пропущенные запятые, несогласованные окончания).
3. В ответе верни ТОЛЬКО исправленный текст. Никаких вступлений ("Вот исправленный текст..."), никаких пояснений. Только чистый текст.
"""

def check_ollama_availability():
    try:
        ollama.list()
        return True
    except Exception:
        return False

def pull_model_if_needed(model_name):
    print(f"{Fore.CYAN}Проверка наличия модели {model_name} в Ollama...{Style.RESET_ALL}")
    try:
        models_info = ollama.list()
        # Проверяем, есть ли модель в списке (формат ответа может меняться, ищем подстроку)
        found = any(model_name in m['model'] for m in models_info['models'])
        
        if not found:
            print(f"{Fore.YELLOW}Модель не найдена. Скачивание {model_name}... Это может занять время (несколько ГБ).{Style.RESET_ALL}")
            # stream=True позволяет видеть прогресс, но через API библиотеки это сложнее отобразить красиво
            ollama.pull(model_name)
            print(f"{Fore.GREEN}Модель успешно скачана!{Style.RESET_ALL}")
        else:
            print(f"{Fore.GREEN}Модель уже установлена.{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}Ошибка при работе с Ollama: {e}")
        print(f"{Fore.RED}Убедитесь, что приложение Ollama запущено!{Style.RESET_ALL}")
        sys.exit(1)

def correct_text_llm(text):
    try:
        response = ollama.chat(model=MODEL_NAME, messages=[
            {
                'role': 'system',
                'content': SYSTEM_PROMPT,
            },
            {
                'role': 'user',
                'content': text,
            },
        ])
        return response['message']['content'].strip()
    except Exception as e:
        print(f"{Fore.RED}Ошибка генерации: {e}")
        sys.exit(1)

def print_diff(original, corrected):
    print(f"\n{Style.BRIGHT}Результат проверки (LLM {MODEL_NAME}):{Style.RESET_ALL}")
    
    if original.strip() == corrected.strip():
        print(f"{Fore.GREEN}Ошибок не найдено (или сохранен авторский стиль).")
        return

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
            output.append(f"{Fore.RED}{original[a0:a1]}{Style.RESET_ALL}->{Fore.GREEN}{corrected[b0:b1]}{Style.RESET_ALL}")
            
    print("".join(output))
    print("-" * 40)
    print(f"{Fore.CYAN}Исправленный текст:{Style.RESET_ALL}")
    print(corrected)

def main():
    if len(sys.argv) < 2:
        print("Использование: python smart_check.py <текст или путь к файлу>")
        return

    if not check_ollama_availability():
        print(f"{Fore.RED}Ошибка: Не удалось подключиться к Ollama.{Style.RESET_ALL}")
        print("1. Скачайте и установите Ollama с https://ollama.com")
        print("2. Запустите приложение Ollama.")
        return

    pull_model_if_needed(MODEL_NAME)

    input_data = " ".join(sys.argv[1:])
    try:
        with open(input_data, 'r', encoding='utf-8') as f:
            text = f.read()
            print(f"{Fore.YELLOW}Прочитан файл: {input_data}")
    except (FileNotFoundError, OSError):
        text = input_data

    print(f"{Fore.YELLOW}Думаю... (анализ контекста и стиля){Style.RESET_ALL}")
    corrected_text = correct_text_llm(text)
    
    print_diff(text, corrected_text)

if __name__ == "__main__":
    main()
