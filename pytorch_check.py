import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import difflib
from colorama import init, Fore, Style

# Инициализация colorama
init(autoreset=True)

# Используем версию 3B, так как она достаточно умная для орфографии,
# но при этом легко влезает в RAM (CPU) без сжатия (~6-7 GB).
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

SYSTEM_PROMPT = """
Ты — профессиональный литературный редактор и корректор русского языка с энциклопедическими знаниями.
Твоя задача — исправить орфографические, пунктуационные и грамматические ошибки в тексте пользователя.

ВАЖНЫЕ ПРАВИЛА:
1. Если текст содержит известные цитаты, стихи или идиомы (даже с устаревшими формами слов, например, "из лесу" у Некрасова), НЕ исправляй их на современную норму, если это нарушает ритм или оригинальный авторский стиль. Сохраняй авторскую задумку.
2. Исправляй только реальные ошибки (опечатки, пропущенные запятые, несогласованные окончания).
3. В ответе верни ТОЛЬКО исправленный текст. Никаких вступлений ("Вот исправленный текст..."), никаких пояснений. Только чистый текст.
"""

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def load_model():
    print(f"{Fore.CYAN}Загрузка модели {MODEL_ID}...{Style.RESET_ALL}")
    device = get_device()
    print(f"{Fore.GREEN}Обнаружено устройство: {device}{Style.RESET_ALL}")

    try:
        if device == "cuda":
            # Если есть NVIDIA GPU, используем 4-битное сжатие для скорости и экономии памяти
            from transformers import BitsAndBytesConfig
            print(f"{Fore.GREEN}Используем 4-bit квантование (bitsandbytes){Style.RESET_ALL}")
            
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                quantization_config=bnb_config,
                device_map="auto"
            )
        else:
            # Для CPU и Mac (MPS) грузим стандартно.
            # Модель 3B весит немного (~6 GB в fp16), поэтому влезет в RAM без проблем.
            print(f"{Fore.YELLOW}Загрузка в стандартном режиме (CPU/MPS compatible). Квантование отключено.{Style.RESET_ALL}")
            
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype="auto", # PyTorch сам выберет float16 (Mac) или float32 (CPU)
                device_map="auto"
            )

        return tokenizer, model
    except Exception as e:
        print(f"{Fore.RED}Ошибка загрузки модели: {e}")
        sys.exit(1)

def correct_text(text, tokenizer, model):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text}
    ]
    
    # Применяем шаблон чата Qwen
    text_input = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
    )
    
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()

def print_diff(original, corrected):
    print(f"\n{Style.BRIGHT}Результат проверки (PyTorch {MODEL_ID}):{Style.RESET_ALL}")
    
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
        print("Использование: python pytorch_check.py <текст или путь к файлу>")
        return

    tokenizer, model = load_model()

    input_data = " ".join(sys.argv[1:])
    try:
        with open(input_data, 'r', encoding='utf-8') as f:
            text = f.read()
            print(f"{Fore.YELLOW}Прочитан файл: {input_data}")
    except (FileNotFoundError, OSError):
        text = input_data

    print(f"{Fore.YELLOW}Думаю... (анализ контекста и стиля){Style.RESET_ALL}")
    corrected_text = correct_text(text, tokenizer, model)
    
    print_diff(text, corrected_text)

if __name__ == "__main__":
    main()
