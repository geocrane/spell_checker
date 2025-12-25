from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# UrukHan/t5-russian-spell
model_name = "UrukHan/t5-russian-spell"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

sentence = "аднажды в студенную зимнюю пору я из лес вышел был сильный мороз"

# T5 usually needs a specific prefix or just raw text depending on training. 
# UrukHan model page says just input text is fine usually, but let's check.
inputs = tokenizer(sentence, max_length=512, truncation=True, return_tensors="pt")
outputs = model.generate(**inputs, max_length=512)
answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(answer)
