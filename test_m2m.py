from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import torch

model_name = "ai-forever/RuM2M100-418M"
tokenizer = M2M100Tokenizer.from_pretrained(model_name, src_lang="ru", tgt_lang="ru")
model = M2M100ForConditionalGeneration.from_pretrained(model_name)

sentence = "аднажды в студенную зимнюю пору я из лес вышел был сильный мороз"

encodings = tokenizer(sentence, return_tensors="pt")
generated_tokens = model.generate(**encodings, forced_bos_token_id=tokenizer.get_lang_id("ru"))
answer = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
print(answer[0])
