from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import TextIteratorStreamer
from threading import Thread
import torch
import asyncio



app = FastAPI()


model_name = "deepseek-ai/deepseek-coder-6.7b-base"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()

class Request(BaseModel):
    messages: list



async def generate_stream(messages):
    
    prompt = ""

    for m in messages:
        role = m["role"]
        content = m["content"].strip()

        if role == "user":
            prompt += f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt += f"<|assistant|>\n{content}\n"

    # ✅ добавляем только здесь
    prompt += "<|assistant|>\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = dict(
        input_ids=inputs["input_ids"],
        max_new_tokens=1024,  # лучше уменьшить
        do_sample=True,
        temperature=0.7,
        repetition_penalty=1.1,  # ✅ защита от повторов
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for text in streamer:
        yield text.encode("utf-8")
        await asyncio.sleep(0)



@app.post("/chat-stream")
async def chat_stream(req: Request):
    return StreamingResponse(generate_stream(req.messages), media_type="text/plain")

@app.get("/")
async def root():
    return FileResponse("index.html")