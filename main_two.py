import threading

from fastapi import FastAPI
from transformers import StoppingCriteria, StoppingCriteriaList
from fastapi.responses import StreamingResponse
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import TextIteratorStreamer
from threading import Thread
import torch
import asyncio
import time

stream_stop_event = threading.Event()

class StopOnEventCriteria(StoppingCriteria):
    def __init__(self, stop_event):
        self.stop_event = stop_event

    def __call__(self, input_ids, scores, **kwargs):
        return self.stop_event.is_set()


app = FastAPI()
stream_stop = False
model_name = "deepseek-ai/deepseek-coder-7b-instruct-v1.5"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    #torch_dtype=torch.float16,
    torch_dtype=torch.bfloat16,
    #torch_dtype=torch.float32,
    device_map="auto"
)
model.eval()



class Request(BaseModel):
    messages: list



async def generate_stream(messages):

    stream_stop_event.clear()
    
    t0 = time.perf_counter()
    prompt =""

    for m in messages:
        role = m["role"]
        content = m["content"].strip()

        if role == "user":
            prompt+= f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt+= f"<|assistant|>\n{content}\n"

    
    prompt+="<|assistant|>\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )
    stopping_criteria = StoppingCriteriaList([
        StopOnEventCriteria(stream_stop_event)
    ])


    generation_kwargs = dict(
        input_ids=inputs["input_ids"],
        # для обычной генерации: 512
        # для кода: 1024
        # для длинных файлов/рефакторинга: 1536–2048
        max_new_tokens=1024,  # лучше уменьшить
        do_sample=True,
        temperature=0.7,
        repetition_penalty=1.1,  # ✅ защита от повторов
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
        stopping_criteria=stopping_criteria
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for text in streamer:
        yield text.encode("utf-8")
        await asyncio.sleep(0)
        #if stream_stop:
        #    model.config.eos_token_id = tokenizer.eos_token_id
        #    thread.setDaemon
        #    yield b"\n[STOPPED]"
        #    return
        #    break
        if stream_stop_event.is_set():
            yield b"\n[STOPPED]"
            return
    
    t1 = time.perf_counter()
    yield f"\nElapsed: {t1 - t0:.6f} s"
    yield b"\n[DONE]"




@app.post("/chat-stream")
async def chat_stream(req: Request):
    return StreamingResponse(generate_stream(req.messages), media_type="text/plain")

@app.get("/chat-stop")
async def update_variable():
    stream_stop_event.set()

@app.get("/")
async def root():
    return FileResponse("index.html")