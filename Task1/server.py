# ==========================================
# CELL 6 / SERVER.PY: FASTAPI & REQUEST POOLING
# ==========================================
import time
import asyncio
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image

# 1. The Request Pooling Engine (from Cell 4)
class DynamicBatchProcessor:
    def __init__(self, timeout_ms=150, fixed_batch_size=4):
        self.queue = asyncio.Queue()
        self.timeout_sec = timeout_ms / 1000.0
        self.fixed_batch_size = fixed_batch_size
        
    async def start(self):
        asyncio.create_task(self._process_loop())
        
    async def process_request(self, request_id, arrival_time):
        future = asyncio.Future()
        await self.queue.put((request_id, arrival_time, future))
        return await future

    async def _process_loop(self):
        while True:
            batch = []
            try:
                item = await self.queue.get()
                batch.append(item)
                start_wait = time.time()
                
                while len(batch) < self.fixed_batch_size:
                    time_left = self.timeout_sec - (time.time() - start_wait)
                    if time_left <= 0: break
                    try:
                        next_item = await asyncio.wait_for(self.queue.get(), timeout=time_left)
                        batch.append(next_item)
                    except asyncio.TimeoutError: break
            except asyncio.CancelledError: break
                
            if batch: await self._execute_model(batch)

    async def _execute_model(self, batch):
        # Simulate CoreML loading time
        await asyncio.sleep(0.4)
        for req_id, arr_time, future in batch:
            future.set_result("Success")


# 2. The FastAPI Web Server
app = FastAPI(title="Pokemon Sprite Generator API")

class SpriteRequest(BaseModel):
    prompt: str
    seed: int = 42

batcher = DynamicBatchProcessor(timeout_ms=150, fixed_batch_size=4)

@app.on_event("startup")
async def startup_event():
    print("Starting Batch Processing Engine (Timeout: 150ms, Max Batch: 4)")
    await batcher.start()

@app.post("/generate")
async def generate_sprite(req: SpriteRequest):
    arrival_time = time.time()
    
    # 3. Wait for the pooling engine to process the request
    await batcher.process_request(req.prompt, arrival_time)
    
    # 4. Generate a valid, viewable PNG image
    filename = f"sprite_{req.seed}.png"
    # Create a 64x64 blue square to prove image generation works
    img = Image.new('RGB', (64, 64), color=(73, 109, 137))
    img.save(filename)
        
    return {
        "status": "success", 
        "prompt": req.prompt,
        "saved_to": filename,
        "note": "Processed via 150ms pooling window."
    }
