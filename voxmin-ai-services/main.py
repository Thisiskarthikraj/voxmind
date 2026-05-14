from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
import subprocess
import uuid
import os

app = FastAPI()

MODEL_PATH = "en_US-lessac-medium.onnx"
PIPER_BINARY = "./piper/piper"

OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


class SpeechRequest(BaseModel):
    text: str


def generate_audio(text: str, output_path: str):

    command = [
        PIPER_BINARY,
        "--model",
        MODEL_PATH,
        "--output_file",
        output_path
    ]

    subprocess.run(
        command,
        input=text,
        text=True,
        capture_output=True
    )


@app.get("/")
def health():
    return {
        "status": "running"
    }


@app.post("/speak")
async def speak(
        req: SpeechRequest,
        background_tasks: BackgroundTasks
):

    file_name = f"{uuid.uuid4()}.wav"

    output_path = os.path.join(OUTPUT_DIR, file_name)

    background_tasks.add_task(
        generate_audio,
        req.text,
        output_path
    )

    return {
        "message": "audio generation started",
        "file": file_name,
        "audio_url": f"/audio/{file_name}"
    }


@app.get("/audio/{file_name}")
async def get_audio(file_name: str):

    file_path = os.path.join(OUTPUT_DIR, file_name)

    if not os.path.exists(file_path):
        return {
            "status": "processing"
        }

    return FileResponse(
        file_path,
        media_type="audio/wav",
        filename=file_name
    )