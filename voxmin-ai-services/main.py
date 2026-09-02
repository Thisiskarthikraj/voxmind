from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import subprocess
import uuid
import os
import wave
import shutil

app = FastAPI()


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "en_US-hfc_male-medium.onnx"
)

PIPER_BINARY = os.path.join(
    BASE_DIR,
    "piper",
    "piper"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

# Piper:
#
# 1.0 = normal speed
# <1.0 = faster
# >1.0 = slower
#
# We don't want the voice to become unnatural.
MIN_LENGTH_SCALE = 0.75
MAX_LENGTH_SCALE = 1.30

# Small amount of tolerance when deciding whether
# regeneration is required.
DURATION_TOLERANCE = 0.05


# ============================================================
# REQUEST MODEL
# ============================================================

class SpeechRequest(BaseModel):
    texts: list[str]
    durations: list[float]


# ============================================================
# GET WAV DURATION
# ============================================================

def get_wav_duration(file_path: str) -> float:

    with wave.open(file_path, "rb") as wav:

        frames = wav.getnframes()
        frame_rate = wav.getframerate()

        if frame_rate == 0:
            return 0.0

        return frames / float(frame_rate)


# ============================================================
# RUN PIPER
# ============================================================

def run_piper(
    text: str,
    output_path: str,
    length_scale: float = 1.0
) -> bool:

    command = [
        PIPER_BINARY,
        "--model",
        MODEL_PATH,
        "--length_scale",
        str(length_scale),
        "--output_file",
        output_path
    ]

    print()
    print("====================================")
    print("Piper")
    print("====================================")
    print("Text:", text)
    print("Length scale:", length_scale)
    print("Output:", output_path)

    try:

        result = subprocess.run(
            command,
            input=text,
            text=True,
            capture_output=True
        )

        print("Return code:", result.returncode)

        if result.stdout:
            print("stdout:")
            print(result.stdout)

        if result.stderr:
            print("stderr:")
            print(result.stderr)

        if result.returncode != 0:

            print("ERROR: Piper failed")

            if os.path.exists(output_path):
                os.remove(output_path)

            return False

        if not os.path.exists(output_path):

            print(
                "ERROR: Piper completed "
                "but WAV was not created"
            )

            return False

        return True

    except Exception as e:

        print("Exception running Piper:")
        print(str(e))

        if os.path.exists(output_path):
            os.remove(output_path)

        return False


# ============================================================
# ADD SILENCE TO WAV
# ============================================================

def add_silence_to_wav(
    input_path: str,
    output_path: str,
    target_duration: float
):

    with wave.open(input_path, "rb") as input_wav:

        params = input_wav.getparams()
        frames = input_wav.readframes(
            input_wav.getnframes()
        )

    current_duration = (
        len(frames)
        / params.framerate
        / params.nchannels
        / params.sampwidth
    )

    silence_duration = target_duration - current_duration

    if silence_duration <= 0:

        shutil.copyfile(
            input_path,
            output_path
        )

        return

    silence_frames = int(
        silence_duration * params.framerate
    )

    silence = b"\x00" * (
        silence_frames
        * params.nchannels
        * params.sampwidth
    )

    with wave.open(output_path, "wb") as output_wav:

        output_wav.setparams(params)

        output_wav.writeframes(frames)
        output_wav.writeframes(silence)


# ============================================================
# FIT ONE SENTENCE TO TARGET DURATION
# ============================================================

def generate_fitted_audio(
    text: str,
    target_duration: float,
    output_path: str,
    temp_path: str
) -> bool:

    print()
    print("====================================")
    print("Generating fitted audio")
    print("====================================")
    print("Target duration:", target_duration)
    print("Text:", text)

    # --------------------------------------------------------
    # STEP 1
    # Generate at normal speed
    # --------------------------------------------------------

    success = run_piper(
        text,
        temp_path,
        1.0
    )

    if not success:
        return False

    normal_duration = get_wav_duration(
        temp_path
    )

    print(
        f"Normal duration: "
        f"{normal_duration:.3f}s"
    )

    # --------------------------------------------------------
    # STEP 2
    # Already close enough
    # --------------------------------------------------------

    if (
        abs(normal_duration - target_duration)
        <= DURATION_TOLERANCE
    ):

        shutil.copyfile(
            temp_path,
            output_path
        )

        print("No speed adjustment required.")

        return True

    # --------------------------------------------------------
    # STEP 3
    # Calculate Piper length scale
    #
    # Approximation:
    #
    # new_scale =
    # normal_duration / target_duration
    #
    # Example:
    #
    # normal = 5.5 sec
    # target = 4.8 sec
    #
    # scale = 5.5 / 4.8
    #       = 1.145
    #
    # BUT:
    # Piper length_scale > 1 makes speech slower.
    #
    # Therefore we use:
    #
    # target / normal
    #
    # --------------------------------------------------------

    length_scale = (
        target_duration / normal_duration
    )

    # Clamp to avoid unnatural speech.
    length_scale = max(
        MIN_LENGTH_SCALE,
        min(MAX_LENGTH_SCALE, length_scale)
    )

    print(
        f"Calculated length scale: "
        f"{length_scale:.3f}"
    )

    # --------------------------------------------------------
    # STEP 4
    # Regenerate with calculated speed
    # --------------------------------------------------------

    adjusted_temp = temp_path + ".adjusted.wav"

    if os.path.exists(adjusted_temp):
        os.remove(adjusted_temp)

    success = run_piper(
        text,
        adjusted_temp,
        length_scale
    )

    if not success:
        return False

    adjusted_duration = get_wav_duration(
        adjusted_temp
    )

    print(
        f"Adjusted duration: "
        f"{adjusted_duration:.3f}s"
    )

    # --------------------------------------------------------
    # STEP 5
    # If speech is still longer than target,
    # we cannot solve that with silence.
    #
    # Try one more calculation.
    # --------------------------------------------------------

    if adjusted_duration > target_duration:

        correction_scale = (
            adjusted_duration
            / target_duration
        )

        new_scale = (
            length_scale
            * correction_scale
        )

        new_scale = max(
            MIN_LENGTH_SCALE,
            min(MAX_LENGTH_SCALE, new_scale)
        )

        print(
            f"Second adjustment scale: "
            f"{new_scale:.3f}"
        )

        second_temp = (
            temp_path
            + ".second.wav"
        )

        if os.path.exists(second_temp):
            os.remove(second_temp)

        success = run_piper(
            text,
            second_temp,
            new_scale
        )

        if success:

            adjusted_temp = second_temp

            adjusted_duration = (
                get_wav_duration(
                    adjusted_temp
                )
            )

            print(
                f"Second adjusted duration: "
                f"{adjusted_duration:.3f}s"
            )

    # --------------------------------------------------------
    # STEP 6
    # Pad with silence if speech is shorter
    # --------------------------------------------------------

    final_duration = get_wav_duration(
        adjusted_temp
    )

    if final_duration < target_duration:

        print(
            f"Adding silence: "
            f"{target_duration - final_duration:.3f}s"
        )

        add_silence_to_wav(
            adjusted_temp,
            output_path,
            target_duration
        )

    else:

        # Speech is still slightly longer than
        # target. Don't cut speech abruptly.
        shutil.copyfile(
            adjusted_temp,
            output_path
        )

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    if os.path.exists(temp_path):
        os.remove(temp_path)

    if os.path.exists(adjusted_temp):
        os.remove(adjusted_temp)

    final_actual_duration = get_wav_duration(
        output_path
    )

    print(
        f"FINAL duration: "
        f"{final_actual_duration:.3f}s"
    )

    return True


# ============================================================
# GENERATE ALL AUDIO
# ============================================================

def generate_all_audio(
    texts: list[str],
    durations: list[float],
    job_id: str
):

    job_dir = os.path.join(
        OUTPUT_DIR,
        job_id
    )

    os.makedirs(
        job_dir,
        exist_ok=True
    )

    print()
    print("====================================")
    print("STARTING SPEECH GENERATION")
    print("====================================")
    print("Job ID:", job_id)
    print("Number of texts:", len(texts))

    generated_files = []

    for index, (text, target_duration) in enumerate(
        zip(texts, durations)
    ):

        if not text.strip():
            continue

        file_name = f"{index + 1:03d}.wav"

        output_path = os.path.join(
            job_dir,
            file_name
        )

        temp_path = os.path.join(
            job_dir,
            f"{index + 1:03d}_temp.wav"
        )

        print()
        print(
            f"========== SEGMENT {index + 1} =========="
        )

        success = generate_fitted_audio(
            text=text,
            target_duration=target_duration,
            output_path=output_path,
            temp_path=temp_path
        )

        if success:

            generated_files.append({
                "file": file_name,
                "duration": get_wav_duration(
                    output_path
                )
            })

        else:

            print(
                f"FAILED segment {index + 1}"
            )

    print()
    print("====================================")
    print("SPEECH GENERATION COMPLETED")
    print("====================================")
    print("Job ID:", job_id)

    for item in generated_files:

        print(
            item["file"],
            "->",
            f"{item['duration']:.3f}s"
        )

    print("====================================")


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def health():

    return {
        "status": "running"
    }


# ============================================================
# GENERATE SPEECH
# ============================================================

@app.post("/speak")
async def speak(
    req: SpeechRequest,
    background_tasks: BackgroundTasks
):

    # --------------------------------------------------------
    # Validate texts
    # --------------------------------------------------------

    if not req.texts:

        raise HTTPException(
            status_code=400,
            detail="Texts cannot be empty"
        )

    # --------------------------------------------------------
    # Validate durations
    # --------------------------------------------------------

    if not req.durations:

        raise HTTPException(
            status_code=400,
            detail="Durations cannot be empty"
        )

    if len(req.texts) != len(req.durations):

        raise HTTPException(
            status_code=400,
            detail=(
                "texts and durations must "
                "have the same number of items"
            )
        )

    # --------------------------------------------------------
    # Validate durations
    # --------------------------------------------------------

    for index, duration in enumerate(
        req.durations
    ):

        if duration <= 0:

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Duration at index {index} "
                    f"must be greater than 0"
                )
            )

    # --------------------------------------------------------
    # Remove empty texts
    #
    # Keep duration aligned with text.
    # --------------------------------------------------------

    cleaned_texts = []
    cleaned_durations = []

    for text, duration in zip(
        req.texts,
        req.durations
    ):

        if text.strip():

            cleaned_texts.append(
                text.strip()
            )

            cleaned_durations.append(
                duration
            )

    if not cleaned_texts:

        raise HTTPException(
            status_code=400,
            detail="At least one non-empty text is required"
        )

    # --------------------------------------------------------
    # Create job ID
    # --------------------------------------------------------

    job_id = str(
        uuid.uuid4()
    )

    # --------------------------------------------------------
    # Start background generation
    # --------------------------------------------------------

    background_tasks.add_task(
        generate_all_audio,
        cleaned_texts,
        cleaned_durations,
        job_id
    )

    return {
        "message": "audio generation started",
        "job_id": job_id,
        "count": len(cleaned_texts),
        "audio_base_url": (
            f"/audio/{job_id}"
        )
    }


# ============================================================
# GET AUDIO
# ============================================================

@app.get("/audio/{job_id}/{file_name}")
async def get_audio(
    job_id: str,
    file_name: str
):

    # --------------------------------------------------------
    # Prevent path traversal
    # --------------------------------------------------------

    if (
        "/" in job_id
        or "\\" in job_id
        or "/" in file_name
        or "\\" in file_name
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid file name"
        )

    file_path = os.path.join(
        OUTPUT_DIR,
        job_id,
        file_name
    )

    # --------------------------------------------------------
    # Still processing
    # --------------------------------------------------------

    if not os.path.exists(file_path):

        return {
            "status": "processing",
            "job_id": job_id,
            "file": file_name
        }

    # --------------------------------------------------------
    # Return WAV
    # --------------------------------------------------------

    return FileResponse(
        file_path,
        media_type="audio/wav",
        filename=file_name
    )