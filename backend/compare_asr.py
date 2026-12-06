
import os
import csv
import gc
import time

import whisper
from faster_whisper import WhisperModel

from backend.command_processor import CommandProcessor
from backend.voice_evaluator import calculate_wer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

AUDIO_DIR = "data/voice_test"
OUTPUT_FILE = "data/voice_test/asr_comparison.csv"

SAMPLES = [
    ("sample_01.wav", "Open the lid", "OPEN"),
    ("sample_02.wav", "Close the lid", "CLOSE"),
    ("sample_03.wav", "What is the status", "STATUS"),
    ("sample_04.wav", "Identify the waste", "IDENTIFY"),
    ("sample_05.wav", "Is the bin full", "STATUS"),
    ("sample_06.wav", "Open the dustbin", "OPEN"),
    ("sample_07.wav", "Close the dustbin", "CLOSE"),
    ("sample_08.wav", "Tell me the last waste detected", "LAST_WASTE"),
    ("sample_09.wav", "What type of waste is this", "IDENTIFY"),
    ("sample_10.wav", "Check the bin status", "STATUS"),
]

MODELS = ["base.en", "small.en"]


# --------------------------------------------------
# TRANSCRIPTION FUNCTIONS
# --------------------------------------------------

def transcribe_openai_whisper(model, audio_path):

    start = time.perf_counter()

    result = model.transcribe(
        audio_path,
        language="en",
        fp16=False,
        beam_size=3,
        condition_on_previous_text=False,
        temperature=0.0
    )

    elapsed = time.perf_counter() - start

    return result["text"].strip(), elapsed


def transcribe_faster_whisper(model, audio_path):

    start = time.perf_counter()

    segments, info = model.transcribe(
        audio_path,
        language="en",
        beam_size=3,
        condition_on_previous_text=False,
        vad_filter=False,
        temperature=0.0
    )

    transcript = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    elapsed = time.perf_counter() - start

    return transcript, elapsed


# --------------------------------------------------
# EVALUATE ONE MODEL
# --------------------------------------------------

def evaluate_model(
    engine_name,
    model_name,
    model,
    transcription_function,
    command_processor,
    results
):

    print("\n" + "=" * 65)
    print(f"ENGINE: {engine_name} | MODEL: {model_name}")
    print("=" * 65)

    total_wer = 0
    correct_commands = 0
    total_time = 0

    for filename, reference, expected_command in SAMPLES:

        audio_path = os.path.join(AUDIO_DIR, filename)

        if not os.path.exists(audio_path):
            print(f"Missing recording: {audio_path}")
            continue

        transcript, elapsed = transcription_function(
            model,
            audio_path
        )

        wer_result = calculate_wer(
            reference,
            transcript
        )

        command_result = command_processor.process(
            transcript
        )

        detected_command = (
            command_result["command"]
            if command_result
            else "UNKNOWN"
        )

        is_correct = detected_command == expected_command

        if is_correct:
            correct_commands += 1

        total_wer += wer_result["wer"]
        total_time += elapsed

        row = {
            "engine": engine_name,
            "model": model_name,
            "filename": filename,
            "reference": reference,
            "transcript": transcript,
            "wer_percentage": round(
                wer_result["wer_percentage"], 2
            ),
            "substitutions": wer_result["substitutions"],
            "deletions": wer_result["deletions"],
            "insertions": wer_result["insertions"],
            "transcription_time": round(elapsed, 3),
            "expected_command": expected_command,
            "detected_command": detected_command,
            "command_correct": is_correct,
            "similarity": (
                round(command_result["similarity"], 4)
                if command_result else 0
            ),
            "match_type": (
                command_result["match_type"]
                if command_result else "NONE"
            )
        }

        results.append(row)

        print(f"\nRecording: {filename}")
        print(f"Reference: {reference}")
        print(f"Recognized: {transcript}")
        print(f"WER: {row['wer_percentage']}%")
        print(f"Expected: {expected_command}")
        print(f"Detected: {detected_command}")
        print(f"Correct command: {is_correct}")
        print(f"Transcription time: {elapsed:.3f} seconds")

    total_samples = len(SAMPLES)

    print("\nMODEL SUMMARY")
    print("-" * 40)
    print(f"Average WER: {total_wer / total_samples * 100:.2f}%")
    print(
        f"Command accuracy: "
        f"{correct_commands}/{total_samples} "
        f"({correct_commands / total_samples * 100:.2f}%)"
    )
    print(f"Total transcription time: {total_time:.3f} seconds")
    print(f"Average transcription time: {total_time / total_samples:.3f} seconds")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    os.makedirs(AUDIO_DIR, exist_ok=True)

    for filename, _, _ in SAMPLES:
        if not os.path.exists(os.path.join(AUDIO_DIR, filename)):
            print(f"Missing recording: {filename}")
            return

    results = []

    print("\nSMARTBIN AI - ASR MODEL COMPARISON")
    print("Four configurations will be tested.")
    print("Device: CPU")
    print("Language: English")

    # Load semantic command processor once.
    print("\nLoading SmartBin command processor...")
    command_processor = CommandProcessor()

    # --------------------------------------------------
    # OPENAI WHISPER
    # --------------------------------------------------

    for model_name in MODELS:

        print(f"\nLoading OpenAI Whisper: {model_name}")
        load_start = time.perf_counter()

        model = whisper.load_model(
            model_name,
            device="cpu"
        )

        load_time = time.perf_counter() - load_start
        print(f"Model loading time: {load_time:.2f} seconds")

        evaluate_model(
            "OpenAI Whisper",
            model_name,
            model,
            transcribe_openai_whisper,
            command_processor,
            results
        )

        del model
        gc.collect()

    # --------------------------------------------------
    # FASTER WHISPER
    # --------------------------------------------------

    for model_name in MODELS:

        print(f"\nLoading Faster-Whisper: {model_name}")
        load_start = time.perf_counter()

        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=6,
            num_workers=1
        )

        load_time = time.perf_counter() - load_start
        print(f"Model loading time: {load_time:.2f} seconds")

        evaluate_model(
            "Faster-Whisper",
            model_name,
            model,
            transcribe_faster_whisper,
            command_processor,
            results
        )

        del model
        gc.collect()

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    if not results:
        print("No results were generated.")
        return

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETED")
    print("=" * 65)
    print(f"Total tests: {len(results)}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
