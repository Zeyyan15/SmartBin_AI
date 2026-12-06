
import sounddevice as sd
import webrtcvad
import collections
import queue
import threading
import time
import numpy as np

from faster_whisper import WhisperModel
from backend.command_processor import CommandProcessor


class VoiceAssistant:

    def __init__(
        self,
        sample_rate=16000,
        frame_duration=30,
        aggressiveness=1,
        silence_duration=1.2,
        max_speech_duration=8,
        on_command=None
    ):

        self.sample_rate = sample_rate
        self.frame_duration = frame_duration

        self.frame_size = int(
            sample_rate * frame_duration / 1000
        )

        self.frame_bytes = self.frame_size * 2

        self.vad = webrtcvad.Vad(aggressiveness)

        self.silence_duration = silence_duration
        self.max_speech_duration = max_speech_duration

        self.audio_queue = queue.Queue(maxsize=100)
        self.transcription_queue = queue.Queue(maxsize=3)
        self.command_queue = queue.Queue()

        self.running = False
        self.thread = None
        self.transcription_thread = None

        self.speech_buffer = []
        self.speech_started = False

        self.last_voice_time = None
        self.speech_start_time = None

        self.whisper_model = None
        self.command_processor = CommandProcessor()
        self.on_command = on_command

        self.overflow_count = 0
        self.dropped_audio_chunks = 0

    # --------------------------------------------------
    # LOAD WHISPER
    # --------------------------------------------------

    def load_asr_model(self):

        if self.whisper_model is not None:
            return

        print("\nLoading Faster Whisper model...")

        self.whisper_model = WhisperModel(
            "small.en",
            device="cpu",
            compute_type="int8",
            cpu_threads=6,
            num_workers=1
        )

        print("Faster Whisper model loaded successfully.")

    # --------------------------------------------------
    # AUDIO CALLBACK
    # --------------------------------------------------

    def audio_callback(
        self,
        indata,
        frames,
        time_info,
        status
    ):

        if status:
            self.overflow_count += 1

        audio_data = bytes(indata)

        try:
            self.audio_queue.put_nowait(audio_data)

        except queue.Full:

            try:
                self.audio_queue.get_nowait()
                self.dropped_audio_chunks += 1

            except queue.Empty:
                pass

            try:
                self.audio_queue.put_nowait(audio_data)

            except queue.Full:
                self.dropped_audio_chunks += 1

    # --------------------------------------------------
    # START ASSISTANT
    # --------------------------------------------------

    def start(self):

        if self.running:
            print("Voice assistant is already running.")
            return

        self.load_asr_model()

        try:
            device = sd.query_devices(kind="input")
            print("Microphone:", device["name"])

        except Exception as error:
            print("Could not identify microphone:", error)

        self.running = True

        self.transcription_thread = threading.Thread(
            target=self._transcription_loop,
            name="SmartBinTranscriptionWorker",
            daemon=True
        )

        self.transcription_thread.start()

        self.thread = threading.Thread(
            target=self._listen_loop,
            name="SmartBinAudioListener",
            daemon=True
        )

        self.thread.start()

        print("\nSmartBin Voice Assistant started.")
        print("Listening for commands...")

    # --------------------------------------------------
    # MICROPHONE LISTENER
    # --------------------------------------------------

    def _listen_loop(self):

        # Preserve 600 ms before speech detection.
        ring_buffer = collections.deque(maxlen=20)

        pending_audio = bytearray()

        try:

            with sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.frame_size,
                dtype="int16",
                channels=1,
                callback=self.audio_callback,
                latency="high"
            ):

                print("Microphone stream opened successfully.")

                while self.running:

                    try:
                        audio = self.audio_queue.get(
                            timeout=0.2
                        )

                    except queue.Empty:
                        continue

                    pending_audio.extend(audio)

                    # Process complete 30 ms frames.
                    while len(pending_audio) >= self.frame_bytes:

                        frame = bytes(
                            pending_audio[:self.frame_bytes]
                        )

                        del pending_audio[:self.frame_bytes]

                        try:

                            is_speech = self.vad.is_speech(
                                frame,
                                self.sample_rate
                            )

                        except Exception as error:
                            print("VAD error:", error)
                            continue

                        current_time = time.monotonic()

                        if is_speech:

                            if not self.speech_started:

                                self.speech_started = True

                                self.speech_start_time = (
                                    current_time
                                )

                                self.speech_buffer = list(
                                    ring_buffer
                                )

                                print("\nSpeech detected...")

                            self.speech_buffer.append(frame)

                            self.last_voice_time = current_time

                        else:

                            if self.speech_started:

                                self.speech_buffer.append(frame)

                                silence_elapsed = (
                                    current_time
                                    - self.last_voice_time
                                )

                                speech_elapsed = (
                                    current_time
                                    - self.speech_start_time
                                )

                                if (
                                    silence_elapsed
                                    >= self.silence_duration
                                    or speech_elapsed
                                    >= self.max_speech_duration
                                ):

                                    self._finish_speech()

                            else:

                                ring_buffer.append(frame)

        except Exception as error:

            print("Microphone error:", error)
            self.running = False

    # --------------------------------------------------
    # FINISH SPEECH RECORDING
    # --------------------------------------------------

    def _finish_speech(self):

        if not self.speech_buffer:
            self._reset_speech()
            return

        audio_data = b"".join(
            self.speech_buffer
        )

        duration = len(audio_data) / (
            self.sample_rate * 2
        )

        print("Speech ended.")
        print(f"Audio duration: {duration:.2f} seconds")

        self._reset_speech()

        audio_array = np.frombuffer(
            audio_data,
            dtype=np.int16
        ).astype(np.float32) / 32768.0

        if len(audio_array) == 0:
            return

        try:

            self.transcription_queue.put_nowait(
                audio_array
            )

        except queue.Full:

            print(
                "Transcription queue full. Recording skipped."
            )

    # --------------------------------------------------
    # TRANSCRIPTION WORKER
    # --------------------------------------------------

    def _transcription_loop(self):

        while (
            self.running
            or not self.transcription_queue.empty()
        ):

            try:

                audio_array = self.transcription_queue.get(
                    timeout=0.2
                )

            except queue.Empty:
                continue

            try:

                self._transcribe_audio(audio_array)

            finally:

                self.transcription_queue.task_done()

    # --------------------------------------------------
    # WHISPER TRANSCRIPTION
    # --------------------------------------------------

    def _transcribe_audio(self, audio_array):

        try:

            print("Recognizing speech...")

            segments, info = self.whisper_model.transcribe(
                audio_array,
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

            if not transcript:

                print("No recognizable speech found.")
                return

            print("\nRecognized text:")
            print(transcript)

            result = self.command_processor.process(
                transcript
            )

            if result is None:
                return

            print("\nCommand detected:")
            print(result["command"])

            print("Assistant response:")
            print(result["response"])

            self.command_queue.put(result)

            if self.on_command:
                self.on_command(result)

        except Exception as error:

            print("Speech recognition error:", error)

    # --------------------------------------------------
    # GET COMMAND
    # --------------------------------------------------

    def get_command(self):

        try:
            return self.command_queue.get_nowait()

        except queue.Empty:
            return None

    # --------------------------------------------------
    # RESET SPEECH STATE
    # --------------------------------------------------

    def _reset_speech(self):

        self.speech_buffer = []
        self.speech_started = False

        self.last_voice_time = None
        self.speech_start_time = None

    # --------------------------------------------------
    # STOP ASSISTANT
    # --------------------------------------------------

    def stop(self):

        self.running = False

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3)

        if (
            self.transcription_thread
            and self.transcription_thread.is_alive()
        ):

            self.transcription_thread.join(timeout=5)

        print(
            "Microphone overflow warnings:",
            self.overflow_count
        )

        print(
            "Dropped audio chunks:",
            self.dropped_audio_chunks
        )

        print("SmartBin Voice Assistant stopped.")
