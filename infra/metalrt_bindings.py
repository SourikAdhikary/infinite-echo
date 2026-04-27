"""
metalrt_bindings.py
Python ctypes wrapper for RunAnywhere MetalRT inference engine.

MetalRT is a closed-source C++ library (libmetalrt.dylib) that provides
direct Metal GPU inference for LLMs, STT, and TTS on Apple Silicon.

This module maps the C API declared in metalrt_c_api.h to Python
functions using the ctypes standard library. No external dependencies.

WARNING: MetalRT is proprietary software distributed by RunAnywhere, Inc.
You must install it separately via RCLI or GitHub Releases before this
module can function.

Source: https://github.com/RunanywhereAI/metalrt-binaries
License: Proprietary (RunAnywhere, Inc.)

Author: Infinite Echo Team
Date: 2026-04-26
"""

import ctypes
import os
import platform
import sys
from pathlib import Path
from typing import Optional, List, Iterator

# ---------------------------------------------------------------------------
# 1. DYLIB DISCOVERY
# ---------------------------------------------------------------------------

METALRT_DEFAULT_PATHS = [
    # RCLI installation directory
    Path.home() / "Library" / "RCLI" / "engines" / "libmetalrt.dylib",
    # Current working directory
    Path.cwd() / "libmetalrt.dylib",
    # Standard lib paths
    Path("/usr/local/lib/libmetalrt.dylib"),
    Path("/opt/homebrew/lib/libmetalrt.dylib"),
]


def _find_dylib() -> Path:
    """Locate libmetalrt.dylib in known installation paths."""
    for p in METALRT_DEFAULT_PATHS:
        if p.exists():
            return p
    raise RuntimeError(
        "libmetalrt.dylib not found. Install MetalRT via:\n"
        "  rcli setup  OR  download from:\n"
        "  https://github.com/RunanywhereAI/metalrt-binaries/releases"
    )


# ---------------------------------------------------------------------------
# 2. C TYPE DEFINITIONS (mirroring metalrt_c_api.h)
# ---------------------------------------------------------------------------

# Opaque handle types
class MetalRTDevice(ctypes.Structure):
    """Opaque handle to a Metal GPU device."""
    pass


class MetalRTModel(ctypes.Structure):
    """Opaque handle to a loaded model."""
    pass


class MetalRTSession(ctypes.Structure):
    """Opaque handle to an inference session."""
    pass


# Enums (mapped to ctypes.c_int)
class ModelType:
    LLM = 0
    STT = 1
    TTS = 2


class QuantType:
    Q4_0 = 0
    Q4_1 = 1
    Q8_0 = 2
    F16 = 3


# ---------------------------------------------------------------------------
# 3. EXCEPTION HANDLING
# ---------------------------------------------------------------------------

class MetalRTError(Exception):
    """Raised when the MetalRT C API returns a non-zero error code."""
    pass


def _check_rc(rc: int, msg: str = "MetalRT API call failed") -> None:
    if rc != 0:
        raise MetalRTError(f"{msg} (rc={rc})")


# ---------------------------------------------------------------------------
# 4. LOW-LEVEL BINDING CLASS
# ---------------------------------------------------------------------------

class MetalRTLibrary:
    """
    Thin ctypes wrapper around libmetalrt.dylib.

    Maps the C functions we expect to exist based on the published C header.
    NOTE: The exact signatures may differ from the actual dylib. This is a
    SKELETON that will be adjusted after inspecting the real metalrt_c_api.h.
    """

    def __init__(self, dylib_path: Optional[Path] = None):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError(
                "MetalRT only supports Apple Silicon (arm64) macOS."
            )

        path = dylib_path or _find_dylib()
        self._lib = ctypes.CDLL(str(path))

        # --- Device enumeration ---
        self._lib.metalrt_device_count.restype = ctypes.c_int
        self._lib.metalrt_device_count.argtypes = []

        self._lib.metalrt_device_get.restype = ctypes.POINTER(MetalRTDevice)
        self._lib.metalrt_device_get.argtypes = [ctypes.c_int]

        self._lib.metalrt_device_name.restype = ctypes.c_char_p
        self._lib.metalrt_device_name.argtypes = [ctypes.POINTER(MetalRTDevice)]

        # --- Model loading ---
        self._lib.metalrt_model_load.restype = ctypes.POINTER(MetalRTModel)
        self._lib.metalrt_model_load.argtypes = [
            ctypes.POINTER(MetalRTDevice),
            ctypes.c_char_p,       # path to model weights
            ctypes.c_int,          # model_type (ModelType)
            ctypes.c_int,          # quant_type (QuantType)
        ]

        self._lib.metalrt_model_free.restype = None
        self._lib.metalrt_model_free.argtypes = [ctypes.POINTER(MetalRTModel)]

        # --- LLM inference ---
        self._lib.metalrt_llm_generate.restype = ctypes.c_int
        self._lib.metalrt_llm_generate.argtypes = [
            ctypes.POINTER(MetalRTModel),
            ctypes.c_char_p,       # prompt
            ctypes.c_char_p,       # output buffer
            ctypes.c_size_t,       # output buffer size
            ctypes.c_float,        # temperature
            ctypes.c_int,          # max_tokens
        ]

        # --- STT inference ---
        self._lib.metalrt_stt_transcribe.restype = ctypes.c_int
        self._lib.metalrt_stt_transcribe.argtypes = [
            ctypes.POINTER(MetalRTModel),
            ctypes.POINTER(ctypes.c_float),  # audio samples (float32)
            ctypes.c_size_t,                 # sample count
            ctypes.c_char_p,                 # output buffer
            ctypes.c_size_t,                 # output buffer size
        ]

        # --- TTS inference ---
        self._lib.metalrt_tts_synthesize.restype = ctypes.c_int
        self._lib.metalrt_tts_synthesize.argtypes = [
            ctypes.POINTER(MetalRTModel),
            ctypes.c_char_p,                 # text to speak
            ctypes.POINTER(ctypes.c_float),  # output audio buffer
            ctypes.c_size_t,                 # output buffer size (in samples)
            ctypes.c_float,                  # speed (1.0 = normal)
        ]

    # ------------------------------------------------------------------
    # Public low-level API
    # ------------------------------------------------------------------

    def device_count(self) -> int:
        return int(self._lib.metalrt_device_count())

    def device_name(self, index: int = 0) -> str:
        dev = self._lib.metalrt_device_get(index)
        if not dev:
            raise MetalRTError(f"Device index {index} not found")
        name = self._lib.metalrt_device_name(dev)
        return name.decode("utf-8") if name else "unknown"

    def model_load(
        self,
        device_idx: int,
        model_path: str,
        model_type: int,
        quant_type: int = QuantType.Q4_0,
    ) -> ctypes.POINTER(MetalRTModel):
        dev = self._lib.metalrt_device_get(device_idx)
        if not dev:
            raise MetalRTError(f"Device {device_idx} not found")
        model = self._lib.metalrt_model_load(
            dev,
            model_path.encode("utf-8"),
            model_type,
            quant_type,
        )
        if not model:
            raise MetalRTError(f"Failed to load model from {model_path}")
        return model

    def model_free(self, model: ctypes.POINTER(MetalRTModel)) -> None:
        self._lib.metalrt_model_free(model)

    def llm_generate(
        self,
        model: ctypes.POINTER(MetalRTModel),
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 256,
        output_buf_size: int = 4096,
    ) -> str:
        out_buf = ctypes.create_string_buffer(output_buf_size)
        rc = self._lib.metalrt_llm_generate(
            model,
            prompt.encode("utf-8"),
            out_buf,
            output_buf_size,
            temperature,
            max_tokens,
        )
        _check_rc(rc, "llm_generate failed")
        return out_buf.value.decode("utf-8", errors="replace")

    def stt_transcribe(
        self,
        model: ctypes.POINTER(MetalRTModel),
        audio_samples: List[float],
        output_buf_size: int = 4096,
    ) -> str:
        sample_count = len(audio_samples)
        samples_arr = (ctypes.c_float * sample_count)(*audio_samples)
        out_buf = ctypes.create_string_buffer(output_buf_size)
        rc = self._lib.metalrt_stt_transcribe(
            model,
            samples_arr,
            sample_count,
            out_buf,
            output_buf_size,
        )
        _check_rc(rc, "stt_transcribe failed")
        return out_buf.value.decode("utf-8", errors="replace")

    def tts_synthesize(
        self,
        model: ctypes.POINTER(MetalRTModel),
        text: str,
        max_samples: int = 48000 * 10,  # 10s at 48kHz
        speed: float = 1.0,
    ) -> List[float]:
        out_buf = (ctypes.c_float * max_samples)()
        rc = self._lib.metalrt_tts_synthesize(
            model,
            text.encode("utf-8"),
            out_buf,
            max_samples,
            speed,
        )
        _check_rc(rc, "tts_synthesize failed")
        # The C API should return the actual sample count via rc or out param.
        # For now we return the whole buffer; real impl will slice correctly.
        return list(out_buf)


# ---------------------------------------------------------------------------
# 5. HIGH-LEVEL MANAGER (stateful, Pythonic)
# ---------------------------------------------------------------------------

class MetalRTManager:
    """
    High-level manager for MetalRT inference.

    Handles device selection, model lifecycle, and provides async-friendly
    wrappers for STT, LLM, and TTS.
    """

    def __init__(self, dylib_path: Optional[Path] = None):
        self._lib = MetalRTLibrary(dylib_path)
        self._models: dict[str, ctypes.POINTER(MetalRTModel)] = {}

    @property
    def device_count(self) -> int:
        return self._lib.device_count()

    def device_name(self, idx: int = 0) -> str:
        return self._lib.device_name(idx)

    def load_model(
        self,
        name: str,
        model_path: str,
        model_type: str,  # "llm" | "stt" | "tts"
        device_idx: int = 0,
        quant: str = "q4_0",
    ) -> None:
        """Load a model and register it under a logical name."""
        type_map = {"llm": ModelType.LLM, "stt": ModelType.STT, "tts": ModelType.TTS}
        quant_map = {"q4_0": QuantType.Q4_0, "q4_1": QuantType.Q4_1,
                     "q8_0": QuantType.Q8_0, "f16": QuantType.F16}

        if name in self._models:
            raise MetalRTError(f"Model '{name}' already loaded")

        model = self._lib.model_load(
            device_idx,
            model_path,
            type_map[model_type],
            quant_map[quant],
        )
        self._models[name] = model

    def unload_model(self, name: str) -> None:
        """Unload a model and free GPU memory."""
        if name not in self._models:
            raise MetalRTError(f"Model '{name}' not loaded")
        self._lib.model_free(self._models[name])
        del self._models[name]

    def transcribe(self, model_name: str, audio_samples: List[float]) -> str:
        """STT: audio float32 samples -> transcription text."""
        model = self._models.get(model_name)
        if not model:
            raise MetalRTError(f"STT model '{model_name}' not loaded")
        return self._lib.stt_transcribe(model, audio_samples)

    def generate(
        self,
        model_name: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> str:
        """LLM: prompt -> generated text."""
        model = self._models.get(model_name)
        if not model:
            raise MetalRTError(f"LLM model '{model_name}' not loaded")
        return self._lib.llm_generate(
            model, prompt, temperature, max_tokens
        )

    def synthesize(
        self,
        model_name: str,
        text: str,
        speed: float = 1.0,
    ) -> List[float]:
        """TTS: text -> audio float32 samples."""
        model = self._models.get(model_name)
        if not model:
            raise MetalRTError(f"TTS model '{model_name}' not loaded")
        return self._lib.tts_synthesize(model, text, speed=speed)

    def close(self) -> None:
        """Unload all models and release resources."""
        for name in list(self._models.keys()):
            self.unload_model(name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ---------------------------------------------------------------------------
# 6. SELF-TEST (runs only when executed directly)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("MetalRT Python Bindings -- Self Test")
    print("=" * 60)

    try:
        lib = MetalRTLibrary()
    except RuntimeError as e:
        print(f"SKIPPED: {e}")
        sys.exit(0)

    print(f"Devices found: {lib.device_count()}")
    for i in range(lib.device_count()):
        print(f"  [{i}] {lib.device_name(i)}")

    print("\nBinding skeleton loaded successfully.")
    print("NOTE: Model loading tests require model weights and MetalRT v0.2.1+")
