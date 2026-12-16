"""
acestep_optimizations.py
Non-invasive runtime optimizations hooked onto ACE-Step's AceStepHandler.

Optimizations (all reversible and guarded with clean fallbacks):
    1. Instruction-prefix KV cache + prompt LRU (`infer_text_embeddings`):
       Precomputes `(prefix_hidden_states, prefix_past_key_values)` for the static
       `# Instruction\\n{DEFAULT_DIT_INSTRUCTION}\\n\\n# Caption\\n` prefix and
       reuses a cloned `DynamicCache` for single-item prompts matching the prefix,
       plus an LRU cache (maxsize=16) for exact repeated prompts.
       Includes `auto_calibrate_kv_cache` so devices where cloning multi-layer
       `DynamicCache` is slower than short uncached prefill (e.g., Qwen3-0.6B on
       PyTorch MPS) automatically bypass KV-cloning and free the cached KV tensors
       while retaining the full-prompt LRU cache.
    2. Instrumental lyric embedding shortcut (`infer_lyric_embeddings`):
       Caches `embed_tokens` output for `[Instrumental]` (and repeated lyric token
       sequences) to eliminate redundant embedding lookups/transfers.
    3. Non-tiled MLX VAE decode for 30-60s tracks (`mlx_vae_chunk_size >= 1536`)
       with `mx.clear_cache()` memory release and automatic OOM fallback to
       tiled decode (`chunk_size=512` + `mx.clear_cache()`).
"""

from __future__ import annotations

from collections import OrderedDict
from functools import wraps
import time
from typing import Any, Optional

import torch

DEFAULT_DIT_INSTRUCTION_TEXT = "Fill the audio semantic mask based on the given conditions:"


def recommended_mlx_vae_chunk_size() -> int:
    """
    Choose MLX VAE decode chunk size based on host unified memory.

    On <=26 GB Macs (e.g., 16-24 GB M-series), 800 frames (~32s) allows single-pass
    decode for 30s tracks (~14.5 GB peak, saving ~2s) while keeping 60s tracks
    (1500 frames) in 2-chunk tiled decode (~12 GB) instead of exceeding physical RAM.
    On >26 GB Macs, returns 1536 (single-pass up to 61.4s).
    """
    try:
        import psutil
        total_bytes = int(psutil.virtual_memory().total)
        if total_bytes <= 26 * (1024 ** 3):
            return 800
    except Exception:
        pass
    return 1536


def _get_default_instruction() -> str:
    try:
        from acestep.constants import DEFAULT_DIT_INSTRUCTION
        return str(DEFAULT_DIT_INSTRUCTION)
    except Exception:
        return DEFAULT_DIT_INSTRUCTION_TEXT


def _flatten_to_int_list(val: Any) -> list[int]:
    """Flatten nested tensors/lists/tuples into a flat list of Python ints."""
    if isinstance(val, torch.Tensor):
        return [int(x) for x in val.detach().reshape(-1).tolist()]
    if isinstance(val, (list, tuple)):
        out: list[int] = []
        for item in val:
            out.extend(_flatten_to_int_list(item))
        return out
    return [int(val)]


def _sync_torch_device(device: torch.device) -> None:
    try:
        if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        elif device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
    except Exception:
        pass


def _clone_dynamic_cache(prefix_kv: Any) -> Any:
    """Create a fresh DynamicCache cloning keys/values per layer so suffix eval does not mutate cached prefix."""
    from transformers import DynamicCache

    cloned = DynamicCache()
    if hasattr(prefix_kv, "layers"):
        for idx, layer in enumerate(prefix_kv.layers):
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None or v is None:
                raise RuntimeError("DynamicCache layer has uninitialized keys/values")
            cloned.update(k.clone(), v.clone(), idx)
        return cloned

    if hasattr(prefix_kv, "key_cache") and hasattr(prefix_kv, "value_cache"):
        for idx, (k, v) in enumerate(zip(prefix_kv.key_cache, prefix_kv.value_cache)):
            cloned.update(k.clone(), v.clone(), idx)
        return cloned

    for idx, (k, v) in enumerate(prefix_kv):
        cloned.update(k.clone(), v.clone(), idx)
    return cloned


def _kv_layer_count(prefix_kv: Any) -> int:
    if hasattr(prefix_kv, "layers"):
        return len(prefix_kv.layers)
    if hasattr(prefix_kv, "key_cache"):
        return len(prefix_kv.key_cache)
    try:
        return len(prefix_kv)
    except Exception:
        return 0


def _tokenize_prefix(tokenizer: Any, prefix_text: str) -> Optional[torch.Tensor]:
    """Tokenize static instruction prefix without appending trailing EOS token."""
    if tokenizer is None:
        return None
    try:
        out = tokenizer(prefix_text, add_special_tokens=False, return_tensors="pt")
        ids = out.input_ids if hasattr(out, "input_ids") else out["input_ids"]
    except TypeError:
        out = tokenizer(prefix_text, return_tensors="pt")
        ids = out.input_ids if hasattr(out, "input_ids") else out["input_ids"]
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None and ids.ndim == 2 and ids.shape[1] > 1 and int(ids[0, -1].item()) == int(eos_id):
            ids = ids[:, :-1]
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    return ids


def _encoder_device(text_encoder: Any, fallback_device: torch.device) -> torch.device:
    try:
        return next(text_encoder.parameters()).device
    except Exception:
        return fallback_device


class _InstructionPrefixCache:
    """Manages cached prefix hidden states + KV cache and full-prompt LRU."""

    def __init__(
        self,
        handler: Any,
        instruction_text: Optional[str] = None,
        lru_maxsize: int = 16,
        enable_kv_cache: bool = True,
        auto_calibrate_kv_cache: bool = True,
    ):
        self.handler = handler
        instr = instruction_text or _get_default_instruction()
        if hasattr(handler, "_format_instruction"):
            try:
                instr = handler._format_instruction(instr)
            except Exception:
                pass
        if not instr.endswith(":"):
            instr = instr + ":"
        self.prefix_text = f"# Instruction\n{instr}\n\n# Caption\n"
        self.prefix_ids_cpu: Optional[torch.Tensor] = _tokenize_prefix(
            getattr(handler, "text_tokenizer", None),
            self.prefix_text,
        )
        self._prefix_device: Optional[torch.device] = None
        self._prefix_hidden: Optional[torch.Tensor] = None
        self._prefix_kv: Any = None
        self._enable_kv_cache = bool(enable_kv_cache)
        self._auto_calibrate = bool(auto_calibrate_kv_cache)
        self._calibrated = False
        self._kv_bypassed = not self._enable_kv_cache
        self._lru: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        self._lru_maxsize = max(1, int(lru_maxsize))

    def _calibrate_kv_speed(
        self,
        text_encoder: Any,
        enc_dev: torch.device,
        p_ids: torch.Tensor,
        stats: Optional[dict[str, Any]] = None,
    ) -> None:
        """Compare uncached forward vs cloned-KV suffix forward on real multi-layer models."""
        if self._calibrated or not self._auto_calibrate:
            return
        self._calibrated = True
        if self._prefix_kv is None or _kv_layer_count(self._prefix_kv) < 4:
            return

        try:
            dummy_suffix = p_ids[:, : min(8, int(p_ids.shape[1]))]
            full_probe = torch.cat([p_ids, dummy_suffix], dim=1)
            with torch.inference_mode():
                # Warmup one full pass and one cached pass
                _ = text_encoder(input_ids=full_probe, use_cache=False)
                _sync_torch_device(enc_dev)
                t0 = time.perf_counter()
                _ = text_encoder(input_ids=full_probe, use_cache=False)
                _sync_torch_device(enc_dev)
                t_uncached = time.perf_counter() - t0

                cloned = _clone_dynamic_cache(self._prefix_kv)
                t1 = time.perf_counter()
                _ = text_encoder(input_ids=dummy_suffix, past_key_values=cloned, use_cache=False)
                _sync_torch_device(enc_dev)
                t_cached = time.perf_counter() - t1

            if t_cached >= t_uncached * 0.95:
                self._kv_bypassed = True
                self._prefix_kv = None
                self._prefix_hidden = None
                if stats is not None:
                    stats["kv_cache_calibrated_bypassed"] = True
                    stats["kv_cache_active"] = False
                    stats["kv_calib_uncached_ms"] = round(t_uncached * 1000.0, 2)
                    stats["kv_calib_cached_ms"] = round(t_cached * 1000.0, 2)
            else:
                if stats is not None:
                    stats["kv_cache_calibrated_bypassed"] = False
                    stats["kv_cache_active"] = True
                    stats["kv_calib_uncached_ms"] = round(t_uncached * 1000.0, 2)
                    stats["kv_calib_cached_ms"] = round(t_cached * 1000.0, 2)
        except Exception:
            pass

    def warm_prefix(
        self,
        target_device: Optional[torch.device] = None,
        stats: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Compute and cache prefix hidden states + past_key_values on text_encoder's device."""
        if self._kv_bypassed or not self._enable_kv_cache:
            return False
        text_encoder = getattr(self.handler, "text_encoder", None)
        if text_encoder is None:
            return False
        if self.prefix_ids_cpu is None:
            self.prefix_ids_cpu = _tokenize_prefix(
                getattr(self.handler, "text_tokenizer", None),
                self.prefix_text,
            )
        if self.prefix_ids_cpu is None or self.prefix_ids_cpu.shape[1] == 0:
            return False

        dev = target_device or _encoder_device(text_encoder, torch.device("cpu"))
        if (
            self._prefix_hidden is not None
            and self._prefix_kv is not None
            and self._prefix_device == dev
        ):
            return True

        p_ids = self.prefix_ids_cpu.to(dev)
        with torch.inference_mode():
            out = text_encoder(input_ids=p_ids, use_cache=True)
        pkv = getattr(out, "past_key_values", None)
        hidden = getattr(out, "last_hidden_state", None)
        if pkv is None or hidden is None:
            return False
        self._prefix_hidden = hidden.detach()
        self._prefix_kv = pkv
        self._prefix_device = dev

        self._calibrate_kv_speed(text_encoder, dev, p_ids, stats=stats)
        if self._kv_bypassed:
            return False
        return True

    def get_lru(self, key: tuple[int, ...], device: torch.device) -> Optional[torch.Tensor]:
        cached = self._lru.get(key)
        if cached is None:
            return None
        self._lru.move_to_end(key)
        return cached.to(device=device).clone()

    def put_lru(self, key: tuple[int, ...], tensor: torch.Tensor) -> None:
        self._lru[key] = tensor.detach().cpu()
        self._lru.move_to_end(key)
        while len(self._lru) > self._lru_maxsize:
            self._lru.popitem(last=False)

    def infer_with_cache(
        self,
        text_token_idss: torch.Tensor,
        orig_fn: Any,
        stats: dict[str, Any],
    ) -> torch.Tensor:
        if self._kv_bypassed or not self._enable_kv_cache:
            stats["text_fallbacks"] += 1
            return orig_fn(text_token_idss)

        if not isinstance(text_token_idss, torch.Tensor) or text_token_idss.ndim != 2 or text_token_idss.shape[0] != 1:
            stats["text_fallbacks"] += 1
            return orig_fn(text_token_idss)

        key = tuple(int(x) for x in text_token_idss[0].tolist())
        cached = self.get_lru(key, text_token_idss.device)
        if cached is not None:
            stats["text_lru_hits"] += 1
            return cached

        text_encoder = getattr(self.handler, "text_encoder", None)
        if text_encoder is None:
            stats["text_fallbacks"] += 1
            return orig_fn(text_token_idss)

        try:
            enc_dev = _encoder_device(text_encoder, text_token_idss.device)
            if not self.warm_prefix(target_device=enc_dev, stats=stats) or self.prefix_ids_cpu is None:
                stats["text_fallbacks"] += 1
                result = orig_fn(text_token_idss)
                self.put_lru(key, result)
                return result

            prefix_len = int(self.prefix_ids_cpu.shape[1])
            seq_len = int(text_token_idss.shape[1])
            if seq_len <= prefix_len:
                stats["text_fallbacks"] += 1
                result = orig_fn(text_token_idss)
                self.put_lru(key, result)
                return result

            prefix_on_input_dev = self.prefix_ids_cpu.to(text_token_idss.device)
            if not torch.equal(text_token_idss[:, :prefix_len], prefix_on_input_dev):
                stats["text_prefix_mismatches"] += 1
                result = orig_fn(text_token_idss)
                self.put_lru(key, result)
                return result

            suffix_ids = text_token_idss[:, prefix_len:].to(enc_dev)
            cloned_kv = _clone_dynamic_cache(self._prefix_kv)
            with torch.inference_mode():
                suffix_out = text_encoder(
                    input_ids=suffix_ids,
                    past_key_values=cloned_kv,
                    use_cache=False,
                )
            suffix_hidden = suffix_out.last_hidden_state
            full_hidden = torch.cat([self._prefix_hidden, suffix_hidden], dim=1)
            if full_hidden.device != text_token_idss.device:
                full_hidden = full_hidden.to(text_token_idss.device)

            stats["text_prefix_hits"] += 1
            self.put_lru(key, full_hidden)
            return full_hidden
        except Exception:
            stats["text_errors"] += 1
            result = orig_fn(text_token_idss)
            return result


def install_acestep_optimizations(
    dit_handler: Any,
    *,
    enable_prefix_cache: bool = True,
    enable_prefix_kv_cache: Optional[bool] = None,
    auto_calibrate_kv_cache: bool = True,
    enable_instrumental_shortcut: bool = True,
    enable_non_tiled_vae: bool = True,
    vae_chunk_size: int = 1536,
    vae_fallback_chunk_size: int = 512,
    lru_maxsize: int = 16,
) -> dict[str, Any]:
    """
    Install ACE-Step runtime optimizations on an initialized `AceStepHandler` instance.

    Safe to call multiple times (idempotent) and safe when sub-components are mocked.
    Returns an optimization stats/state dict also attached at `dit_handler._ie_opt_stats`.
    """
    if dit_handler is None:
        return {}

    if getattr(dit_handler, "_ie_acestep_opt_installed", False):
        return getattr(dit_handler, "_ie_opt_stats", {})

    kv_enabled = enable_prefix_cache if enable_prefix_kv_cache is None else bool(enable_prefix_kv_cache)

    stats: dict[str, Any] = {
        "prefix_cache_enabled": bool(enable_prefix_cache),
        "kv_cache_active": bool(enable_prefix_cache and kv_enabled),
        "kv_cache_calibrated_bypassed": False,
        "instrumental_shortcut_enabled": bool(enable_instrumental_shortcut),
        "non_tiled_vae_enabled": bool(enable_non_tiled_vae),
        "text_lru_hits": 0,
        "text_prefix_hits": 0,
        "text_prefix_mismatches": 0,
        "text_fallbacks": 0,
        "text_errors": 0,
        "lyric_cache_hits": 0,
        "lyric_misses": 0,
        "instrumental_shortcut_hits": 0,
        "vae_single_calls": 0,
        "vae_non_tiled_calls": 0,
        "vae_oom_fallbacks": 0,
        "original_mlx_vae_chunk_size": getattr(dit_handler, "mlx_vae_chunk_size", 512),
    }

    originals: dict[str, Any] = {}

    # 1. Instruction-prefix KV cache + prompt LRU on infer_text_embeddings
    if enable_prefix_cache and hasattr(dit_handler, "infer_text_embeddings"):
        orig_infer_text = dit_handler.infer_text_embeddings
        originals["infer_text_embeddings"] = orig_infer_text
        prefix_cache = _InstructionPrefixCache(
            dit_handler,
            lru_maxsize=lru_maxsize,
            enable_kv_cache=kv_enabled,
            auto_calibrate_kv_cache=auto_calibrate_kv_cache,
        )
        # Attempt eager prewarm + calibration if text_encoder is already loaded on device
        try:
            prefix_cache.warm_prefix(stats=stats)
        except Exception:
            pass

        @wraps(orig_infer_text)
        def _optimized_infer_text_embeddings(text_token_idss):
            return prefix_cache.infer_with_cache(text_token_idss, orig_infer_text, stats)

        _optimized_infer_text_embeddings._ie_opt_wrapped = True  # type: ignore[attr-defined]
        dit_handler.infer_text_embeddings = _optimized_infer_text_embeddings
        dit_handler._ie_prefix_cache = prefix_cache

    # 2. Instrumental / repeated lyric embedding cache on infer_lyric_embeddings
    if enable_instrumental_shortcut and hasattr(dit_handler, "infer_lyric_embeddings"):
        orig_infer_lyric = dit_handler.infer_lyric_embeddings
        originals["infer_lyric_embeddings"] = orig_infer_lyric
        lyric_cache: OrderedDict[tuple[tuple[int, ...], tuple[int, ...]], torch.Tensor] = OrderedDict()
        inst_token_subseq: Optional[list[int]] = None
        tok = getattr(dit_handler, "text_tokenizer", None)
        if tok is not None:
            try:
                try:
                    t_out = tok("[Instrumental]", add_special_tokens=False)
                except TypeError:
                    t_out = tok("[Instrumental]")
                raw_ids = t_out.input_ids if hasattr(t_out, "input_ids") else t_out["input_ids"]
                inst_token_subseq = _flatten_to_int_list(raw_ids)
            except Exception:
                inst_token_subseq = None

        def _is_instrumental_tokens(flat_tokens: tuple[int, ...]) -> bool:
            if not inst_token_subseq:
                return False
            n = len(inst_token_subseq)
            if len(flat_tokens) < n:
                return False
            sub = tuple(inst_token_subseq)
            for i in range(len(flat_tokens) - n + 1):
                if flat_tokens[i : i + n] == sub:
                    return True
            return False

        @wraps(orig_infer_lyric)
        def _optimized_infer_lyric_embeddings(lyric_token_ids):
            if not isinstance(lyric_token_ids, torch.Tensor) or lyric_token_ids.device.type != "cpu":
                stats["lyric_misses"] += 1
                return orig_infer_lyric(lyric_token_ids)

            flat = tuple(_flatten_to_int_list(lyric_token_ids))
            key = (flat, tuple(int(d) for d in lyric_token_ids.shape))
            cached = lyric_cache.get(key)
            if cached is not None:
                lyric_cache.move_to_end(key)
                stats["lyric_cache_hits"] += 1
                if _is_instrumental_tokens(flat):
                    stats["instrumental_shortcut_hits"] += 1
                return cached.to(device=lyric_token_ids.device).clone()

            stats["lyric_misses"] += 1
            res = orig_infer_lyric(lyric_token_ids)
            if isinstance(res, torch.Tensor):
                lyric_cache[key] = res.detach().cpu()
                lyric_cache.move_to_end(key)
                while len(lyric_cache) > max(1, int(lru_maxsize)):
                    lyric_cache.popitem(last=False)
            return res

        _optimized_infer_lyric_embeddings._ie_opt_wrapped = True  # type: ignore[attr-defined]
        dit_handler.infer_lyric_embeddings = _optimized_infer_lyric_embeddings

    # 3. Non-tiled MLX VAE decode for 30-60s tracks (1536 frames = 61.44s @ 25Hz) + OOM guard
    if enable_non_tiled_vae:
        current_chunk = int(getattr(dit_handler, "mlx_vae_chunk_size", 512) or 512)
        target_chunk = max(current_chunk, int(vae_chunk_size))
        dit_handler.mlx_vae_chunk_size = target_chunk
        stats["active_mlx_vae_chunk_size"] = target_chunk

        if hasattr(dit_handler, "_mlx_decode_single"):
            orig_mlx_decode_single = dit_handler._mlx_decode_single
            originals["_mlx_decode_single"] = orig_mlx_decode_single

            def _call_orig_decode(z_nlc: Any, decode_fn: Any) -> Any:
                if decode_fn is not None:
                    return orig_mlx_decode_single(z_nlc, decode_fn=decode_fn)
                return orig_mlx_decode_single(z_nlc)

            def _clear_caches() -> None:
                try:
                    import mlx.core as mx
                    mx.clear_cache()
                except Exception:
                    pass
                try:
                    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                        torch.mps.empty_cache()
                except Exception:
                    pass

            @wraps(orig_mlx_decode_single)
            def _guarded_mlx_decode_single(z_nlc, decode_fn=None):
                stats["vae_single_calls"] += 1
                cur_chunk = int(getattr(dit_handler, "mlx_vae_chunk_size", 512) or 512)
                n_frames = int(z_nlc.shape[1]) if hasattr(z_nlc, "shape") and len(z_nlc.shape) >= 2 else 0
                is_non_tiled = n_frames > 0 and n_frames <= cur_chunk
                if is_non_tiled:
                    stats["vae_non_tiled_calls"] += 1
                    _clear_caches()

                try:
                    out = _call_orig_decode(z_nlc, decode_fn)
                    if is_non_tiled:
                        try:
                            import mlx.core as mx
                            if isinstance(out, mx.array):
                                mx.eval(out)
                        except Exception:
                            pass
                        _clear_caches()
                    return out
                except (MemoryError, RuntimeError) as exc:
                    if cur_chunk > int(vae_fallback_chunk_size):
                        print(
                            f"[ACE-Step Opt] Non-tiled MLX VAE decode failed ({type(exc).__name__}: {exc}); "
                            f"falling back to tiled chunk_size={vae_fallback_chunk_size}"
                        )
                        dit_handler.mlx_vae_chunk_size = int(vae_fallback_chunk_size)
                        stats["active_mlx_vae_chunk_size"] = int(vae_fallback_chunk_size)
                        stats["vae_oom_fallbacks"] += 1
                        _clear_caches()
                        return _call_orig_decode(z_nlc, decode_fn)
                    raise

            _guarded_mlx_decode_single._ie_opt_wrapped = True  # type: ignore[attr-defined]
            dit_handler._mlx_decode_single = _guarded_mlx_decode_single

    dit_handler._ie_acestep_opt_originals = originals
    dit_handler._ie_opt_stats = stats
    dit_handler._ie_acestep_opt_installed = True
    return stats


def remove_acestep_optimizations(dit_handler: Any) -> None:
    """Restore original unpatched methods and chunk size on `dit_handler`."""
    if dit_handler is None or not getattr(dit_handler, "_ie_acestep_opt_installed", False):
        return
    originals = getattr(dit_handler, "_ie_acestep_opt_originals", {}) or {}
    for attr, fn in originals.items():
        setattr(dit_handler, attr, fn)
    stats = getattr(dit_handler, "_ie_opt_stats", {}) or {}
    if "original_mlx_vae_chunk_size" in stats:
        dit_handler.mlx_vae_chunk_size = stats["original_mlx_vae_chunk_size"]
    dit_handler._ie_acestep_opt_installed = False
