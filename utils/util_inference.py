import itertools
import math
import os

import librosa
import soundfile as sf
import torch
import torch.nn.functional as F
from loguru import logger


def parse_gpuid_config(gpuid_config):
    if gpuid_config is None:
        return tuple()
    if isinstance(gpuid_config, (tuple, list)):
        return tuple(int(gpu_id) for gpu_id in gpuid_config)
    gpu_ids = []
    for token in str(gpuid_config).split(","):
        token = token.strip()
        if token:
            gpu_ids.append(int(token))
    return tuple(gpu_ids)


def resolve_runtime_devices(gpuid_config, engine_mode):
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available. Falling back to CPU execution.")
        return tuple(), torch.device("cpu")

    visible_gpu_count = torch.cuda.device_count()
    configured_gpu_ids = parse_gpuid_config(gpuid_config) or tuple(range(visible_gpu_count))
    valid_gpu_ids = tuple(gpu_id for gpu_id in configured_gpu_ids if 0 <= gpu_id < visible_gpu_count)
    if not valid_gpu_ids:
        logger.warning("Configured GPU ids are not visible. Falling back to cuda:0.")
        valid_gpu_ids = (0,)

    if engine_mode == "infer_sample":
        best_gpu_id = max(valid_gpu_ids, key=lambda gpu_id: torch.cuda.mem_get_info(gpu_id)[0])
        free_bytes, total_bytes = torch.cuda.mem_get_info(best_gpu_id)
        logger.info(
            f"Using cuda:{best_gpu_id} for sample inference "
            f"(free={free_bytes / (1024 ** 3):.2f} GB / total={total_bytes / (1024 ** 3):.2f} GB)."
        )
        return (best_gpu_id,), torch.device(f"cuda:{best_gpu_id}")

    return valid_gpu_ids, torch.device(f"cuda:{valid_gpu_ids[0]}")


def align_num_samples(num_samples, stride):
    if stride <= 0:
        raise ValueError("stride must be positive.")
    num_samples = max(int(num_samples), stride)
    return int(math.ceil(num_samples / stride) * stride)


def trim_or_pad_sources(estimated_sources, target_num_samples):
    if estimated_sources.shape[-1] == target_num_samples:
        return estimated_sources
    if estimated_sources.shape[-1] > target_num_samples:
        return estimated_sources[..., :target_num_samples]
    padding = target_num_samples - estimated_sources.shape[-1]
    return F.pad(estimated_sources, (0, padding))


def compute_chunk_starts(total_num_samples, chunk_num_samples, hop_num_samples):
    if total_num_samples <= chunk_num_samples:
        return [0]
    if hop_num_samples <= 0:
        raise ValueError("hop_num_samples must be positive.")

    starts = []
    current_start = 0
    while current_start + chunk_num_samples < total_num_samples:
        starts.append(current_start)
        current_start += hop_num_samples
    starts.append(current_start)
    return starts


def build_chunk_window(num_samples, left_overlap, right_overlap, dtype=torch.float32):
    window = torch.ones(num_samples, dtype=dtype)
    max_side_overlap = max((num_samples - 1) // 2, 0)
    left_overlap = min(max(int(left_overlap), 0), max_side_overlap)
    right_overlap = min(max(int(right_overlap), 0), max_side_overlap)

    if left_overlap > 0:
        phase = torch.linspace(0.0, math.pi / 2.0, left_overlap, dtype=dtype)
        window[:left_overlap] = torch.sin(phase).pow(2)
    if right_overlap > 0:
        phase = torch.linspace(0.0, math.pi / 2.0, right_overlap, dtype=dtype)
        window[-right_overlap:] = torch.cos(phase).pow(2)
    return window


def reorder_sources_by_overlap(reference_overlap, estimated_sources, overlap_num_samples, eps=1.0e-8):
    num_speakers = estimated_sources.shape[0]
    overlap_num_samples = min(
        int(overlap_num_samples),
        reference_overlap.shape[-1],
        estimated_sources.shape[-1],
    )
    if num_speakers <= 1 or overlap_num_samples <= 0:
        return estimated_sources, tuple(range(num_speakers))

    reference_overlap = reference_overlap[..., :overlap_num_samples].reshape(num_speakers, -1)
    candidate_overlap = estimated_sources[..., :overlap_num_samples].reshape(num_speakers, -1)
    reference_norm = torch.linalg.norm(reference_overlap, dim=1).clamp_min(eps)

    best_score = None
    best_permutation = tuple(range(num_speakers))
    for permutation in itertools.permutations(range(num_speakers)):
        permuted = candidate_overlap[list(permutation)]
        permuted_norm = torch.linalg.norm(permuted, dim=1).clamp_min(eps)
        score = ((reference_overlap * permuted).sum(dim=1) / (reference_norm * permuted_norm)).sum().item()
        if best_score is None or score > best_score:
            best_score = score
            best_permutation = permutation

    return estimated_sources[list(best_permutation)], best_permutation


def write_normalized_audio(path, audio, sampling_rate):
    peak = float(audio.abs().max().item())
    scale = 0.9 / peak if peak > 0 else 1.0
    sf.write(path, (audio * scale).cpu().numpy(), sampling_rate)


class LongFormInferenceMixin(object):
    def _forward_separator(self, nnet_input):
        nnet_input = nnet_input.to(self.device)
        if self.device.type == "cuda" and len(self.gpuid) > 1 and nnet_input.size(0) > 1:
            return torch.nn.parallel.data_parallel(self.model, nnet_input, device_ids=self.gpuid)
        return self.model(nnet_input)

    def _get_inference_settings(self):
        defaults = self.config.get("inference", {})
        sampling_rate = int(self.config["dataset"]["sampling_rate"])
        train_chunk_num_samples = int(self.config["dataset"].get("max_len", sampling_rate * 4))
        base_chunk_seconds = getattr(self.args, "chunk_seconds", None)
        if base_chunk_seconds is None:
            base_chunk_seconds = defaults.get("chunk_seconds")
        if base_chunk_seconds is None:
            base_chunk_num_samples = train_chunk_num_samples
        else:
            base_chunk_num_samples = int(round(float(base_chunk_seconds) * sampling_rate))

        overlap_seconds = getattr(self.args, "overlap_seconds", None)
        if overlap_seconds is None:
            overlap_seconds = defaults.get("overlap_seconds", min(train_chunk_num_samples / sampling_rate / 4.0, 1.0))
        base_overlap_num_samples = int(round(float(overlap_seconds) * sampling_rate))

        min_chunk_seconds = defaults.get("min_chunk_seconds", 1.0)
        min_chunk_num_samples = int(round(float(min_chunk_seconds) * sampling_rate))
        max_vram_fraction = float(
            getattr(self.args, "max_vram_fraction", None)
            if getattr(self.args, "max_vram_fraction", None) is not None
            else defaults.get("max_vram_fraction", 0.85)
        )

        base_chunk_num_samples = align_num_samples(base_chunk_num_samples, self.stride)
        min_chunk_num_samples = min(align_num_samples(min_chunk_num_samples, self.stride), base_chunk_num_samples)
        base_overlap_num_samples = max(int(base_overlap_num_samples), 0)
        base_overlap_num_samples = min(base_overlap_num_samples, base_chunk_num_samples - self.stride)
        base_overlap_num_samples = (base_overlap_num_samples // self.stride) * self.stride

        overlap_ratio = (
            float(base_overlap_num_samples) / float(base_chunk_num_samples)
            if base_chunk_num_samples > 0
            else 0.0
        )
        return {
            "sampling_rate": sampling_rate,
            "train_chunk_num_samples": train_chunk_num_samples,
            "base_chunk_num_samples": base_chunk_num_samples,
            "base_overlap_num_samples": base_overlap_num_samples,
            "overlap_ratio": overlap_ratio,
            "min_chunk_num_samples": min_chunk_num_samples,
            "max_vram_fraction": max(0.1, min(max_vram_fraction, 0.98)),
        }

    def _prepare_chunk_input(self, chunk_waveform):
        original_num_samples = int(chunk_waveform.shape[-1])
        padded_num_samples = align_num_samples(original_num_samples, self.stride)
        if padded_num_samples == original_num_samples:
            return chunk_waveform, original_num_samples
        return F.pad(chunk_waveform, (0, padded_num_samples - original_num_samples)), original_num_samples

    def _stack_estimated_sources(self, estimated_sources, target_num_samples):
        stacked_sources = torch.stack(
            [torch.squeeze(estimated_sources[speaker_index], dim=0).detach().cpu() for speaker_index in range(self.config["model"]["num_spks"])],
            dim=0,
        ).to(torch.float32)
        return trim_or_pad_sources(stacked_sources, target_num_samples)

    def _probe_forward_memory(self, probe_num_samples):
        if self.device.type != "cuda":
            return None

        probe_waveform = torch.zeros(1, probe_num_samples, device=self.device, dtype=torch.float32)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        before_bytes = torch.cuda.memory_allocated(self.device)
        with torch.inference_mode():
            estimated_sources, _ = self._forward_separator(probe_waveform)
        torch.cuda.synchronize(self.device)
        peak_bytes = torch.cuda.max_memory_allocated(self.device)
        observed_bytes = max(int(peak_bytes - before_bytes), 1)
        del probe_waveform
        del estimated_sources
        torch.cuda.empty_cache()
        return observed_bytes

    def _estimate_chunk_num_samples(self, waveform_num_samples, inference_settings):
        base_chunk_num_samples = min(waveform_num_samples, inference_settings["base_chunk_num_samples"])
        if self.device.type != "cuda":
            return base_chunk_num_samples

        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        budget_bytes = int(min(free_bytes * 0.92, total_bytes * inference_settings["max_vram_fraction"]))
        probe_num_samples = min(
            waveform_num_samples,
            max(inference_settings["train_chunk_num_samples"], inference_settings["min_chunk_num_samples"]),
        )
        probe_num_samples = align_num_samples(probe_num_samples, self.stride)

        try:
            observed_bytes = self._probe_forward_memory(probe_num_samples)
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            logger.warning(
                f"VRAM probe at {probe_num_samples / inference_settings['sampling_rate']:.2f}s failed with OOM. "
                "Starting from the minimum chunk size."
            )
            torch.cuda.empty_cache()
            return inference_settings["min_chunk_num_samples"]

        if not observed_bytes:
            return base_chunk_num_samples

        scale = math.sqrt(max(float(budget_bytes), 1.0) / float(observed_bytes)) * 0.9
        estimated_chunk_num_samples = int(round(probe_num_samples * max(scale, 0.5)))
        estimated_chunk_num_samples = max(estimated_chunk_num_samples, inference_settings["min_chunk_num_samples"])
        estimated_chunk_num_samples = min(estimated_chunk_num_samples, waveform_num_samples)
        estimated_chunk_num_samples = align_num_samples(estimated_chunk_num_samples, self.stride)
        return max(inference_settings["min_chunk_num_samples"], estimated_chunk_num_samples)

    def _resolve_overlap_num_samples(self, chunk_num_samples, inference_settings):
        overlap_num_samples = int(round(chunk_num_samples * inference_settings["overlap_ratio"]))
        overlap_num_samples = min(overlap_num_samples, inference_settings["base_overlap_num_samples"])
        overlap_num_samples = min(overlap_num_samples, chunk_num_samples - self.stride)
        overlap_num_samples = max(overlap_num_samples, 0)
        return (overlap_num_samples // self.stride) * self.stride

    def _separate_with_chunking(self, mixture_waveform, inference_settings, chunk_num_samples):
        total_num_samples = int(mixture_waveform.shape[-1])
        overlap_num_samples = self._resolve_overlap_num_samples(chunk_num_samples, inference_settings)
        hop_num_samples = max(chunk_num_samples - overlap_num_samples, self.stride)
        chunk_starts = compute_chunk_starts(total_num_samples, chunk_num_samples, hop_num_samples)

        logger.info(
            f"Running chunked inference with chunk={chunk_num_samples / self.fs:.2f}s, "
            f"overlap={overlap_num_samples / self.fs:.2f}s, "
            f"chunks={len(chunk_starts)}."
        )

        aggregated_sources = torch.zeros(
            self.config["model"]["num_spks"],
            total_num_samples,
            dtype=torch.float32,
        )
        weight_sum = torch.zeros(total_num_samples, dtype=torch.float32)

        for chunk_index, start in enumerate(chunk_starts):
            end = min(start + chunk_num_samples, total_num_samples)
            next_start = chunk_starts[chunk_index + 1] if chunk_index + 1 < len(chunk_starts) else None
            previous_end = start if chunk_index == 0 else min(chunk_starts[chunk_index - 1] + chunk_num_samples, total_num_samples)
            left_overlap = max(previous_end - start, 0)
            right_overlap = 0 if next_start is None else max(end - next_start, 0)

            mixture_chunk = mixture_waveform[:, start:end]
            padded_chunk, valid_num_samples = self._prepare_chunk_input(mixture_chunk)
            with torch.inference_mode():
                estimated_sources, _ = self._forward_separator(padded_chunk)
            estimated_sources = self._stack_estimated_sources(estimated_sources, valid_num_samples)

            if left_overlap > 0:
                reference_overlap = aggregated_sources[:, start:start + left_overlap] / weight_sum[start:start + left_overlap].clamp_min(1.0e-6).unsqueeze(0)
                estimated_sources, permutation = reorder_sources_by_overlap(reference_overlap, estimated_sources, left_overlap)
                if permutation != tuple(range(self.config["model"]["num_spks"])):
                    logger.debug(f"Adjusted speaker order for chunk {chunk_index} with permutation={permutation}.")

            chunk_window = build_chunk_window(
                num_samples=estimated_sources.shape[-1],
                left_overlap=left_overlap,
                right_overlap=right_overlap,
                dtype=estimated_sources.dtype,
            )
            aggregated_sources[:, start:end] += estimated_sources * chunk_window.unsqueeze(0)
            weight_sum[start:end] += chunk_window

            del padded_chunk
            del estimated_sources

        return aggregated_sources / weight_sum.clamp_min(1.0e-6).unsqueeze(0)

    def _separate_long_form(self, mixture_waveform):
        inference_settings = self._get_inference_settings()
        total_num_samples = int(mixture_waveform.shape[-1])
        chunk_num_samples = self._estimate_chunk_num_samples(total_num_samples, inference_settings)
        chunk_num_samples = max(chunk_num_samples, inference_settings["min_chunk_num_samples"])
        chunk_num_samples = min(chunk_num_samples, max(total_num_samples, self.stride))
        chunk_num_samples = align_num_samples(chunk_num_samples, self.stride)

        while True:
            try:
                if total_num_samples <= chunk_num_samples:
                    padded_waveform, valid_num_samples = self._prepare_chunk_input(mixture_waveform)
                    with torch.inference_mode():
                        estimated_sources, _ = self._forward_separator(padded_waveform)
                    separated_sources = self._stack_estimated_sources(estimated_sources, valid_num_samples)
                    del padded_waveform
                    del estimated_sources
                    return separated_sources
                return self._separate_with_chunking(mixture_waveform, inference_settings, chunk_num_samples)
            except RuntimeError as error:
                if self.device.type != "cuda" or "out of memory" not in str(error).lower():
                    raise
                next_chunk_num_samples = max(chunk_num_samples // 2, inference_settings["min_chunk_num_samples"])
                next_chunk_num_samples = align_num_samples(next_chunk_num_samples, self.stride)
                if next_chunk_num_samples >= chunk_num_samples:
                    raise
                logger.warning(
                    f"OOM during long-form inference at chunk={chunk_num_samples / self.fs:.2f}s. "
                    f"Retrying with chunk={next_chunk_num_samples / self.fs:.2f}s."
                )
                chunk_num_samples = next_chunk_num_samples
                torch.cuda.empty_cache()

    def _inference_sample(self, sample):
        if sample is None:
            raise ValueError("sample file path is required for infer_sample mode.")

        self.model.eval()
        self.fs = int(self.config["dataset"]["sampling_rate"])
        self.stride = int(self.config["model"]["module_audio_enc"]["stride"])

        mixture, _ = librosa.load(sample, sr=self.fs, mono=True)
        mixture = torch.tensor(mixture, dtype=torch.float32)[None]
        separated_sources = self._separate_long_form(mixture)

        sample_root, _ = os.path.splitext(sample)
        write_normalized_audio(f"{sample_root}_in.wav", mixture.squeeze(0), self.fs)
        for speaker_index in range(self.config["model"]["num_spks"]):
            write_normalized_audio(
                f"{sample_root}_out_{speaker_index}.wav",
                separated_sources[speaker_index],
                self.fs,
            )
