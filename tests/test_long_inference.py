import torch

from utils.util_inference import build_chunk_window, compute_chunk_starts, reorder_sources_by_overlap


def test_compute_chunk_starts_returns_single_chunk_for_short_audio():
    starts = compute_chunk_starts(total_num_samples=12000, chunk_num_samples=32000, hop_num_samples=24000)
    assert starts == [0]


def test_compute_chunk_starts_keeps_regular_hop_for_last_partial_chunk():
    starts = compute_chunk_starts(total_num_samples=50000, chunk_num_samples=32000, hop_num_samples=24000)
    assert starts == [0, 24000]


def test_reorder_sources_by_overlap_keeps_identity_when_aligned():
    reference = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    estimate = torch.tensor([[1.0, 2.0, 3.0, 4.0], [3.0, 2.0, 1.0, 0.0]])

    reordered, permutation = reorder_sources_by_overlap(reference, estimate, overlap_num_samples=3)

    assert permutation == (0, 1)
    assert torch.allclose(reordered, estimate)


def test_reorder_sources_by_overlap_swaps_speakers_when_needed():
    reference = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    estimate = torch.tensor([[3.0, 2.0, 1.0, 0.0], [1.0, 2.0, 3.0, 4.0]])

    reordered, permutation = reorder_sources_by_overlap(reference, estimate, overlap_num_samples=3)

    assert permutation == (1, 0)
    assert torch.allclose(reordered, estimate[[1, 0]])


def test_crossfade_windows_preserve_constant_signal_energy():
    previous_window = build_chunk_window(num_samples=32000, left_overlap=0, right_overlap=8000)
    current_window = build_chunk_window(num_samples=26000, left_overlap=8000, right_overlap=0)

    overlap_sum = previous_window[-8000:] + current_window[:8000]
    assert torch.allclose(overlap_sum, torch.ones_like(overlap_sum), atol=1.0e-6)


def test_crossfade_with_permutation_alignment_keeps_speaker_continuity():
    total_num_samples = 50000
    start = 24000
    overlap = 8000

    previous_sources = torch.stack(
        [
            torch.cat([torch.zeros(start), torch.linspace(0.0, 1.0, overlap)]),
            torch.cat([torch.ones(start), torch.linspace(1.0, 0.0, overlap)]),
        ],
        dim=0,
    )
    aligned_current_sources = torch.stack(
        [
            torch.cat([torch.linspace(0.0, 1.0, overlap), torch.ones(total_num_samples - start - overlap)]),
            torch.cat([torch.linspace(1.0, 0.0, overlap), torch.zeros(total_num_samples - start - overlap)]),
        ],
        dim=0,
    )
    current_sources = torch.stack(
        [aligned_current_sources[1], aligned_current_sources[0]],
        dim=0,
    )

    aggregated = torch.zeros(2, total_num_samples)
    weights = torch.zeros(total_num_samples)

    previous_window = build_chunk_window(num_samples=32000, left_overlap=0, right_overlap=overlap)
    aggregated[:, :32000] += previous_sources * previous_window.unsqueeze(0)
    weights[:32000] += previous_window

    reference = aggregated[:, start:start + overlap] / weights[start:start + overlap].clamp_min(1.0e-6).unsqueeze(0)
    reordered_sources, permutation = reorder_sources_by_overlap(reference, current_sources, overlap_num_samples=overlap)
    current_window = build_chunk_window(num_samples=26000, left_overlap=overlap, right_overlap=0)
    aggregated[:, start:] += reordered_sources * current_window.unsqueeze(0)
    weights[start:] += current_window

    reconstructed = aggregated / weights.clamp_min(1.0e-6).unsqueeze(0)

    assert permutation == (1, 0)
    assert abs((reconstructed[0, start] - reconstructed[0, start - 1]).item()) < 1.0e-3
    assert abs((reconstructed[1, start] - reconstructed[1, start - 1]).item()) < 1.0e-3
    assert torch.allclose(reconstructed[:, start:start + overlap], aligned_current_sources[:, :overlap], atol=1.0e-3)
    assert torch.allclose(reconstructed[:, -1000:], aligned_current_sources[:, -1000:], atol=1.0e-3)
