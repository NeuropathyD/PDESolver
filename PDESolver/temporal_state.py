import torch


def state_window_size(config: dict) -> int:
    return max(1, int(config.get("state_window", 1)))


def physical_channels(config: dict, fallback: int) -> int:
    return int(config.get("physical_field_channels") or fallback)


def pack_state_windows(frames: torch.Tensor, window: int) -> torch.Tensor:
    """Convert B,T,C,H,W fields into B,T-window+1,C*window,H,W state frames."""
    window = max(1, int(window))
    if window == 1:
        return frames
    if frames.dim() != 5:
        raise ValueError("frames must have shape B,T,C,H,W.")
    if frames.size(1) < window:
        raise ValueError(f"seq_len={frames.size(1)} is shorter than state_window={window}.")
    windows = frames.unfold(dimension=1, size=window, step=1)
    windows = windows.permute(0, 1, 5, 2, 3, 4).contiguous()
    batch, steps, lag, channels, height, width = windows.shape
    return windows.view(batch, steps, lag * channels, height, width)


def unpack_state_last_frame(states: torch.Tensor, channels: int) -> torch.Tensor:
    """Extract the newest physical frame from packed state tensors."""
    channels = int(channels)
    if states.size(2) == channels:
        return states
    if states.size(2) < channels or states.size(2) % channels != 0:
        raise ValueError(
            f"state channels={states.size(2)} are not compatible with physical channels={channels}."
        )
    return states[:, :, -channels:]


def pack_nonoverlapping_chunks(frames: torch.Tensor, chunk_size: int):
    """Pack B,T,C,H,W into non-overlapping B,N,(chunk*C),H,W chunks.

    An incomplete final chunk is padded by repeating the last physical frame.
    The returned boolean mask has shape N,chunk and identifies real frames, so
    padded values can be excluded from training losses and evaluation metrics.
    """
    if frames.dim() != 5:
        raise ValueError("frames must have shape B,T,C,H,W.")
    chunk_size = max(1, int(chunk_size))
    time_steps = int(frames.size(1))
    if time_steps < 1:
        raise ValueError("frames must contain at least one time step.")
    num_chunks = (time_steps + chunk_size - 1) // chunk_size
    padded_steps = num_chunks * chunk_size
    pad_steps = padded_steps - time_steps
    if pad_steps > 0:
        tail = frames[:, -1:].expand(-1, pad_steps, -1, -1, -1)
        frames = torch.cat([frames, tail], dim=1)
    batch, _, channels, height, width = frames.shape
    chunks = frames.view(batch, num_chunks, chunk_size, channels, height, width)
    chunks = chunks.reshape(batch, num_chunks, chunk_size * channels, height, width)
    valid = torch.arange(padded_steps, device=frames.device).view(num_chunks, chunk_size) < time_steps
    return chunks, valid


def unpack_nonoverlapping_chunks(chunks: torch.Tensor, channels: int, valid_mask=None):
    """Unpack chunk states to physical frames and remove a padded tail."""
    if chunks.dim() != 5:
        raise ValueError("chunks must have shape B,N,chunk*C,H,W.")
    channels = int(channels)
    if channels < 1 or chunks.size(2) % channels != 0:
        raise ValueError(f"chunk channels={chunks.size(2)} are incompatible with channels={channels}.")
    chunk_size = chunks.size(2) // channels
    batch, steps, _, height, width = chunks.shape
    frames = chunks.view(batch, steps, chunk_size, channels, height, width)
    frames = frames.reshape(batch, steps * chunk_size, channels, height, width)
    if valid_mask is None:
        return frames
    flat_valid = valid_mask.reshape(-1).to(device=chunks.device, dtype=torch.bool)
    if flat_valid.numel() != frames.size(1):
        raise ValueError("valid_mask does not match the number of chunked frames.")
    return frames[:, flat_valid]


def chunk_channel_mask(valid_frames: torch.Tensor, channels: int, dtype):
    """Expand a chunk-frame validity vector to a broadcastable channel mask."""
    channels = int(channels)
    if valid_frames.dim() != 1:
        raise ValueError("valid_frames must be a one-dimensional chunk mask.")
    return valid_frames.repeat_interleave(channels).to(dtype=dtype).view(1, -1, 1, 1)
