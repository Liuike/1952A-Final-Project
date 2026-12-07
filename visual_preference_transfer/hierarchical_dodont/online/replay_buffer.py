"""Generation-checked SequencePathBufferEx preventing cross-episode window leakage.

Extends official METRA's PathBufferEx with per-slot generation counters and
predecessor metadata (episode_uid, episode_step, slot_gen, is_ep_start,
prev_slot, prev_gen). Supports:
  - Standard sample_transitions(batch_size) identical to PathBufferEx
  - Verified non-episode-crossing sample_sequences(batch_size, history_len)
    that left-pads ONLY at verified episode starts (step == 0) and rejects/
    resamples any anchor whose history predecessor was evicted on circular
    ring-buffer wraparound.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from garagei.replay_buffer.path_buffer_ex import PathBufferEx


class SequencePathBufferEx(PathBufferEx):
    """PathBufferEx with generation-checked contiguous history window retrieval."""

    def __init__(self, capacity_in_transitions: int, pixel_shape: Optional[Tuple[int, ...]]) -> None:
        super().__init__(capacity_in_transitions=capacity_in_transitions, pixel_shape=pixel_shape)
        cap = int(self._capacity)
        self._write_generation: int = 0
        self._slot_gen = np.zeros(cap, dtype=np.int64)
        self._slot_ep_uid = np.full(cap, -1, dtype=np.int64)
        self._slot_ep_step = np.full(cap, -1, dtype=np.int64)
        self._slot_is_ep_start = np.zeros(cap, dtype=np.bool_)
        self._slot_prev_idx = np.full(cap, -1, dtype=np.int64)
        self._slot_prev_gen = np.full(cap, -1, dtype=np.int64)
        # Live map (episode_uid, episode_step) -> (slot_idx, slot_gen) so out-of-order
        # fragment insertion can link both backward to step-1 and repair forward step+1.
        self._live_slots: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def clear(self) -> None:
        super().clear()
        self._write_generation = 0
        self._slot_gen.fill(0)
        self._slot_ep_uid.fill(-1)
        self._slot_ep_step.fill(-1)
        self._slot_is_ep_start.fill(False)
        self._slot_prev_idx.fill(-1)
        self._slot_prev_gen.fill(-1)
        self._live_slots.clear()

    def _evict_slot_from_live_map(self, slot: int) -> None:
        old_uid = int(self._slot_ep_uid[slot])
        old_step = int(self._slot_ep_step[slot])
        old_gen = int(self._slot_gen[slot])
        if old_uid >= 0 and old_step >= 0:
            cur = self._live_slots.get((old_uid, old_step))
            if cur is not None and cur == (slot, old_gen):
                del self._live_slots[(old_uid, old_step)]

    def add_path(self, path: Dict[str, np.ndarray]) -> None:
        path_len = self._get_path_length(path)
        first_seg, second_seg = self._next_path_segments(path_len)

        # Call parent add_path to write transition arrays & update pointers
        super().add_path(path)

        slot_indices = list(first_seg) + list(second_seg)
        if len(slot_indices) != path_len:
            raise RuntimeError("Internal segment length mismatch in SequencePathBufferEx.")

        has_lifecycle = "episode_uid" in path and "episode_step" in path
        if has_lifecycle:
            ep_uids = np.asarray(path["episode_uid"], dtype=np.int64).reshape(-1)
            ep_steps = np.asarray(path["episode_step"], dtype=np.int64).reshape(-1)
        else:
            # Missing or partial lifecycle metadata: retain transitions for standard
            # sample_transitions() ONLY, and mark slots ineligible for sequence padding/sampling.
            for slot in slot_indices:
                self._evict_slot_from_live_map(slot)
                self._write_generation += 1
                self._slot_gen[slot] = self._write_generation
                self._slot_ep_uid[slot] = -1
                self._slot_ep_step[slot] = -1
                self._slot_is_ep_start[slot] = False
                self._slot_prev_idx[slot] = -1
                self._slot_prev_gen[slot] = -1
            return

        for local_i, slot in enumerate(slot_indices):
            self._evict_slot_from_live_map(slot)
            self._write_generation += 1
            gen = self._write_generation
            uid = int(ep_uids[local_i])
            step = int(ep_steps[local_i])
            is_start = step == 0

            prev_idx = -1
            prev_gen = -1
            if not is_start:
                prev_entry = self._live_slots.get((uid, step - 1))
                if prev_entry is not None:
                    p_idx, p_gen = prev_entry
                    if (
                        int(self._slot_gen[p_idx]) == p_gen
                        and int(self._slot_ep_uid[p_idx]) == uid
                        and int(self._slot_ep_step[p_idx]) == step - 1
                    ):
                        prev_idx = p_idx
                        prev_gen = p_gen

            self._slot_gen[slot] = gen
            self._slot_ep_uid[slot] = uid
            self._slot_ep_step[slot] = step
            self._slot_is_ep_start[slot] = is_start
            self._slot_prev_idx[slot] = prev_idx
            self._slot_prev_gen[slot] = prev_gen
            self._live_slots[(uid, step)] = (slot, gen)

            # Repair forward link if successor (uid, step + 1) was already inserted out-of-order
            succ_entry = self._live_slots.get((uid, step + 1))
            if succ_entry is not None:
                s_idx, s_gen = succ_entry
                if (
                    int(self._slot_gen[s_idx]) == s_gen
                    and int(self._slot_ep_uid[s_idx]) == uid
                    and int(self._slot_ep_step[s_idx]) == step + 1
                ):
                    self._slot_prev_idx[s_idx] = slot
                    self._slot_prev_gen[s_idx] = gen

    def _trace_window_slots(self, anchor_slot: int, history_len: int) -> Optional[List[int]]:
        """Walk backward from anchor_slot verifying generation, episode, and step continuity.

        Returns a chronological list of `history_len` slot indices if valid, or None
        if any required predecessor was evicted on circular buffer wraparound.
        Left-pads ONLY at a verified episode start (is_ep_start == True, step == 0).
        """
        if history_len < 1:
            raise ValueError("history_len must be >= 1.")
        if self._slot_gen[anchor_slot] <= 0 or int(self._slot_ep_uid[anchor_slot]) < 0 or int(self._slot_ep_step[anchor_slot]) < 0:
            return None

        slots_rev: List[int] = [int(anchor_slot)]
        cur = int(anchor_slot)
        uid = int(self._slot_ep_uid[cur])
        expected_step = int(self._slot_ep_step[cur])

        while len(slots_rev) < history_len:
            if bool(self._slot_is_ep_start[cur]):
                # Verified episode start (step == 0): safe to left-pad with step 0
                slots_rev.append(cur)
                continue

            prev_idx = int(self._slot_prev_idx[cur])
            prev_gen = int(self._slot_prev_gen[cur])
            if prev_idx < 0 or prev_gen <= 0:
                return None
            # Generation check prevents silent reading of overwritten wraparound slots
            if int(self._slot_gen[prev_idx]) != prev_gen:
                return None
            if int(self._slot_ep_uid[prev_idx]) != uid:
                return None
            if int(self._slot_ep_step[prev_idx]) != expected_step - 1:
                return None

            slots_rev.append(prev_idx)
            cur = prev_idx
            expected_step -= 1

        slots_rev.reverse()
        return slots_rev

    def _extract_by_indices(
        self,
        idx: np.ndarray,
        keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, np.ndarray]:
        if self._pixel_dim is not None:
            ret_dict: Dict[str, np.ndarray] = {}
            buf_keys = set(self._buffer.keys())
            for pkey in self._pixel_keys:
                pixel_key = "{}_pixel".format(pkey)
                state_key = "{}_state".format(pkey)
                if pixel_key in buf_keys and state_key in buf_keys:
                    buf_keys.remove(pixel_key)
                    buf_keys.remove(state_key)
                    if keys is None or pkey in keys:
                        if self._buffer[state_key].shape[1] != 0:
                            ret_dict[pkey] = np.concatenate(
                                [self._buffer[pixel_key][idx], self._buffer[state_key][idx]],
                                axis=-1,
                            )
                        else:
                            ret_dict[pkey] = self._buffer[pixel_key][idx]
            for key in buf_keys:
                if keys is None or key in keys:
                    ret_dict[key] = self._buffer[key][idx]
            return ret_dict
        else:
            return {
                key: buf_arr[idx]
                for key, buf_arr in self._buffer.items()
                if keys is None or key in keys
            }

    def sample_sequences(
        self,
        batch_size: int,
        history_len: int,
        keys: Optional[Sequence[str]] = None,
        rng: Optional[np.random.RandomState] = None,
    ) -> Dict[str, np.ndarray]:
        """Sample a batch of verified non-episode-crossing windows of length `history_len`.

        Each returned array has shape (batch_size, history_len, dim) for requested
        sequence keys, plus anchor-step transition arrays under `anchor` if needed.
        """
        n_stored = self.n_transitions_stored
        if n_stored == 0:
            raise RuntimeError("Cannot sample sequences from an empty replay buffer.")

        valid_windows: List[List[int]] = []
        valid_anchors: List[int] = []
        max_attempts = max(batch_size * 20, 200)
        attempts = 0
        while len(valid_windows) < batch_size and attempts < max_attempts:
            attempts += 1
            if rng is not None:
                anchor = int(rng.randint(0, n_stored))
            else:
                anchor = int(np.random.randint(0, n_stored))
            seq_slots = self._trace_window_slots(anchor, history_len)
            if seq_slots is not None:
                valid_windows.append(seq_slots)
                valid_anchors.append(anchor)

        if len(valid_windows) < batch_size:
            # Deterministic fallback scan over all stored slots if wraparound evicted many heads
            all_valid = [
                (slot, self._trace_window_slots(slot, history_len))
                for slot in range(n_stored)
            ]
            all_valid = [(s, w) for s, w in all_valid if w is not None]
            if not all_valid:
                raise RuntimeError(
                    "No intact contiguous history windows of length {} remain in buffer.".format(
                        history_len
                    )
                )
            while len(valid_windows) < batch_size:
                pick = (
                    int(rng.randint(0, len(all_valid)))
                    if rng is not None
                    else int(np.random.randint(0, len(all_valid)))
                )
                valid_anchors.append(all_valid[pick][0])
                valid_windows.append(all_valid[pick][1])

        slot_grid = np.asarray(valid_windows, dtype=np.int64)  # (B, W)
        flat_slots = slot_grid.reshape(-1)
        flat_dict = self._extract_by_indices(flat_slots, keys=keys)
        seq_dict: Dict[str, np.ndarray] = {}
        for k, arr in flat_dict.items():
            seq_dict[k] = arr.reshape((batch_size, history_len) + arr.shape[1:])
        seq_dict["_anchor_slots"] = np.asarray(valid_anchors, dtype=np.int64)
        return seq_dict
