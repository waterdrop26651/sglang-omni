# SPDX-License-Identifier: Apache-2.0
"""Static and pooled Talker KV caches with CUDA graph replay for S3 decoding."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaModel
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from sglang_omni.models.nextick.talker_spec import NexTickTalkerSpec

if torch.version.cuda is not None:
    try:
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
            apply_rope_with_cos_sin_cache_inplace,
        )
        from sgl_kernel import fused_add_rmsnorm, rmsnorm, silu_and_mul
    except (ImportError, OSError):
        FUSED_KERNELS_AVAILABLE = False
    else:
        FUSED_KERNELS_AVAILABLE = True
else:
    FUSED_KERNELS_AVAILABLE = False

DEFAULT_BLOCK = 4
PAGE_SIZE = 16
WORKSPACE_BYTES = 128 * 1024 * 1024
MIN_BUCKET = 256
GRAPH_WARMUP_STEPS = 3


class TalkerLayers(Protocol):
    spec: NexTickTalkerSpec
    model: LlamaModel
    emb_code: nn.Embedding
    head_code: nn.Linear


class TalkerKVCache:
    """Shared Llama attention and S3 sampling for single-session and pooled decoding."""

    def __init__(
        self,
        decoder: TalkerLayers,
        *,
        slots: int,
        max_positions: int,
        block: int,
        graph: bool,
        greedy: bool,
        paged: bool = False,
    ) -> None:
        if block < 1:
            raise ValueError("Talker decode block must be positive")
        else:
            self.block: int = block
        self.decoder: TalkerLayers = decoder
        self.spec: NexTickTalkerSpec = decoder.spec
        self.greedy: bool = greedy
        weight = decoder.emb_code.weight
        self.device: torch.device = weight.device
        self.length: int = min(max_positions, self.spec.max_position_embeddings)
        self.heads: int = self.spec.num_attention_heads
        self.kv_heads: int = self.spec.num_key_value_heads
        self.head_dim: int = self.spec.hidden_size // self.heads
        self.use_graph: bool = graph and self.device.type == "cuda"
        if not paged:
            # Each (slot, position) occupies one contiguous row, exposed in attention head order.
            shape = (
                len(decoder.model.layers),
                slots,
                self.length,
                self.kv_heads,
                self.head_dim,
            )
            self.keys: Tensor = weight.new_zeros(shape).transpose(2, 3)
            self.values: Tensor = weight.new_zeros(shape).transpose(2, 3)
        else:
            pass
        self.positions: Tensor = torch.arange(self.length, device=self.device)
        # Transformers 4 and 5 both accept position_ids here and unsqueeze_dim on apply_rotary_pos_emb.
        cos, sin = decoder.model.rotary_emb(weight, position_ids=self.positions[None])
        self.cos: Tensor = cos[0]
        self.sin: Tensor = sin[0]

    def bucket(self, end: int) -> int:
        return min(max(MIN_BUCKET, 1 << (end - 1).bit_length()), self.length)

    def update_rows(
        self,
        cache: Tensor,
        current: Tensor,
        write_rows: Tensor,
        read_rows: Tensor,
        valid_rows: Tensor | None,
    ) -> Tensor:
        flat = cache.transpose(1, 2).view(-1, self.kv_heads, self.head_dim)
        new = current.transpose(1, 2).reshape(-1, self.kv_heads, self.head_dim)
        if valid_rows is not None:
            new = new.index_select(0, valid_rows)
        else:
            pass
        flat.index_copy_(0, write_rows, new)
        # Gather just the visible bucket, never the entire capacity of each slot.
        rows = flat.index_select(0, read_rows)
        return rows.view(current.shape[0], -1, self.kv_heads, self.head_dim).transpose(
            1, 2
        )

    def forward(
        self,
        embeddings: Tensor,
        positions: Tensor,
        mask: Tensor,
        *,
        slot: int = 0,
        slot_ids: Tensor | None = None,
        valid_rows: Tensor | None = None,
    ) -> Tensor:
        """Write valid tokens to their own slots and attend to each row's causal prefix."""
        model = self.decoder.model
        length = mask.shape[-1]
        batch, steps = embeddings.shape[:2]
        cos = self.cos[positions].view(batch, steps, -1)
        sin = self.sin[positions].view(batch, steps, -1)
        grouped = self.kv_heads != self.heads
        hidden = embeddings
        if slot_ids is not None:
            offsets = slot_ids[:, None] * self.length
            read_rows = (offsets + self.positions[:length]).flatten()
            write_rows = (offsets + positions).flatten()
            if valid_rows is not None:
                write_rows = write_rows.index_select(0, valid_rows)
            else:
                pass
        else:
            pass
        for index, layer in enumerate(model.layers):
            attention = layer.self_attn
            normalized = layer.input_layernorm(hidden)
            q = (
                attention.q_proj(normalized)
                .view(batch, steps, self.heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                attention.k_proj(normalized)
                .view(batch, steps, self.kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                attention.v_proj(normalized)
                .view(batch, steps, self.kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
            if slot_ids is None:
                keys = self.keys[index, slot : slot + 1, :, :length]
                values = self.values[index, slot : slot + 1, :, :length]
                keys.index_copy_(2, positions, k)
                values.index_copy_(2, positions, v)
            else:
                keys = self.update_rows(
                    self.keys[index], k, write_rows, read_rows, valid_rows
                )
                values = self.update_rows(
                    self.values[index], v, write_rows, read_rows, valid_rows
                )
            if steps == 1 and slot_ids is None:
                if grouped:
                    keys = keys.repeat_interleave(self.heads // self.kv_heads, dim=1)
                    values = values.repeat_interleave(
                        self.heads // self.kv_heads, dim=1
                    )
                else:
                    pass
                scores = (q @ keys.transpose(-1, -2)).float() * self.head_dim**-0.5
                weights = (
                    scores.masked_fill(~mask, float("-inf"))
                    .softmax(-1)
                    .to(values.dtype)
                )
                attended = weights @ values
            else:
                attended = F.scaled_dot_product_attention(
                    q, keys, values, attn_mask=mask, enable_gqa=grouped
                )
            hidden = hidden + attention.o_proj(
                attended.transpose(1, 2).reshape(batch, steps, -1)
            )
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return model.norm(hidden)

    def sample_codes(self, hidden: Tensor, window: Tensor | None) -> Tensor:
        logits = self.decoder.head_code(hidden).float() / self.spec.temperature
        if window is not None and self.spec.repetition_penalty != 1.0:
            valid = (window >= 0).to(logits.dtype)
            frequency = torch.zeros_like(logits).scatter_add_(
                1, window.clamp(min=0), valid
            )
            penalty = torch.pow(self.spec.repetition_penalty, frequency)
            logits = torch.where(logits < 0, logits * penalty, logits / penalty)
        else:
            pass
        if self.greedy:
            return logits.argmax(-1)
        else:
            # Gumbel-max keeps the categorical draw inside the graph.
            noise = torch.rand_like(logits).clamp_(min=1e-10)
            return (logits - torch.log(-torch.log(noise))).argmax(-1)


class StaticTalkerCache(TalkerKVCache):
    """One session's keys, values and on-device sampling state, reused across turns."""

    def __init__(
        self,
        decoder: TalkerLayers,
        *,
        block: int = DEFAULT_BLOCK,
        graph: bool = True,
        greedy: bool = False,
    ) -> None:
        super().__init__(
            decoder,
            slots=1,
            max_positions=decoder.spec.max_position_embeddings,
            block=block,
            graph=graph,
            greedy=greedy,
        )
        self.code: Tensor = self.positions.new_zeros(1)
        self.position: Tensor = self.positions.new_zeros(1)
        self.window: Tensor = self.positions.new_full(
            (self.spec.repetition_window,), -1
        )
        self.window_count: Tensor = self.positions.new_zeros(1)
        self.cursor: Tensor = self.positions.new_zeros(1)
        self.out: Tensor = self.positions.new_zeros(self.block)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def sample(self, hidden: Tensor, *, penalize: bool) -> Tensor:
        return self.sample_codes(hidden[:, -1], self.window[None] if penalize else None)

    def step(self, length: int) -> None:
        embedding = self.decoder.emb_code(self.code)[None]
        mask = (self.positions[:length] <= self.position)[None, None, None]
        code = self.sample(self.forward(embedding, self.position, mask), penalize=True)
        self.out.index_copy_(0, self.cursor, code)
        self.cursor += 1
        self.window.index_copy_(0, self.window_count % self.window.shape[0], code)
        self.window_count += 1
        self.code.copy_(code)
        self.position += 1

    def capture(self, length: int) -> torch.cuda.CUDAGraph:
        state = (self.code, self.position, self.window, self.window_count)
        saved = [tensor.clone() for tensor in state]
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(GRAPH_WARMUP_STEPS):
                # A first capture may have only one writable position left in the turn.
                self.position.copy_(saved[1])
                self.cursor.zero_()
                self.step(length)
            self.position.copy_(saved[1])
            self.cursor.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.step(length)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        for tensor, value in zip(state, saved, strict=True):
            tensor.copy_(value)
        self.cursor.zero_()
        self.graphs[length] = graph
        return graph

    @torch.inference_mode()
    def warm_up(self) -> None:
        """Capture every attention length before admitting any sessions."""
        if not self.use_graph:
            return
        else:
            length = self.bucket(1)
        while True:
            if length not in self.graphs:
                self.position.zero_()
                self.capture(length)
            else:
                pass
            if length == self.length:
                return
            else:
                length = self.bucket(length + 1)

    @torch.inference_mode()
    def generate_unit(self, inputs: Tensor, start: int, *, max_codes: int) -> list[int]:
        """Return at most max_codes S3 IDs. Any speculative writes past EOS stay masked."""
        end = start + inputs.shape[0]
        if start < 0 or max_codes < 0 or end + max_codes > self.length:
            raise ValueError(
                f"Invalid Talker positions [{start}, {end} + {max_codes}) for cache length {self.length}"
            )
        else:
            length = self.bucket(end + max_codes)
        positions = self.positions[start:end]
        mask = (self.positions[None, :length] <= positions[:, None])[None, None]
        hidden = self.forward(inputs[None].to(self.keys.dtype), positions, mask)
        self.code.copy_(self.sample(hidden, penalize=False))
        self.position.fill_(end)
        self.window.fill_(-1)
        self.window[0] = self.code[0]
        self.window_count.fill_(1)
        sampled: list[int] = []
        pending = [int(self.code.item())]
        while True:
            for code in pending:
                if code == self.spec.audio_eos_id or len(sampled) == max_codes:
                    return sampled
                else:
                    sampled.append(code)
            # Feed the last returned code even at the cap, keeping the next unit's KV prefix exact.
            count = min(self.block, max_codes + 1 - len(sampled))
            self.cursor.zero_()
            if self.use_graph:
                graph = self.graphs.get(length) or self.capture(length)
                for _ in range(count):
                    graph.replay()
            else:
                for _ in range(count):
                    self.step(length)
            pending = self.out[:count].tolist()


@dataclass(frozen=True)
class BatchedUnitRequest:
    """One turn's new text/audio embeddings and the first free position in its slot."""

    slot: int
    inputs: Tensor
    start: int
    max_codes: int


class PagedKVTable:
    """Reusable CPU page lists for one ragged prefill or decode width."""

    def __init__(self, width: int, slots: int, pages_per_slot: int) -> None:
        self.pages: npt.NDArray[np.int32] = np.arange(
            slots * pages_per_slot, dtype=np.int32
        ).reshape(slots, pages_per_slot)
        # Keep these pageable. The next plan may overwrite them before the GPU finishes this step.
        self.indptr: Tensor = torch.zeros(width + 1, device="cpu", dtype=torch.int32)
        self.indices: Tensor = torch.empty(
            width * pages_per_slot, device="cpu", dtype=torch.int32
        )
        self.last_page_len: Tensor = torch.empty(width, device="cpu", dtype=torch.int32)
        self.offsets: npt.NDArray[np.int32] = self.indptr.numpy()
        self.page_ids: npt.NDArray[np.int32] = self.indices.numpy()
        self.tails: npt.NDArray[np.int32] = self.last_page_len.numpy()

    def update(self, rows: Iterable[tuple[int, int]]) -> tuple[Tensor, Tensor, Tensor]:
        """List the pages of each (slot, inclusive KV length) in batch order."""
        offset = 0
        width = 0
        for width, (slot, length) in enumerate(rows, start=1):
            full_pages, tail = divmod(length - 1, PAGE_SIZE)
            count = full_pages + 1
            self.page_ids[offset : offset + count] = self.pages[slot, :count]
            offset += count
            self.offsets[width] = offset
            self.tails[width - 1] = tail + 1
        return (
            self.indptr[: width + 1],
            self.indices[:offset],
            self.last_page_len[:width],
        )


class FlashInferTalker:
    """Packed prefill and single-token decode share the same slot pages and Llama layers."""

    def __init__(self, pool: BatchedTalkerPool) -> None:
        model = pool.decoder.model
        weight = pool.decoder.emb_code.weight
        self.dtype: torch.dtype = weight.dtype
        self.heads: int = pool.heads
        self.kv_heads: int = pool.kv_heads
        self.head_dim: int = pool.head_dim
        self.pages_per_slot: int = (pool.length + PAGE_SIZE - 1) // PAGE_SIZE
        num_pages = (pool.max_slots + 1) * self.pages_per_slot
        self.kv_cache: list[Tensor] = [
            weight.new_zeros((num_pages, 2, PAGE_SIZE, self.kv_heads, self.head_dim))
            for _ in model.layers
        ]
        self.workspace: Tensor = torch.empty(
            WORKSPACE_BYTES, device=pool.device, dtype=torch.uint8
        )
        self.prefill_table: PagedKVTable = PagedKVTable(
            pool.max_graph_batch, pool.max_slots + 1, self.pages_per_slot
        )
        self.prefill_wrapper: BatchPrefillWithPagedKVCacheWrapper = (
            BatchPrefillWithPagedKVCacheWrapper(self.workspace, kv_layout="NHD")
        )
        half = self.head_dim // 2
        self.cos_sin_cache: Tensor = (
            torch.cat((pool.cos[:, :half], pool.sin[:, :half]), dim=-1)
            .float()
            .contiguous()
        )
        kv_dim = self.kv_heads * self.head_dim
        self.split_sizes: tuple[int, int, int] = (
            self.heads * self.head_dim,
            kv_dim,
            kv_dim,
        )
        self.rms_eps: float = float(model.config.rms_norm_eps)
        self.final_norm_w: Tensor = model.norm.weight.contiguous()
        self.qkv_w: list[Tensor] = []
        self.o_w: list[Tensor] = []
        self.gate_up_w: list[Tensor] = []
        self.down_w: list[Tensor] = []
        self.norm1_w: list[Tensor] = []
        self.norm2_w: list[Tensor] = []
        for layer in model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            self.qkv_w.append(
                torch.cat(
                    (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight), dim=0
                ).contiguous()
            )
            self.o_w.append(attn.o_proj.weight.contiguous())
            self.gate_up_w.append(
                torch.cat(
                    (mlp.gate_proj.weight, mlp.up_proj.weight), dim=0
                ).contiguous()
            )
            self.down_w.append(mlp.down_proj.weight.contiguous())
            self.norm1_w.append(layer.input_layernorm.weight.contiguous())
            self.norm2_w.append(layer.post_attention_layernorm.weight.contiguous())

    def forward(
        self,
        embeddings: Tensor,
        slots: Tensor,
        positions: Tensor,
        wrapper: (
            BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper
        ),
    ) -> Tensor:
        page_idx = slots * self.pages_per_slot + (positions >> 4)
        page_off = positions & (PAGE_SIZE - 1)
        # The embedding lookup or packed concatenation owns this writable residual.
        residual = embeddings
        hidden = rmsnorm(residual, self.norm1_w[0], self.rms_eps)
        for i, cache in enumerate(self.kv_cache):
            if i:
                fused_add_rmsnorm(hidden, residual, self.norm1_w[i], self.rms_eps)
            else:
                pass
            q, k, v = F.linear(hidden, self.qkv_w[i]).split(self.split_sizes, dim=-1)
            q, k = q.contiguous(), k.contiguous()
            apply_rope_with_cos_sin_cache_inplace(
                positions, q, k, self.head_dim, self.cos_sin_cache, True
            )
            cache[page_idx, 0, page_off] = k.view(-1, self.kv_heads, self.head_dim)
            cache[page_idx, 1, page_off] = v.view(-1, self.kv_heads, self.head_dim)
            attended = wrapper.run(q.view(-1, self.heads, self.head_dim), cache)
            hidden = F.linear(attended.flatten(1), self.o_w[i])
            fused_add_rmsnorm(hidden, residual, self.norm2_w[i], self.rms_eps)
            hidden = F.linear(
                silu_and_mul(F.linear(hidden, self.gate_up_w[i])), self.down_w[i]
            )
        fused_add_rmsnorm(hidden, residual, self.final_norm_w, self.rms_eps)
        return hidden

    def prefill(
        self,
        items: list[BatchedUnitRequest],
        slots: Tensor,
        sizes: Tensor,
        positions: Tensor,
    ) -> Tensor:
        qo_indptr = torch.tensor(
            list(accumulate((len(item.inputs) for item in items), initial=0)),
            device="cpu",
            dtype=torch.int32,
        )
        pages = self.prefill_table.update(
            (item.slot, item.start + len(item.inputs)) for item in items
        )
        self.prefill_wrapper.plan(
            qo_indptr,
            *pages,
            self.heads,
            self.kv_heads,
            self.head_dim,
            PAGE_SIZE,
            causal=True,
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )
        embeddings = torch.cat([item.inputs for item in items]).to(self.dtype)
        token_slots = torch.repeat_interleave(slots, sizes, output_size=len(embeddings))
        token_positions = torch.cat(
            [positions[item.start : item.start + len(item.inputs)] for item in items]
        )
        last = (qo_indptr[1:] - 1).to(embeddings.device, non_blocking=True)
        hidden = self.forward(
            embeddings, token_slots, token_positions, self.prefill_wrapper
        )
        return hidden.index_select(0, last)


class GraphBatchState:
    """Stable tensor addresses shared by all attention lengths of a decode width."""

    def __init__(self, pool: BatchedTalkerPool, size: int) -> None:
        self.scratch_positions: Tensor = pool.positions[:size]
        self.slot_ids: Tensor = pool.positions.new_full((size,), pool.scratch_slot)
        self.positions: Tensor = self.scratch_positions.clone()
        self.codes: Tensor = pool.positions.new_zeros(size)
        self.remaining: Tensor = pool.positions.new_zeros(size)
        self.active: Tensor = torch.zeros(size, dtype=torch.bool, device=pool.device)
        self.window: Tensor = pool.positions.new_full(
            (size, pool.spec.repetition_window), -1
        )
        self.window_count: Tensor = pool.positions.new_ones(size)
        self.cursor: Tensor = pool.positions.new_zeros(1)
        self.out: Tensor = pool.positions.new_empty((pool.block, size))
        if pool.fused is not None:
            self.table: PagedKVTable = PagedKVTable(
                size, pool.max_slots + 1, pool.fused.pages_per_slot
            )
            self.device_indices: Tensor = torch.empty_like(
                self.table.indices, device=pool.device
            )
            self.decode_wrapper: BatchDecodeWithPagedKVCacheWrapper = (
                BatchDecodeWithPagedKVCacheWrapper(
                    pool.fused.workspace,
                    kv_layout="NHD",
                    use_cuda_graph=True,
                    paged_kv_indptr_buffer=torch.empty_like(
                        self.table.indptr, device=pool.device
                    ),
                    paged_kv_indices_buffer=self.device_indices,
                    paged_kv_last_page_len_buffer=torch.empty_like(
                        self.table.last_page_len, device=pool.device
                    ),
                )
            )
        else:
            pass

    def plan_decode(
        self, fused: FlashInferTalker, rows: Iterable[tuple[int, int]]
    ) -> None:
        indptr, indices, last = self.table.update(rows)
        # FlashInfer synchronizes a CPU indices copy. Stage it in the registered buffer on the replay stream.
        device_indices = self.device_indices[: len(indices)]
        device_indices.copy_(indices, non_blocking=True)
        self.decode_wrapper.plan(
            indptr,
            device_indices,
            last,
            fused.heads,
            fused.kv_heads,
            fused.head_dim,
            PAGE_SIZE,
            q_data_type=fused.dtype,
            kv_data_type=fused.dtype,
        )

    def route_finished(self, eos: int, scratch_slot: int) -> None:
        # A row can finish on the first replay of a block, long before the next host read.
        self.remaining.masked_fill_(self.codes == eos, 0)
        self.active.copy_(self.remaining > 0)
        self.slot_ids.masked_fill_(~self.active, scratch_slot)
        # Give inactive rows distinct write addresses even though they share one scratch slot.
        self.positions.copy_(
            torch.where(self.active, self.positions, self.scratch_positions)
        )


class BatchedTalkerPool(TalkerKVCache):
    """Keep KV by active turn and batch decode by current work, independent of slot order."""

    def __init__(
        self,
        decoder: TalkerLayers,
        *,
        max_slots: int,
        max_positions: int = 2048,
        block: int = DEFAULT_BLOCK,
        graph: bool = True,
        greedy: bool = False,
        graph_batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32),
    ) -> None:
        if max_slots < 1 or max_positions < 1:
            raise ValueError("Talker slots and positions must be positive")
        elif not graph_batch_sizes or min(graph_batch_sizes) < 1:
            raise ValueError("Talker graph batch sizes must be positive")
        else:
            weight = decoder.emb_code.weight
            self.use_flashinfer: bool = (
                FUSED_KERNELS_AVAILABLE
                and weight.is_cuda
                and weight.dtype in (torch.bfloat16, torch.float16)
            )
            super().__init__(
                decoder,
                slots=max_slots + 1,
                max_positions=max_positions,
                block=block,
                graph=graph,
                greedy=greedy,
                paged=self.use_flashinfer,
            )
        self.max_slots: int = max_slots
        self.scratch_slot: int = max_slots
        self.free_slots: list[int] = list(range(max_slots - 1, -1, -1))
        self.graph_batch_sizes: tuple[int, ...] = tuple(
            sorted(
                {1, *(min(size, max_slots, self.length) for size in graph_batch_sizes)}
            )
        )
        self.max_graph_batch: int = self.graph_batch_sizes[-1]
        self.states: dict[int, GraphBatchState] = {}
        self.graphs: dict[int | tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.fused: FlashInferTalker | None = (
            FlashInferTalker(self) if self.use_flashinfer else None
        )

    def acquire_slot(self) -> int | None:
        return self.free_slots.pop() if self.free_slots else None

    def release_slot(self, slot: int) -> None:
        if not 0 <= slot < self.max_slots or slot in self.free_slots:
            raise ValueError(f"Talker slot {slot} is not in use")
        else:
            self.free_slots.append(slot)

    def prefill(
        self,
        items: list[BatchedUnitRequest],
        slots: Tensor,
        starts: Tensor,
        sizes: Tensor,
    ) -> Tensor:
        """Prefill ragged units in parallel without writing padding into live KV."""
        if self.fused is not None:
            last_hidden = self.fused.prefill(items, slots, sizes, self.positions)
            return self.sample_codes(last_hidden, None)
        elif len(items) == 1:
            item = items[0]
            end = item.start + len(item.inputs)
            positions = self.positions[item.start : end]
            mask = self.positions[:end] <= positions[:, None]
            hidden = self.forward(
                item.inputs[None].to(self.keys.dtype),
                positions,
                mask[None, None],
                slot=item.slot,
            )
            return self.sample_codes(hidden[:, -1], None)
        else:
            steps = max(len(item.inputs) for item in items)
            end = max(item.start + len(item.inputs) for item in items)
        inputs = [item.inputs.to(self.keys.dtype) for item in items]
        if all(len(row) == steps for row in inputs):
            embeddings = torch.stack(inputs)
            valid_rows = None
        else:
            embeddings = pad_sequence(inputs, batch_first=True)
            valid_rows = torch.tensor(
                [
                    i * steps + j
                    for i, row in enumerate(inputs)
                    for j in range(len(row))
                ],
                dtype=torch.long,
                device="cpu",
            ).to(self.device, non_blocking=True)
        positions = (starts[:, None] + self.positions[:steps]).clamp_max_(end - 1)
        mask = self.positions[:end] <= positions[:, :, None]
        hidden = self.forward(
            embeddings, positions, mask[:, None], slot_ids=slots, valid_rows=valid_rows
        )
        return self.sample_codes(hidden[self.positions[: len(items)], sizes - 1], None)

    def step_batch(self, state: GraphBatchState, length: int) -> None:
        embeddings = self.decoder.emb_code(state.codes)
        if self.fused is not None:
            hidden = self.fused.forward(
                embeddings, state.slot_ids, state.positions, state.decode_wrapper
            )
        else:
            positions = state.positions[:, None]
            mask = (self.positions[:length] <= positions)[:, None, None, :]
            hidden = self.forward(
                embeddings[:, None, :], positions, mask, slot_ids=state.slot_ids
            )[:, 0]
        codes = self.sample_codes(hidden, state.window)
        state.out.index_copy_(0, state.cursor, codes[None])
        state.cursor.add_(1)
        state.window.scatter_(
            1,
            (state.window_count % self.spec.repetition_window)[:, None],
            codes[:, None],
        )
        state.window_count.add_(1)
        state.codes.copy_(codes)
        state.positions.add_(1)
        state.remaining.sub_(1)
        state.route_finished(self.spec.audio_eos_id, self.scratch_slot)

    @torch.inference_mode()
    def warm_up(self) -> None:
        """Capture large shapes first so all serial replays can share one workspace."""
        if not self.use_graph or self.graphs:
            return
        elif self.fused is not None:
            lengths = [self.length]
        else:
            lengths = [self.bucket(1)]
        while lengths[-1] < self.length:
            lengths.append(self.bucket(lengths[-1] + 1))
        caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(caller)
        graphs: dict[int | tuple[int, int], torch.cuda.CUDAGraph] = {}
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(stream):
                pool = torch.cuda.graph_pool_handle()
                if self.fused is not None:
                    # Compile the ragged prefill kernels before the first utterance, using only scratch KV.
                    warmup = BatchedUnitRequest(
                        self.scratch_slot, self.decoder.emb_code.weight[:1], 0, 0
                    )
                    self.fused.prefill(
                        [warmup],
                        self.positions.new_full((1,), self.scratch_slot),
                        self.positions.new_ones(1),
                        self.positions,
                    )
                else:
                    pass
                for size in reversed(self.graph_batch_sizes):
                    state = GraphBatchState(self, size)
                    self.states[size] = state
                    if self.fused is not None:
                        state.plan_decode(self.fused, [(self.scratch_slot, 1)] * size)
                    else:
                        pass
                    for length in reversed(lengths):
                        for _ in range(GRAPH_WARMUP_STEPS):
                            state.cursor.zero_()
                            self.step_batch(state, length)
                        state.cursor.zero_()
                        graph = torch.cuda.CUDAGraph()
                        # Avoid a global sync and allocator purge per shape on the serving thread.
                        graph.capture_begin(
                            pool=pool, capture_error_mode="thread_local"
                        )
                        try:
                            self.step_batch(state, length)
                        finally:
                            graph.capture_end()
                        graphs[size if self.use_flashinfer else (size, length)] = graph
        finally:
            caller.wait_stream(stream)
        self.graphs = graphs

    @torch.inference_mode()
    def generate_batch(self, items: list[BatchedUnitRequest]) -> list[list[int]]:
        """Decode one unit per distinct slot, returning S3 codes in request order."""
        if len({item.slot for item in items}) != len(items):
            raise ValueError("Talker units in a batch must have distinct slots")
        else:
            pass
        for item in items:
            if not 0 <= item.slot < self.max_slots:
                raise ValueError(f"Invalid Talker slot {item.slot}")
            elif (
                item.inputs.ndim != 2
                or item.inputs.shape[1] != self.spec.hidden_size
                or not len(item.inputs)
                or item.inputs.device != self.device
            ):
                raise ValueError(
                    "Talker inputs must have shape [tokens, hidden] on the decoder device"
                )
            elif (
                item.start < 0
                or item.max_codes < 0
                or item.start + len(item.inputs) + item.max_codes > self.length
            ):
                raise ValueError(
                    f"Invalid Talker positions for slot {item.slot} of length {self.length}"
                )
            else:
                pass
        if self.use_graph and items and not self.graphs:
            self.warm_up()
        else:
            pass
        result: list[list[int]] = []
        for offset in range(0, len(items), self.max_graph_batch):
            chunk = items[offset : offset + self.max_graph_batch]
            count = len(chunk)
            length = (
                self.length
                if self.use_flashinfer
                else self.bucket(
                    max(
                        item.start + len(item.inputs) + item.max_codes for item in chunk
                    )
                )
            )
            if self.use_graph:
                width = next(size for size in self.graph_batch_sizes if size >= count)
                graph = self.graphs[width if self.use_flashinfer else (width, length)]
            else:
                width = count
                graph = None
            if width not in self.states:
                self.states[width] = GraphBatchState(self, width)
            else:
                pass
            state = self.states[width]
            metadata = torch.tensor(
                [
                    (item.slot, item.start, len(item.inputs), item.max_codes)
                    for item in chunk
                ],
                device="cpu",
                dtype=torch.long,
            ).to(self.device, non_blocking=True)
            slots, starts, sizes, caps = metadata.unbind(dim=1)
            first = self.prefill(chunk, slots, starts, sizes)
            state.slot_ids[:count].copy_(slots)
            state.positions[:count].copy_(starts + sizes)
            state.remaining[:count].copy_(caps)
            state.remaining[count:].zero_()
            state.codes[:count].copy_(first)
            state.window.fill_(-1)
            state.window[:, 0].copy_(state.codes)
            state.window_count.fill_(1)
            state.route_finished(self.spec.audio_eos_id, self.scratch_slot)

            sampled: list[list[int]] = [[] for _ in chunk]
            remaining = [item.max_codes for item in chunk]
            if self.fused is not None:
                cpu_positions = [item.start + len(item.inputs) for item in chunk]
                scratch = (self.scratch_slot, 1)
                rows = [scratch] * width
            else:
                pass
            for i, code in enumerate(first.tolist()):
                if code == self.spec.audio_eos_id:
                    remaining[i] = 0
                elif remaining[i]:
                    sampled[i].append(code)
                else:
                    pass
            # Each returned code needs exactly one KV write, including the code at the cap.
            while (longest := max(remaining)) > 0:
                steps = min(self.block, longest)
                state.cursor.zero_()
                for step in range(steps):
                    if self.fused is not None:
                        # CPU lengths include the current code. The device redirects writes on EOS before the next host read.
                        for i, item in enumerate(chunk):
                            if step < remaining[i]:
                                cpu_positions[i] += 1
                                rows[i] = (
                                    item.slot,
                                    min(cpu_positions[i], self.length),
                                )
                            else:
                                rows[i] = scratch
                        state.plan_decode(self.fused, rows)
                    else:
                        pass
                    if graph is None:
                        self.step_batch(state, length)
                    else:
                        graph.replay()
                for row in state.out[:steps, :count].tolist():
                    for i, code in enumerate(row):
                        if not remaining[i]:
                            continue
                        elif code == self.spec.audio_eos_id:
                            remaining[i] = 0
                        else:
                            remaining[i] -= 1
                            if remaining[i]:
                                sampled[i].append(code)
                            else:
                                pass
            result.extend(sampled)
        return result
