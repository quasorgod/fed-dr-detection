"""In-process wire format (report Section 4.7).

Payload = raw bytes of every tensor/field in the message (what a minimal binary
wire format would carry). The same rule is used for FedKD and FedAvg, so the
NFR2 reduction is apples-to-apples."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from common.utils import raw_nbytes


@dataclass
class LogitUpdate:                       # node -> server (FedKD)
    node_id: str
    logits: torch.Tensor                 # float32 [public_batch, 5]
    sample_count: int
    class_counts: list[int] | None = None  # only sent if fedlc.prior_source=class_counts

    def payload_bytes(self) -> int:
        return raw_nbytes({"node_id": self.node_id, "logits": self.logits.float(),
                           "sample_count": self.sample_count, "class_counts": self.class_counts})


@dataclass
class WeightUpdate:                      # node -> server (FedAvg baseline only)
    node_id: str
    state_dict: dict
    sample_count: int

    def payload_bytes(self) -> int:
        return raw_nbytes({"node_id": self.node_id, "state_dict": self.state_dict,
                           "sample_count": self.sample_count})


@dataclass
class GlobalModelUpdate:                 # server -> nodes
    round: int
    model_state_dict: dict
    epsilon_spent: float = 0.0
    extra: dict = field(default_factory=dict)
