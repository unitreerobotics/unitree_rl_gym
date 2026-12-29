"""Export a single step of a TorchScript policy produced by play.py."""

import argparse
import inspect
from pathlib import Path

import torch
from torch import nn


class LSTMPolicy(nn.Module):
    """Pass the recurrent state through the ONNX graph instead of mutating buffers."""

    def __init__(self, policy):
        super().__init__()
        # Reload the weights into an LSTM with a scriptable forward method.
        rnn = policy.memory
        self.memory = nn.LSTM(rnn.input_size, rnn.hidden_size, rnn.num_layers)
        self.memory.load_state_dict(rnn.state_dict())
        self.actor = policy.actor

    def forward(self, obs, hidden, cell):
        output, (hidden, cell) = self.memory(obs.unsqueeze(0), (hidden, cell))
        return self.actor(output.squeeze(0)), hidden, cell


def export_policy(policy_path, output_path):
    policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
    inputs = ["obs"]
    outputs = ["actions"]
    if hasattr(policy, "memory"):
        args = (
            torch.zeros(1, policy.memory.input_size),
            torch.zeros_like(policy.hidden_state),
            torch.zeros_like(policy.cell_state),
        )
        inputs.extend(["hidden", "cell"])
        outputs.extend(["next_hidden", "next_cell"])
        policy = torch.jit.script(LSTMPolicy(policy).eval())
    else:
        # The MLP actor starts with a linear layer.
        args = (torch.zeros(1, next(policy.parameters()).shape[1]),)

    # TorchScript inputs require the legacy exporter on newer PyTorch versions.
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        policy, args, str(output_path), opset_version=17,
        input_names=inputs, output_names=outputs, **options,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path, help="TorchScript policy (.pt), not a training checkpoint")
    parser.add_argument("output", type=Path, help="New ONNX file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    export_policy(args.policy, args.output)
    print(f"Exported policy to {args.output}")
