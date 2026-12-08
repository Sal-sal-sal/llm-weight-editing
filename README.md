# LLM Weight Editing Experiment

An experiment in directly editing a quantized 1.1B language model without gradient descent.
The selected candidate replaced 72 feed-forward tensors with tensors from a compatible base model while retaining the original attention and other weights.

On a small held-out set of 10 coding and reasoning tasks, the original model passed 5 and the selected candidate passed 8.
This is one small custom evaluation, not a general performance estimate.
See [REPORT.md](REPORT.md) for methodology and limitations and [results-round-2](results-round-2/) for the recorded outputs.

## Reproduction

The scripts expect the exact original and base GGUF blobs in `~/.ollama/models/blobs`, identified by their hashes in `edit_weights.py`.
The original edited GGUF is not included because it was not found in the recorded location.
To create a candidate once those two source files are available, run:

```sh
python3 edit_weights.py restore-ffn-all ./edited.gguf
```

Use the matching Ollama model and generation configuration for evaluation.
The archived report describes the original environment and evaluation conditions.
Model weights retain their original upstream license and terms.
