# Yage

Yage is an inference server for one Intel Gaudi2 card. It runs one model:
[NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
Its API is compatible with the OpenAI chat and text completion APIs. This is an alpha release.

## Features

- **Small codebase:** The engine has about 14,600 lines of Rust and 6,300 lines of TPC C kernels.
- **Batch serving:** The server runs many requests together. A new request can start while other requests run.
- **Cache offload:** When the card memory is full, the server moves the cache of completed requests to host memory.
  A later prompt with the same start uses this cache again.
- **Native safetensors:** The server reads the original model files. You do not convert the model.

## Performance

![Speed of Yage and GaudiInfer for prompts from 512 to 512K tokens and for 1 to 8 streams](docs/images/comparison.png)

Yage supports a context of up to 1M tokens. On a cold 1,048,417-token prompt, the server reached 5,041–5,111 tokens/s prefill and 155–168 tokens/s speculative decode (2 drafts) with exact pass-key recall.

We measured Yage and [GaudiInfer](https://github.com/JChen-318/GaudiInfer) (commit `d373111`) on the same Gaudi2 card,
from the same model files, with the same requests. Each server had 8 slots and no prefix cache.
Yage used 2 MTP draft tokens and GaudiInfer used 3. The lines and bars show median values. The shaded areas show the full range.
To repeat the test, use [`compare.py`](scripts/server/compare.py).

## Accuracy

We compared Yage with a [reference emulator](reference/README.md) of the model. The emulator uses PyTorch and copies the number
rounding of the vLLM version for NVIDIA Hopper GPUs. We did not compare Yage with the model on an NVIDIA GPU.

| Test text | Same most probable token | Mean loss: Yage | Mean loss: emulator |
|---|---:|---:|---:|
| 4,096 tokens | 97.2% | 1.7552 | 1.753 |
| 32,768 tokens | 97.7% | 1.3297 | 1.3291 |

Yage also found a hidden key in a prompt of 1,048,417 tokens. The [status page](docs/STATUS.md#quality) gives the details.

## Requirements

- A Linux host with one Gaudi2 (HL-225). The tested host had 64 GiB of RAM.
- 60 GiB of free disk space for the model
- SynapseAI 1.24.2
- The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

## Start the server

1. Read the [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).

2. Download the model.

   ```bash
   export MODEL="$HOME/models/NemoChonk-Nano-95B-A7B-Preview"
   hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 --local-dir "$MODEL"
   ```

3. Download the server.

   ```bash
   curl -LO https://github.com/iIIusi0n/yage/releases/download/v0.1.0-alpha.1/yage-0.1.0-alpha.1-x86_64-linux.tar.gz
   tar xzf yage-0.1.0-alpha.1-x86_64-linux.tar.gz
   cd yage-0.1.0-alpha.1-x86_64-linux
   ```

4. Start the server. Wait for the message `serving on`. This can take more than 10 minutes.

   ```bash
   ./yage --model "$MODEL"
   ```

5. Send a request from a second terminal.

   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"messages": [{"role": "user", "content": "What is 27 plus 15?"}]}'
   ```

To see all options, run `./yage --help`.

## Build from source

You also need the SynapseAI headers, `tpc-clang`, GCC, libclang, and Rust 1.100.1 with rustfmt.
If the build cannot find libclang, set `LIBCLANG_PATH` to its directory.

```bash
git clone https://github.com/iIIusi0n/yage.git
cd yage
cargo install --locked bindgen-cli --version 0.73.2
scripts/build.sh
```

The server is then `target/release/yage`.

## Limits

- **Security:** The server has no authentication, and all clients share one prefix cache. Use it only on a trusted host.
- **Context:** A prompt and its answer can have a maximum of 1,048,576 tokens together.
- **Concurrency:** The server runs a maximum of 16 requests at the same time. Other requests wait.
  To change this number, use `--max-num-seqs`.
- **Memory:** All requests share the cache memory. If this memory becomes full, the server can stop an answer early.
  The `finish_reason` is then `length`.
- **Output format:** The server does not make sure that an answer agrees with a JSON schema.

## More information

The [documentation](https://github.com/iIIusi0n/yage/tree/main/docs) includes the development guide,
the architecture and the measured performance.

Copyright 2026 Kibeom Lee. The license is [Apache-2.0](LICENSE). It does not apply to the model or the Gaudi software.
