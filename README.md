<p align="center"><img src="docs/banner.svg" alt="model-inspection: everything a GGUF file says about a model" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no GPU needed" src="https://img.shields.io/badge/GPU-not%20needed-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**model-inspection** opens a GGUF file and shows everything it says about the model: the profile, the chat template, the numbered vocabulary, the special tokens, the merge rules and every tensor. It also finds which tokens have similar vectors and compares two files tensor by tensor. The model is never loaded and the file is never written.

<p align="center"><img src="docs/neighbors.png" alt="The page showing the tokens closest to Paris in Qwen4-35B-A3B: Paris in Chinese, Spanish, Arabic and Italian, London, Berlin, France" width="100%"></p>
<p align="center"><sub>The tokens closest to " Paris" in the input table of Qwen4-35B-A3B: the same city in other languages, then other capitals and France.</sub></p>

[What you can see](#what-you-can-see) · [Quick start](#quick-start) · [Commands](#commands) · [How it works](#how-it-works) · [Limits](#limits) · [Credits](#credits)

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Why

A GGUF file carries much more than weights, and most of it stays hidden until something goes wrong: a chat template that does not match, a stop token that is not the one you expected, a "same" model that is not the same. This puts all of it on one page.

- **Light:** the header of a 49 GB model, with 248,320 tokens and 882 tensors, took 9 seconds. Memory and GPU do not have to fit the model.
- **No inference engine:** Python, numpy and the file are enough.
- **Text you can take away:** the vocabulary and the merge rules are also written as plain `.tsv` files.

## What you can see

| Tab | What it shows |
| --- | --- |
| Card | A summary (layers, experts, context, license, who made, quantized or altered it, when the file says so) and every key in the file. |
| Chat template | The full text of each template. |
| Vocabulary | Every token with its number, with search by number or by text. Spaces and line breaks are visible, so `␣download` and `download` do not look the same. |
| Special tokens | Start, end, padding, image, thinking and tool tokens, each with its role. |
| Merge rules | Which pieces the tokenizer joins, in order. |
| Tensors | Name, shape, type and size of each one, and the total per type. |
| Token neighbors | The 30 tokens whose input vectors point most in the same direction. |
| Compare | Two files side by side: how far apart each tensor is, and what changed in the keys, the chat template, the vocabulary and the merge rules. |

<p align="center"><img src="docs/special-tokens.png" alt="The special tokens of Qwen4-35B-A3B with the role of each one" width="100%"></p>

## Quick start

You need Python 3.9 or newer. Tested on Windows 11 and Linux with Python 3.14; not tested on macOS.

```
git clone https://github.com/Aero-by-AI/model-inspection
cd model-inspection
pip install -r requirements.txt
python server.py /path/to/MODEL.gguf
```

Then open http://127.0.0.1:8766. More models can be added on the page. For a split GGUF give any one part; the others are found by name.

## Commands

Everything also works without the page:

| Command | What it gives |
| --- | --- |
| `python model_inspection.py extract MODEL.gguf` | Writes all the parts to `models/<name>/` and prints the summary. |
| `python model_inspection.py find MODEL.gguf " download"` | The tokens with this text, or the token with this number. |
| `python model_inspection.py neighbors MODEL.gguf " Paris"` | The tokens with the most similar input vector. |
| `python model_inspection.py compare A.gguf B.gguf` | What differs between two files. |

```
python model_inspection.py neighbors Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf " download"

closest to ␣download (number 4003), 0.54 GB read in 3.2 s
0.519    97277  下载
0.502    29478  ␣downloads
0.479     8315  ␣Download
0.477    31404  ␣downloading
0.447    11049  Download
```

## How it works

- **Card, vocabulary, merge rules and tensors** come from the header of the file. No weight is read.
- **Token neighbors** reads the input table (`token_embd`) in pieces and measures the cosine between one token and all the others.
- **Compare** first looks at the raw bytes. When they differ, it turns both tensors into numbers and gives the size of the difference: `100 * norm(A - B) / norm(A)`. This part reads both files in full.
- **The page** is served only to your own computer. With `--host 0.0.0.0` others on the network can read what was extracted, but opening files, neighbors and compare still work only on the computer that runs it.

## Limits

- **The card repeats what the file claims.** If whoever made the file left out that the model was altered, the card cannot tell.
- **Similar vectors are not the same as similar meaning.** The input table is only the first step of the model; the layers after it change everything.
- **Compare sees the weights after quantization.** Two files quantized separately, or by different methods, can differ a little in every tensor even if nobody edited the model.
- **A weight type the `gguf` package cannot decode** still shows up in the list of tensors, but neighbors and compare say it is not readable.
- **Big endian files and GGUF version 1** are not read.

<details>
<summary><b>Run the tests</b></summary>

```
python test_model_inspection.py
```

Creates tiny models on the spot and checks each part, the comparison, damaged files and the server.
</details>

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**model-inspection** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). These parts are our own work:

| Tool | What it does |
| --- | --- |
| Header reader | Reads the keys and the place of each tensor, also when the weight type is unknown. |
| Numbered vocabulary | Every token with its number and its real text, searchable, with invisible characters written out. |
| Token roles | Says what each special token is for, from the keys of the file and from the thinking and tool tags. |
| Token neighbors | Cosine over the input table, in pieces, without loading the model. |
| Compare | Tensors, keys, chat template, vocabulary and merge rules of two files. |

### The idea behind these tools

Editing the weights of a model in real time, directly in GPU memory while it runs, is the idea by Josué Iñaki Pico (Aero-by-AI) that started all of this. It became [live-weights](https://github.com/Aero-by-AI/live-weights). Other ideas of ours in that project, with the name each one has there:

- **Partial load:** send layers from VRAM to RAM and back while the model stays loaded, or start the engine from a skeleton, a copy of the model that is almost empty, and pull in only the weights you want.
- **Agent sandbox:** a closed place where the model studies and edits its own weights.
- **Validation:** plain code, not an AI, decides whether an edit made the model better.
- **Pulse:** fix a wrong answer with the smallest change it can find, starting where touching the model helps most.
- **Steering directions:** find the direction of a behavior and turn it on or off.
- **Targeted answer edit:** change one answer and measure how far the change spreads.
- **Persistent edits:** put the chosen edits back when the model reloads.
- **Expert pruning:** cut pieces of the model for as long as harder and harder sums stay exact.
- **Tensor names:** the model names its own parts, from what breaks when each one is zeroed.
- **State map:** every test adds to a map of the model, like charting a brain.
- **Activation trace:** follow each word through the layers and see which parts of the model a question used.
- **Debugger:** stop a running model at a layer, look at its state, change it and let it go on.

In progress, not published yet:

- **A language for weights:** a programming language that compiles straight into weight edits, applied while the model is loaded.
- **Layer rotation:** turn a whole layer to shorten the way to the answer. An experiment: so far it has not improved the model.
- **Live region search:** run [Heretic](https://github.com/p-e-w/heretic) (by p-e-w, AGPL-3.0) on a model that is already loaded, to find regions such as emotions. Running it live is our idea; Heretic is not ours.

### From others

The code is our own; no third-party file was copied.

| Here | From | License |
| --- | --- | --- |
| Decoding the quantized weights and the names of the types | the [`gguf` package](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) of llama.cpp | MIT |
| Cosine between token vectors | a known technique | |
| The model in the examples | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen, converted to GGUF | Apache-2.0 |

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

## Updates

- **27 Dec 2026:** License changed to MIT.
- **26 Dec 2026:** First public version.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
