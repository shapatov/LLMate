# LLMate
LLMate is a chess engine that combines a transformer model with a fail-soft alpha-beta search. 
The model looks at the position and predicts which moves are good and the position's evaluation, which are then used by the search.

Estimated 3180 CCRL Blitz, measured in 402 games against Stash 30-36 on an RTX 4060 Ti, simulating a high-end machine at CCRL's 2'+1" time control.

## Architecture
### The model
- An encoder-only transformer, 16 layers, 12 heads, 768-dimensional embeddings, in total about 118M parameters.
- Input: 69 tokens - 64 represent squares, 4 represent castling rights and 1 - the en-passant file. The board is always mirrored so the side to move is white.
- Policy head: a logit for each of the 4096 possible moves, illegal moves are masked out and the rest are softmaxed. Underpromotions aren't implemented yet.
- Value head: a single win-probability logit, converted to centipawns for the search.
- Trained on positions from the [Lichess evaluation database](https://database.lichess.org/#evals), then fine-tuned to improve the model on endgames.

### The search
- Iterative deepening with fail-soft alpha beta.
- Nodes where the model is confident in the move search fewer moves and unlikely moves cost more depth in the search.
- Quiescence search over captures, ordered by the policy, with stand-pat from the model's value head.
- More moves are searched at the root and when in check.
- PV move ordering, and an easy move early exit when the policy and search are both confident in a move.
- A simple cache for the calls to the model, since they're expensive.

## Installation
Requires Python 3.12 or higher and, for a usable speed, an NVIDIA GPU with CUDA.

```sh
git clone https://github.com/shapatov/llmate
cd llmate
pip install torch chess numpy
```

Download `llmate.pt` from the [Releases](https://github.com/shapatov/llmate/releases) page or from [Hugging Face](https://huggingface.co/shapatov/LLMate) and put it next to `uci.py`.

## Usage
LLMate is UCI-compliant, so it works with any chess GUI.
Add it as an engine with:

- Linux / macOS: `llmate`
- Windows: `llmate.bat`

The first `isready` takes a few seconds while the model is loaded and compiled.

### UCI options

| Option     | Default     | Description |
|------------|-------------|-------------|
| Hash       | 1024        | Size of the evaluation cache in MB |
| Device     | cuda        | `cuda` or `cpu`. Set it before the first `isready`.|
| Clear Hash |             | Empties the cache |
| Ponder     | false       | Think on the opponent's time |
| Model      | llmate.pt   | Path to the weights |

## Rating

| Opponent  | Games | Score | Performance |
|-----------|-------|-------|-------------|
| Stash 30  | 102   | 52    | 3160 |
| Stash 32  | 100   | 37.5  | 3152 |
| Stash 34  | 100   | 32.5  | 3189 |
| Stash 36  | 100   | 31    | 3236 |
| Total     | 402   |       | 3182 |

The Stash versions have known CCRL Blitz ratings and served as anchors. The games were played on an
RTX 4060 Ti + Ryzen 5 7600X.

- Stash got 63+0.53 s, CCRL's 2'+1" scaled to the 7600X, which is 1.9x faster than CCRL's reference CPU.
- LLMate got 198+1.65 s, which is 2'+1" * 1.65. An RTX 5090 + Ryzen 9 9950X searches 1.65x more nodes per
  second than the 4060 Ti machine, so this simulates LLMate playing 2'+1" on top-end hardware.
- Both machines used Python 3.13, cuBLAS 13.11, raised GC thresholds and jemalloc.

## Contribution
Feel free to suggest improvements or create pull requests. I know my code is horribly written and I'm not looking to fix that. 