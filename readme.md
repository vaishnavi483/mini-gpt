# Mini-GPT from Scratch - Milestone 1: Bigram Baseline

## Goal
Build a character-level GPT language model from scratch in PyTorch,
trained on Tiny Shakespeare. This milestone sets up the complete pipeline
(data processing, tokenization, training, evaluation and text generation)
and trains a bigram baseline that later models must beat.

## Dataset
- Tiny Shakespeare: 1,115,394 characters
- Character-level vocabulary: 65 tokens
  (`\n !$&',-.3:;?A-Za-z`)
- 90% / 10% split: 1,003,854 train tokens, 111,540 validation tokens

## Files
| File | Purpose |
|---|---|
| tokenizer.py | Character-level encode/decode (with round-trip self-test) |
| data.py | Loading, train/val split, random batching of (x, y) pairs |
| model.py | Bigram language model (with shape self-test) |
| train.py | Training loop, train/val evaluation, checkpointing, loss plot |
| generate.py | Text sampling from a saved checkpoint, with temperature |

## How to run
    pip install -r requirements.txt
    python tokenizer.py      # tokenizer self-test
    python data.py           # dataset stats + example batch
    python model.py          # model shape test
    python train.py          # train the bigram baseline
    python generate.py --temperature 0.8

## Training setup
| Setting | Value |
|---|---|
| Model | Bigram (65 x 65 lookup table) |
| Parameters | 4,225 |
| Optimizer | AdamW, learning rate 1e-2 |
| Batch size | 32 |
| Context length (block_size) | 8 |
| Training steps | 3,000 |
| Device | CPU |
| Training time | ~10 seconds |

## Results
| Model | Params | Train loss | Val loss |
|---|---|---|---|
| Random guess (ln 65) | - | 4.174 | 4.174 |
| Bigram (step 0, untrained) | 4,225 | 4.731 | 4.724 |
| **Bigram (step 3000, trained)** | 4,225 | **2.461** | **2.490** |

Loss during training:

| Step | Train | Val |
|---|---|---|
| 0 | 4.731 | 4.724 |
| 300 | 2.811 | 2.825 |
| 600 | 2.543 | 2.568 |
| 900 | 2.493 | 2.509 |
| 1500 | 2.467 | 2.492 |
| 3000 | 2.461 | 2.490 |

![Loss curve](results/loss_curve.png)

### Sample output (temperature 1.0)

    And t er an wiayoil, devend w ounkswhthishit r bet y hal a ho ffe hobeour
    Ty
    ; cennke you tis thal reaincame iconcck avetelouseiere.
    Nes, hongry lefran oun y git ort.
    I n m stoouust,
    ARD:
    VAnge Imithenl buros, n ENCIURD wh lllomarnd l and bavisee bed Le y lllererispr

More samples at different temperatures are in `results/samples_bigram.txt`.

## Observations
- **Loss dropped from 4.73 to 2.49 (about 47% lower)**, so the model learned
  real character-pair statistics instead of guessing randomly.
- **Most learning happens early:** loss falls to ~2.5 within 900 steps and then
  flattens. A bigram model reaches its limit quickly.
- **No overfitting:** train (2.461) and val (2.490) loss stay very close, because
  a 4,225-parameter table is too small to memorize the text.
- **Generated text** has realistic word lengths, spacing, punctuation, line breaks
  and speaker-style lines (`ARD:`, `S:`), plus a few real words ("And", "you",
  "and", "bed"). But it is mostly gibberish, because each prediction sees only
  **one** previous character.
- **Temperature:** lower values (0.7) give safer, more repetitive text; higher
  values (1.5) give more random text.

## Limitation of this baseline
The bigram model has no memory of context. It cannot learn that "Romeo" is
usually followed by a colon or that words follow grammar, because it only ever
looks at the last character. This is the problem self-attention solves.

## Next steps
1. Single-head causal self-attention, so each character can look at all previous characters
2. Multi-head attention + feed-forward layer + residual connections + LayerNorm
3. Stack these into a full transformer; target val loss of about 1.5
4. Hyperparameter study, final evaluation and report
