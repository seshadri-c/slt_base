# slt_base: Transformer baseline for sign language translation on PHOENIX-2014-T

A compact PyTorch baseline that translates continuous sign language video into German text.
Videos of the RWTH-PHOENIX-Weather 2014T corpus are turned into frame-level features with a pretrained I3D network, and a
standard encoder-decoder Transformer (6 layers, 8 heads, d_model 512, d_ff 2048) is trained on those features to produce the
German sentence word by word.

The pipeline is deliberately simple (features are extracted once, offline), which makes it a convenient starting point
for sign language translation experiments. The Transformer follows the "Annotated Transformer" style of implementation.

## Figures

Both plots were drawn from the log files committed in this repository (`output.txt`, `train.txt`, `dev.txt`, `test.txt`).

**PHOENIX-2014-T inference logs.** `inference.py` prints each target/predicted pair and the running BLEU
(`torchtext.data.metrics.bleu_score` x 100) over all sentences decoded so far. The curves show that running value.
The logs are partial: 3,201 train, 519 dev and 642 test sentences, not the full splits.

![Running BLEU in the PHOENIX inference logs](docs/phoenix_running_bleu.png)

| Log | Sentences logged | Last running BLEU (x100) |
|-----|-----------------:|-------------------------:|
| `train.txt` (train split) | 3,201 | 21.89 |
| `dev.txt` (dev split) | 519 | 11.20 |
| `test.txt` (test split) | 642 | 9.69 |

These are cumulative BLEU values on the partially decoded splits with greedy decoding, as printed by the script. They are
not a full, official evaluation and should not be quoted as final PHOENIX-2014-T results.

**Transformer sanity run on Multi30k.** `output.txt` is the log of a German-to-English run on the Multi30k dataset
(29,000 / 1,014 / 1,000 sentence pairs; this is the "real world example" used to check the Transformer code, not PHOENIX). It
shows the loss printed after each epoch's train and validation phases (the log has 123 such pairs; training had resumed up to epoch 138).
The BLEU field in that log is empty, so no BLEU number is claimed for Multi30k.

![Multi30k loss curves](docs/multi30k_loss.png)

## Pipeline

1. **Feature extraction** (`feature_extraction/`): each video (a folder of frames from the PHOENIX "fullFrame-210x260px" release) is
   resized to 224x224, scaled to [-1, 1], and passed through an I3D network (`pytorch_i3d.py`, 400-class RGB model
   loaded from `models/rgb_imagenet.pt`, not included). The intermediate feature maps are saved as `.npy` files per video.
2. **Data loading** (`data_loader.py`, `make_vocab.py`): a target vocabulary is built from the training corpus with the
   spaCy German tokenizer (`<s>`, `</s>`, `<blank>` plus all words). Each sample is the saved `Mixed_4f.npy` feature of a video (flattened to a
   163,072-dimensional vector per time step) and the German sentence read from the last `|`-separated column of
   the `PHOENIX-2014-T.{train,dev,test}.corpus.csv` annotation files.
3. **Model** (`make_transformer_model.py`, `transformer/`): encoder-decoder Transformer; the source embedding is a linear layer from
   163,072 features to 512, the target embedding is a standard lookup table, with sinusoidal positional encoding and Xavier initialisation.
4. **Training** (`train.py`): label smoothing (0.1), the Noam warm-up learning-rate schedule (4,000 warm-up steps, Adam), batch size 1,
   per-time-step loss/backward to save memory (`loss_backprop.py`), a checkpoint saved every epoch, validation on dev, and greedy decoding (max 60 tokens) with running BLEU after each epoch.
5. **Inference** (`inference.py`): loads the latest checkpoint and greedily decodes, printing target, prediction and running BLEU.

## Contents

| File | Description |
|------|-------------|
| `feature_extraction/feature_extract.py` | Runs I3D over every video folder and writes feature `.npy` files. |
| `feature_extraction/data_loader_fe.py` | Frame loader for feature extraction. |
| `feature_extraction/pytorch_i3d.py` | I3D network definition. |
| `data_loader.py` | PHOENIX feature/caption dataset, tokenisation, masks. |
| `make_vocab.py` | Builds the word-to-id dictionaries from the training annotations. |
| `make_transformer_model.py`, `transformer/` | Transformer building blocks (attention, encoder, decoder, embeddings, masks, generator). |
| `training_setup.py`, `optimizer.py`, `label_smoothing.py`, `loss_backprop.py` | Masks, Noam optimiser, label-smoothing loss, memory-efficient backward pass. |
| `train.py` | Training, validation, checkpointing, greedy decoding and BLEU. |
| `inference.py` | Checkpoint decoding and running BLEU. |
| `toy_example.py` | Copy-task sanity check for the Transformer on random data. |
| `real_world_example.py` | Multi30k German-English training example. |
| `make_data_ready.py` | Downloads and unpacks Multi30k (used by the example). |
| `script1.sh` | Minimal launcher for `train.py` (add your own scheduler directives and environment activation). |
| `requirements.txt` | Pinned environment (torch 1.5.1, torchtext 0.6.0, spaCy 2.3.5). |
| `output.txt`, `train.txt`, `dev.txt`, `test.txt` | Logs referred to above (machine-specific directory prefixes in them were replaced by `<path>`; no numbers were changed). |

## How to run

This section is inferred from the code. The scripts use relative placeholder paths that you need to adapt to where you keep the data.

1. Create an environment from `requirements.txt` (`pip install -r requirements.txt`, then `python -m spacy download de_core_news_sm`).
2. Obtain RWTH-PHOENIX-Weather 2014T (see the citation below) and a pretrained RGB I3D checkpoint at `feature_extraction/models/rgb_imagenet.pt`.
3. The scripts expect (as placeholders; change them to match your layout) the dataset at `./data/PHOENIX-2014-T/` (annotations in `annotations/manual`, frames in `features/fullFrame-210x260px`), extracted features in `./phoenix_features/{train,dev,test}`, and checkpoints in `./checkpoints/`.
   Edit the path variables at the top of / inside `main()` of `feature_extraction/feature_extract.py`, `data_loader.py`, `train.py` and `inference.py` if yours differ,
   then run `python feature_extraction/feature_extract.py` (enable the split you need in `main()`; only `dev` is active by default).
4. Train with `python train.py` (`resume = True` expects an existing checkpoint; set it to `False` for a fresh run).
5. Decode with `python inference.py`. As committed, it builds its loader from the train split; change `train_path` to `test_path` to decode the test split.

## Citation and credits

Dataset and the method this baseline follows:

- Necati Cihan Camgoz, Simon Hadfield, Oscar Koller, Hermann Ney, Richard Bowden.
  "Neural Sign Language Translation." CVPR 2018 (introduces RWTH-PHOENIX-Weather 2014T).
- Necati Cihan Camgoz, Oscar Koller, Simon Hadfield, Richard Bowden.
  "Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation." CVPR 2020.
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
- Carreira and Zisserman, "Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset", CVPR 2017 (I3D).

This repository is a simplified baseline and does not reproduce the joint recognition-and-translation model of Camgoz et al. (2020).

Author: Seshadri Mazumder (<https://seshadri-c.github.io>).
