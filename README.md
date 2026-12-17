### Overview

This repository is meant as a proof of concept for how paraboloid neurons can be used to achieve slightly worse translation performance with significantly fewer parameters (31%) by replacing the entire feed-forward component of a transformer with a single paraboloid neuron layer.

|   Model           |  Parameters | Validation BLEU | Test BLEU |
| ----------------- |  -------- | -------- | -------- | 
| ```Transformer```, baseline       | 60,524,544 | 30.81 | 35.19 |
| ```Transformer```, paraboloid feed forward        |  41,631,744 | 29.06 | 32.91 | 


# Using paraboloid neurons to train the original Transformer model on WMT-ENFR with PyTorch

Paraboloid neuron demonstration of the [GeoND Library](https://geond.tech) for [PyTorch](http://pytorch.org/) on the WMT-ENFR dataset. If you are interested in trying out the library on your own datasets, please refer to the ["How to use"](https://geond.tech/docs/v1.2/howtouse.html#) section of the documentation. This repository uses Version 1.2 of the GeoND Library. You can find download instructions for the free versions of the library here: [https://geond.tech/download/](https://geond.tech/download/). Adapted from [https://github.com/Euswbnix/Machine_translation](https://github.com/Euswbnix/Machine_translation).

## Paraboloid neurons

A paraboloid neuron is a second degree neuron that only involves twice as many parameters as a linear neuron. This is achieved by using the definition of a paraboloid as the locus of points that are equidistant from a directrix hyperplane and a focal point. The decision boundary of a linear neuron is **w**<sup>T</sup>**x**=0 (**w** is the weight vector and **x** is the input point), whereas for a paraboloid neuron is (**h**<sup>T</sup>**x**)<sup>2</sup> - ||**x**-**p**||<sub>2</sub><sup>2</sup>=0 (**h** is the directrix and **p** is the focus). These are illustrated below:

![Decision boundaries](./decisionboundaries.png)

The math equations behind them with the corresponding linear neuron equations are summarized below:

![Paraboloid neuron cheat sheet](./PNCS.png)

## Requirements
- Linux only.
- Python 3.9+, use of a virtual environment recommended.
- Install the rest of the requirements by running:
```
pip install -r requirements.txt
```
- (Optional) Download the pre-trained models by running:
```
wget -i models.txt
```

## IMPORTANT
Including any layer with paraboloid neurons requires a specialized optimizer. As of version 1.1, the GeoND Library includes an adaptation of Adam and AdamW and as of version 1.2 some previous issues have been fixed. In order to properly train a network that includes paraboloid neurons with Adam(W), we need to define:
```
        self.optimizer = gpt.GeoNDAdam(
            self.model.parameters(),
            lr=0.0,  # will be set by scheduler
            betas=(0.9, 0.98, 0.9999),
            eps=1e-9,
        )

```

## Preliminaries

### 1. Download WMT14 en-fr data
```bash
# Full corpus is ~40M pairs. 10M is plenty for Base; drop the cap for a full run.
python scripts/download_wmt_enfr.py --output-dir data --max-train-samples 10000000
```
Downloads train / valid (newstest2013) / test (newstest2014).

### 2. Clean the corpus
```bash
python scripts/clean_data_enfr.py
```
Drops empty, too-short, too-long, non-Latin-script, and high-frequency
boilerplate pairs. Writes `data/train.clean.en` and `data/train.clean.fr`.

### 3. Train BPE tokenizer
```bash
python scripts/train_tokenizer.py \
    --inputs data/train.clean.en data/train.clean.fr \
    --model-prefix data/spm_enfr \
    --vocab-size 32000
```
Produces `data/spm_enfr.model` and `data/spm_enfr.vocab` (shared en-fr BPE,
32K vocab). Both sides share Latin script so shared BPE is well-behaved
(unlike zh-en).

**Recommended**: pass `--character-coverage 1.0` (the script's default is
still 0.9995 for historical reasons). The en-fr v1.1 run uses full coverage
to keep rare accented French characters in-vocabulary.

## Pre-trained models evaluation



## Train from scratch


### 4. Train the model
```bash
# Transformer Base on en-fr (~60M params, ~2 hours on RTX 5090)
python train.py --config configs/base_en_fr.yaml
```

**Graceful interrupt:** Press `Ctrl+C` once to save a checkpoint and exit cleanly. Press twice to force-quit without saving.

**Resume from checkpoint:**
```bash
python train.py --config configs/base_en_fr.yaml \
    --resume checkpoints/base_enfr/interrupted_step_12345.pt
```

**Monitor with TensorBoard:**
```bash
tensorboard --logdir checkpoints/base_enfr/logs
```

### 6. Evaluate BLEU on a test set
```bash
python scripts/eval_bleu.py \
    --ckpt checkpoints/base_enfr/averaged.pt \
    --config configs/base_en_fr.yaml \
    --src data/test.en --ref data/test.fr \
    --out outputs/test.averaged.fr
```


## References
- Original repository: [https://github.com/Euswbnix/Machine_translation](https://github.com/Euswbnix/Machine_translation)
- GeoND Library documentation: [https://geond.tech/geond-docs/](https://geond.tech/geond-docs/)
- Paraboloid Neurons: [https://geond.tech/wp-content/uploads/2024/06/NPDBINNCP.pdf](https://geond.tech/wp-content/uploads/2024/06/NPDBINNCP.pdf)
