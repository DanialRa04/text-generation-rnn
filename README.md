# Shakespeare Text Generation RNN

A character-level language model that learns from Shakespeare and generates new text one character at a time. The project cleans up my original NLP notebook into a reproducible GRU workflow with a chronological validation split and saved results.

## Dataset

The included `data/shakespeare.txt` file is the public-domain Shakespeare corpus used in the original notebook. The notebook uses the first 300,000 characters so training remains practical on a CPU, with the final 10% reserved for validation.

## Approach

- Encode each unique character as an integer.
- Build 100-character input/target sequences.
- Train an embedding, a 256-unit GRU, and a dense next-character classifier.
- Use early stopping and restore the best validation weights.
- Sample new characters with adjustable temperature.

## Run

```bash
python -m pip install -r requirements.txt
jupyter notebook shakespeare-text-generation.ipynb
```

Run the notebook from the repository root so the relative dataset path resolves correctly. Training is configured for a bounded CPU run; a GPU is optional.

## Results

The clean CPU run completed eight epochs in 42.5 seconds. Its best validation cross-entropy was `1.8029`, corresponding to a character-level perplexity of `6.07`. The notebook also saves learning curves and a generated sample beginning with `JULIET:`.

## Limitations

This is a small character model trained on a corpus slice. It learns spelling, punctuation, speaker labels, and local style more readily than plot, factual consistency, or long-range meaning. Generated text is an imitation of corpus patterns, not an authentic Shakespeare passage.
