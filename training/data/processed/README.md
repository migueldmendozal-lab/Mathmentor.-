# Processed dataset output

prepare_data.py writes train.bin, val.bin and tokenizer.json here. These files are generated locally and are excluded from Git because they can be very large.

The tokenizer vocabulary must match model.vocab_size in config.json (32,768). Keep the tokenizer file with every checkpoint; weights alone are not a usable language model.
