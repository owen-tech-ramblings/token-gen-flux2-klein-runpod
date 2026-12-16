"""Match the model's native raw text format and fail before sampling on loss."""


def literal_tokens(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']
    recovered = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if recovered != text:
        raise ValueError('H3 could not encode the complete prompt exactly. No image was generated.')
    return [(token, 1.0) for token in ids]
