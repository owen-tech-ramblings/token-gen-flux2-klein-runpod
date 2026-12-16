"""Bypass SD embedding and escape syntax for H3's raw Qwen token stream."""
import hashlib
from pathlib import Path
import shutil


UPSTREAM = '3d95db60db5951c07856159dcd25180ea90ef3cf65f4fe6f12e7f927a849e949'


def configure(directory):
    source = directory / 'minimax.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != UPSTREAM:
        raise RuntimeError('Review the changed upstream H3 tokenizer before building.')
    text = source.read_text(encoding='utf-8')
    start = text.index('            token_batches = getattr(self, self.clip).tokenize_with_weights(', text.index('class MiniMaxH3Tokenizer('))
    end = text.index('        def add_vision(', start)
    # Keep the native image blocks, labels, token order and return format intact.
    body = '''            from .token_gen_literal import literal_tokens
            entries.extend(literal_tokens(getattr(self, self.clip).tokenizer, s))

'''
    updated = text[:start] + body + text[end:]
    compile(updated, str(source), 'exec')
    shutil.copyfile(Path(__file__).with_name('token_gen_literal.py'), directory / 'token_gen_literal.py')
    source.write_text(updated, encoding='utf-8')


if __name__ == '__main__':
    configure(Path('/comfyui/comfy/text_encoders'))
