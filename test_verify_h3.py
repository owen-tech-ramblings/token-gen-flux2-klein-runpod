import hashlib
import unittest
from unittest.mock import Mock

from verify_h3 import checked_handler


class PromptTest(unittest.TestCase):
    def test_exact_h3_conditioning_and_changed_prompt(self):
        prompt = '  Use <Picture 1>.\n字 “Å” (blue:1.2)\n\n{red|green}  '
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        graph = {'6': {'class_type': 'MiniMaxH3ImageConditioning', 'inputs': {'prompt': prompt}},
                 '13': {'inputs': {'positive': ['6', 0]}}}
        job = {'input': {'workflow': graph, 'prompt_sha256': digest}}
        render = Mock(return_value={'images': [{'data': 'synthetic'}]})
        checked = checked_handler(render)
        self.assertEqual(checked(job)['prompt_sha256'], digest)
        self.assertEqual(graph['6']['inputs']['prompt'], prompt)
        for changed in (prompt.strip(), prompt + ' Extra instructions', ['40', 0]):
            graph['6']['inputs']['prompt'] = changed
            self.assertIn('error', checked(job))
        render.assert_called_once_with(job)
        resize = {'input': {'workflow': {str(i): {'class_type': kind} for i, kind in
                                       enumerate(('LoadImage', 'ImageScaleBy', 'SaveImage'))}}}
        self.assertEqual(checked(resize), render.return_value)
        self.assertEqual(render.call_count, 2)

    def test_plain_token_sequence_must_round_trip(self):
        from token_gen_literal import literal_tokens
        text = '  \\(Café\\)\nembedding:logo (x:1.3)  字\n'
        ids = list(text.encode('utf-8'))
        tokenizer = Mock(return_value={'input_ids': ids})
        tokenizer.decode.return_value = text
        self.assertEqual(literal_tokens(tokenizer, text), [(i, 1.0) for i in ids])
        tokenizer.assert_called_once_with(text, add_special_tokens=False, truncation=False)
        tokenizer.decode.return_value = text[:-1]
        with self.assertRaisesRegex(ValueError, 'complete prompt'):
            literal_tokens(tokenizer, text)
