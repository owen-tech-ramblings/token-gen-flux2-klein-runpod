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
