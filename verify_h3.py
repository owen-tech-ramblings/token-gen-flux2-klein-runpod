"""Validate the actual conditioning input before passing the graph to ComfyUI."""
import hashlib
import hmac


def checked_handler(handler):
    def checked(job):
        payload = job['input']
        graph = payload['workflow']
        # The existing deterministic resize graph never runs a model.
        nodes = {item.get('class_type') for item in graph.values()}
        if len(graph) == 3 and nodes in ({'LoadImage', 'ImageScale', 'SaveImage'},
                                          {'LoadImage', 'ImageScaleBy', 'SaveImage'}):
            return handler(job)
        node = graph.get('6', {})
        prompt = node.get('inputs', {}).get('prompt')
        expected = payload.get('prompt_sha256')
        if (node.get('class_type') != 'MiniMaxH3ImageConditioning'
                or graph.get('13', {}).get('inputs', {}).get('positive') != ['6', 0]
                or not isinstance(prompt, str) or not prompt.strip()
                or not isinstance(expected, str) or not expected.isascii()
                or not hmac.compare_digest(hashlib.sha256(prompt.encode('utf-8')).hexdigest(), expected)):
            return {'error': 'H3 prompt integrity check failed. No image was generated.'}
        result = handler(job)
        if isinstance(result, dict) and result.get('images'):
            result = dict(result, prompt_sha256=expected)
        return result
    return checked
