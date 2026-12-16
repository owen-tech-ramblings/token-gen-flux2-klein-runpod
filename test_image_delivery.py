import base64
import hashlib
import io
import json
import time
import unittest
from unittest.mock import Mock, patch
from PIL import Image
import image_delivery as delivery


class ImageDeliveryTests(unittest.TestCase):
    def capability(self):
        value='a'*32
        return {'id':value,'url':delivery.ORIGIN+'/api/image/worker-transfers/'+value,
                'token':str(int(time.time())+3600)+'.'+'b'*64,'chunk_bytes':delivery.CHUNK_BYTES,
                'max_bytes':delivery.MAX_BYTES,'max_images':4}

    def test_wrapper_returns_compact_original_png_descriptors(self):
        cap=self.capability();buf=io.BytesIO();Image.new('RGBA',(32,32),(1,2,3,123)).save(buf,format='PNG')
        raw=buf.getvalue(); uploaded={}
        def request(transfer,method,suffix,body):
            self.assertEqual(transfer,cap)
            if method=='PUT': uploaded[suffix]=body;return {'ok':True}
            index=int(suffix.split('/')[1]);manifest=json.loads(body)
            self.assertEqual(manifest['provider_id'],'provider-job')
            self.assertEqual(manifest['sha256'],hashlib.sha256(raw).hexdigest())
            self.assertEqual(b''.join(v for k,v in uploaded.items() if k.startswith(f'/{index}/')),raw)
            return {'ok':True,'image':{'type':'api_transfer','id':cap['id'],'index':index,'filename':f'image_{index}.png','bytes':len(raw),'sha256':manifest['sha256']}}
        original=Mock(return_value={'images':[{'type':'base64','data':base64.b64encode(raw).decode(),'filename':'native.png'}]*4})
        with patch.object(delivery,'request',side_effect=request): result=delivery.wrap_handler(original)({'id':'provider-job','input':{'image_transfer':cap}})
        self.assertEqual(len(result['images']),4);self.assertLess(len(json.dumps(result)),2000)
        self.assertNotIn('data',result['images'][0]);self.assertNotIn('token',json.dumps(result))
        with patch.object(delivery,'request',side_effect=delivery.DeliveryError('upload failed')):
            self.assertEqual(delivery.wrap_handler(original)({'id':'provider-job','input':{'image_transfer':cap}}),{'error':'upload failed'})

    def test_delivery_rejects_untrusted_destination_and_false_ack(self):
        cap=self.capability(); original=Mock()
        for change in [{'url':'https://other.test/upload'},{'url':cap['url']+'?token=x'},{'id':'../escape'},{'token':'1000000000.'+'b'*64},{'chunk_bytes':1},{'max_images':5}]:
            self.assertIn('error',delivery.wrap_handler(original)({'id':'provider-job','input':{'image_transfer':{**cap,**change}}}))
        original.assert_not_called()
        buf=io.BytesIO();Image.new('RGB',(8,8),'red').save(buf,format='PNG')
        result={'images':[{'type':'base64','data':base64.b64encode(buf.getvalue()).decode()}]}
        with patch.object(delivery,'request',return_value={'ok':True,'image':{'type':'api_transfer'}}):
            with self.assertRaises(delivery.DeliveryError):delivery.deliver(result,cap,"provider-job")
        with patch.object(delivery,'build_opener') as opener:
            response=opener.return_value.open.return_value.__enter__.return_value
            response.status=200;response.read.return_value=b'{"ok": true}'
            self.assertTrue(delivery.request(cap,'PUT','/0/chunks/0',b'png')['ok'])
            sent=opener.return_value.open.call_args.args[0]
            self.assertEqual(sent.full_url,cap['url']+'/0/chunks/0')
            self.assertEqual(sent.get_header('Authorization'),'Bearer '+cap['token'])
        self.assertIsNone(delivery.NoRedirect().redirect_request(None,None,302,'',{},'https://other.test'))


class InputTransferTests(unittest.TestCase):
    def test_originals_verified_before_inference(self):
        cap = ImageDeliveryTests().capability()
        source = b'a' * (delivery.CHUNK_BYTES + 23)
        mask = b'mask'
        entries = [{'name': name, 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
                   for name, body in [('source.png', source), ('mask.png', mask)]]
        job = {'id': 'test-job', 'input': {'image_transfer': cap, 'image_inputs': entries}}
        handler = Mock(return_value={'error': 'stop before inference'})
        wrapped = delivery.wrap_handler(handler)
        with patch.object(delivery, 'request', side_effect=[source[:-23], source[-23:], mask]) as fetch:
            self.assertEqual(wrapped(job), handler.return_value)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(fetch.call_args.args[2], '/inputs/1/chunks/0')
            self.assertEqual(json.loads(fetch.call_args.args[3]), {'provider_id': job['id']})
            self.assertEqual(fetch.call_args.kwargs['expected_bytes'], len(mask))
        inputs = handler.call_args.args[0]['input']
        self.assertNotIn('image_inputs', inputs)
        self.assertEqual([base64.b64decode(x['image']) for x in inputs['images']], [source, mask])
        handler.reset_mock()
        with patch.object(delivery, 'request', return_value=b'bad'):
            self.assertIn('verification failed', wrapped(job)['error'])
        entries[0]['name'] = '../source.png'
        with patch.object(delivery, 'request') as fetch:
            self.assertIn('Invalid', wrapped(job)['error'])
            fetch.assert_not_called()
        handler.assert_not_called()


if __name__ == '__main__':
    unittest.main()
