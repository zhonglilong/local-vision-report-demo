import base64
import copy
import http.client
import io
import json
import threading
import unittest
from unittest.mock import patch
from PIL import Image
import app

def image_url(fmt='PNG', size=(100, 80)):
    output = io.BytesIO()
    Image.new('RGB', size, 'white').save(output, format=fmt)
    mime = 'png' if fmt == 'PNG' else 'jpeg'
    return 'data:image/' + mime + ';base64,' + base64.b64encode(output.getvalue()).decode('ascii')

class ImageTests(unittest.TestCase):
    def test_png(self):
        url, checks = app.normalise_image(image_url())
        self.assertTrue(url.startswith('data:image/jpeg;base64,'))
        self.assertEqual(checks['original_size'], [100, 80])

    def test_jpeg(self):
        self.assertEqual(app.normalise_image(image_url('JPEG'))[1]['submitted_size'], [100, 80])

    def test_resize(self):
        self.assertEqual(app.normalise_image(image_url(size=(2000, 1000)))[1]['submitted_size'], [1600, 800])

    def test_reject_url(self):
        with self.assertRaises(ValueError): app.normalise_image('https://example.com/image.png')

    def test_reject_fake_content(self):
        with self.assertRaises(ValueError): app.normalise_image('data:image/png;base64,aGVsbG8=')

    def test_reject_mismatched_mime(self):
        with self.assertRaises(ValueError): app.normalise_image(image_url().replace('image/png', 'image/jpeg'))

    def test_reject_oversize(self):
        with self.assertRaises(ValueError): app.normalise_image('data:image/png;base64,' + 'A' * (app.MAX_IMAGE * 4 // 3 + 129))

    def test_reject_bad_base64(self):
        with self.assertRaises(ValueError): app.normalise_image('data:image/png;base64,@@@')

    def test_remove_metadata(self):
        output = io.BytesIO()
        exif = Image.Exif(); exif[270] = 'private description'
        Image.new('RGB', (32, 32), 'red').save(output, format='JPEG', exif=exif)
        original = 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')
        clean, _ = app.normalise_image(original)
        with Image.open(io.BytesIO(base64.b64decode(clean.partition(',')[2]))) as result:
            self.assertEqual(len(result.getexif()), 0)

class AnalysisTests(unittest.TestCase):
    def test_mock_no_network(self):
        with patch('app.provider_call', side_effect=AssertionError('Network must not run')):
            result = app.analyze({'images': [image_url()]}, app.Config())
        self.assertEqual(result['mode'], 'mock')
        self.assertIn('固定', result['notice'])

    def test_two_images(self):
        self.assertEqual(len(app.analyze({'images': [image_url(), image_url()]}, app.Config())['image_checks']), 2)

    def test_image_count(self):
        for images in ([], [image_url()] * 3):
            with self.subTest(count=len(images)):
                with self.assertRaises(ValueError): app.analyze({'images': images}, app.Config())

    def test_missing_consent(self):
        with self.assertRaises(ValueError): app.analyze({'images': [image_url()]}, app.Config(True, 'qwen', 'test-model', 'test-key'))

    def test_live_payload_with_local_stub_only(self):
        calls = []
        def stub(config, payload):
            calls.append(payload)
            return {'choices': [{'message': {'content': json.dumps(app.mock_report(), ensure_ascii=False)}}]}
        result = app.analyze({'images': [image_url()], 'confirmed_remote': True}, app.Config(True, 'qwen', 'test-model', 'test-key'), stub)
        self.assertEqual(result['mode'], 'live')
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['model'], 'test-model')
        self.assertEqual(calls[0]['max_tokens'], 1800)
        self.assertIn('data:image/jpeg;base64,', calls[0]['messages'][1]['content'][2]['image_url']['url'])
        self.assertNotIn('test-key', json.dumps(result))

    def test_invalid_model_output(self):
        def stub(config, payload): return {'choices': [{'message': {'content': 'not JSON'}}]}
        with self.assertRaises(ValueError):
            app.analyze({'images': [image_url()], 'confirmed_remote': True}, app.Config(True, 'qwen', 'test-model', 'test-key'), stub)

    def test_strict_report(self):
        bad = copy.deepcopy(app.mock_report()); bad['observations'][0]['dimension'] = 'personality'
        with self.assertRaises(ValueError): app.validate_report(bad)

    def test_report_needs_limitations(self):
        bad = app.mock_report(); bad['limitations'] = []
        with self.assertRaises(ValueError): app.validate_report(bad)

    def test_config_missing(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaises(ValueError): app.load_config(True)

class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = app.DemoServer(('127.0.0.1', 0), app.Config())
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join(timeout=2)

    def call(self, method='GET', path='/', data=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_address[1], timeout=5)
        try:
            conn.request(method, path, body=data, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.read().decode('utf-8')
        finally:
            conn.close()

    def post(self, body=None, headers=None):
        default = {'Content-Type': 'application/json', 'X-Demo-Token': self.server.token}
        default.update(headers or {})
        return self.call('POST', '/api/analyze', json.dumps(body or {'images': [image_url()]}), default)

    def test_home(self):
        code, text = self.call()
        self.assertEqual(code, 200); self.assertNotIn('__DEMO_TOKEN__', text)
        self.assertIn(self.server.token, text)

    def test_status(self):
        code, text = self.call(path='/api/status')
        self.assertEqual(code, 200); self.assertEqual(json.loads(text)['mode'], 'mock')

    def test_valid_upload(self):
        code, text = self.post()
        self.assertEqual(code, 200); self.assertEqual(json.loads(text)['mode'], 'mock')

    def test_missing_token(self):
        self.assertEqual(self.post(headers={'X-Demo-Token': ''})[0], 403)

    def test_wrong_origin(self):
        self.assertEqual(self.post(headers={'Origin': 'https://example.com'})[0], 403)

    def test_wrong_host(self):
        self.assertEqual(self.call(headers={'Host': 'example.com'})[0], 403)

    def test_no_file_browsing(self):
        self.assertEqual(self.call(path='/app.py')[0], 404)

    def test_bad_content_type(self):
        self.assertEqual(self.post(headers={'Content-Type': 'text/plain'})[0], 415)

    def test_bad_json(self):
        self.assertEqual(self.call('POST', '/api/analyze', '{', {'Content-Type': 'application/json', 'X-Demo-Token': self.server.token})[0], 422)

    def test_concurrent_guard(self):
        self.server.analysis_lock.acquire()
        try: self.assertEqual(self.post()[0], 409)
        finally: self.server.analysis_lock.release()

    def test_live_budget_guard(self):
        old = self.server.config
        self.server.config = app.Config(True, 'qwen', 'test-model', 'never-a-real-key')
        self.server.live_calls = app.MAX_LIVE_CALLS
        try:
            with patch('app.provider_call', side_effect=AssertionError('Must not call external API')):
                self.assertEqual(self.post({'images': [image_url()], 'confirmed_remote': True})[0], 429)
        finally:
            self.server.config = old; self.server.live_calls = 0

if __name__ == '__main__':
    unittest.main()
