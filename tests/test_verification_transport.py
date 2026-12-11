import unittest
import urllib.request


class VerificationTransportTests(unittest.TestCase):
    def test_redirect_never_receives_an_authorization_header(self):
        from deployment.verify_server import NoRedirect
        source = urllib.request.Request('https://quant.example/health',
                                        headers={'Authorization': 'Bearer test-sentinel'})
        for destination in ('http://different.example/target', 'https://different.example/target'):
            redirected = NoRedirect().redirect_request(source, None, 302, 'Found', {}, destination)
            self.assertIsNone(redirected)
