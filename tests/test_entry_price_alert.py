import unittest
from execution.paper_trial import entry_price_evidence,paper_alert
class EvidenceTests(unittest.TestCase):
 def test_signed_drift_range_and_snapshot_not_notification_price(self):
  e=entry_price_evidence(55.96,56.2,'2026-12-15T20:00:00+00:00')
  self.assertAlmostEqual(e['entry_drift_pct'],(56.2/55.96-1)*100)
  self.assertAlmostEqual(e['allowed_entry_low'],55.79212)
  self.assertAlmostEqual(e['allowed_entry_high'],56.12788)
  self.assertGreater(e['entry_drift_abs_pct'],.3)
  text=paper_alert('SOL/USDT','منع التنفيذ',dict(e,entry_price=55.96,block_reason='ابتعد السعر عن الدخول المرجعي'))
  for value in ['56.2','55.79212','56.12788','أفضل عرض بيع','مانع التنفيذ','2026-12-15T20:00:00']:self.assertIn(value,text)
 def test_below_reference_and_missing_value(self):
  self.assertLess(entry_price_evidence(100,99.5,'UTC')['entry_drift_pct'],0)
  self.assertEqual(entry_price_evidence(None,99,'UTC'),{})
 def test_open_fill_does_not_replace_original_reference(self):
  e=entry_price_evidence(100,100.1,'UTC')
  text=paper_alert('BTC/USDT','فتح',dict(e,entry_price=100.15,simulated_entry=100.15))
  self.assertIn('الدخول المرجعي: 100 USDT',text)
  self.assertIn('التنفيذ الافتراضي مع الانزلاق: 100.15',text)
if __name__=='__main__':unittest.main()
