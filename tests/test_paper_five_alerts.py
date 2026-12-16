import tempfile,unittest,copy
from pathlib import Path
from execution.paper_five import PaperFive
from notifications.paper_five_alerts import entry_alerts,exit_alerts
class AlertTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.trial=PaperFive(Path(self.tmp.name)/'wallet.db');self.trial.state['zone_alerts']=True
  self.book={'bids':[[99.99,10]],'asks':[[100.,10]]};self.at=5*60*int(1e6)
  self.c=dict(timestamp=1,ready=False,price=100.,stop_loss=98.,take_profit_1=104.,breakout_distance_pct=.2,ema20_distance_pct=2.,checks=[dict(label='اتجاه 15 دقيقة',passed=True),dict(label='اتجاه 5 دقائق',passed=True),dict(label='الحجم',passed=False)])
  self.trial.state['candidates']['BTC/USDT']=self.c
 def entry(self):entry_alerts(self.trial,'النسخة الحالية','BTC/USDT',self.book,self.at)
 def test_near_is_conditional_dedup_persisted_and_no_wallet_change(self):
  self.entry();self.entry();queue=self.trial.state['zone_alert_outbox'];self.assertEqual(len(queue),1)
  self.assertIn('الحجم',queue[0]['message']);self.assertEqual(self.trial.state['cash'],25.)
  self.trial.save();again=PaperFive(self.trial.path);self.assertEqual(len(again.state['zone_alert_outbox']),1)
  self.c['timestamp']=2;self.entry();self.assertEqual(len(queue),1)
 def test_bad_trend_and_disabled_do_not_alert(self):
  self.c['checks'][0]['passed']=False;self.entry();self.assertNotIn('zone_alert_outbox',self.trial.state)
  self.trial.state['zone_alerts']=False;self.c['checks'][0]['passed']=True;self.entry();self.assertNotIn('zone_alert_outbox',self.trial.state)
 def test_ready_blocked_is_not_called_executed(self):
  self.c.update(ready=True,block_reason='فارق الأسعار مرتفع');self.entry()
  msg=self.trial.state['zone_alert_outbox'][0]['message'];self.assertIn('مانع التنفيذ',msg);self.assertNotIn('تم الشراء الافتراضي',msg)
 def test_sell_alert_only_for_existing_position_and_actual_close(self):
  before=dict(symbol='BTC/USDT',opened_ms=self.at-1000,stop_loss=98.,take_profit_1=100.1)
  self.trial.state['position']=dict(before)
  exit_alerts(self.trial,'V2','BTC/USDT',self.book,before,self.at)
  self.assertEqual(self.trial.state['zone_alert_outbox'][0]['kind'],'near_target')
  self.trial.state['position']=None;self.trial.state['trades']=[dict(reason='target_1',exit_price=100.1,pnl=.02)]
  exit_alerts(self.trial,'V2','BTC/USDT',self.book,before,self.at)
  self.assertEqual(self.trial.state['zone_alert_outbox'][-1]['kind'],'closed')
 def test_old_open_position_not_announced_as_new_purchase(self):
  self.trial.state['position']=dict(symbol='BTC/USDT',opened_ms=self.at-60000)
  self.entry();self.assertNotIn('zone_alert_outbox',self.trial.state)
if __name__=='__main__':unittest.main()
