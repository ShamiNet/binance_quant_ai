import math,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from execution.paper_five import PaperFive,evaluate,STEP
class FiveTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.engine=PaperFive(Path(self.tmp.name)/'five.db');self.engine.configure(True,True,False)
  self.book={'bids':[[99.99,10]],'asks':[[100.,10]]}
  self.market={'active':True,'spot':True,'limits':{'cost':{'min':5}}}
  self.decision={'ready':True,'reasons':[],'timestamp':STEP*199,'price':100.,'stop_loss':99.,'take_profit_1':102.,'setup':'breakout','atr':1.}
 def enter(self):
  with patch('execution.paper_five.evaluate',return_value=self.decision):
   self.engine.consider_five('BTC/USDT',[],self.book,self.market,lambda q:math.floor(q*1e6)/1e6,STEP*200)
 def test_no_future_candle_and_closed15_only(self):
  rows=[[STEP*i,100+i*.01,101+i*.01,99+i*.01,100+i*.01,10] for i in range(240)]
  self.assertEqual(evaluate(rows[:200],STEP*200),evaluate(rows[:200]+[[STEP*200,999,999,1,999,999]],STEP*200))
  self.assertFalse(evaluate(rows,STEP*250)['ready'])
 def test_readiness_is_actual_gate_count_not_win_probability(self):
  rows=[[STEP*i,100+i*.01,101+i*.01,99+i*.01,100+i*.01,10] for i in range(240)]
  result=evaluate(rows,STEP*240)
  self.assertEqual(len(result['checks']),5)
  self.assertEqual(result['readiness_pct'],sum(c['passed'] for c in result['checks'])/5*100)
  self.assertEqual(result['ready'],all(c['passed'] for c in result['checks']))
  self.assertEqual(result['volume_ratio'],1.)
  snapshot=self.engine.snapshot()
  self.assertGreater(snapshot['next_candle_close_ms'],snapshot['server_now_ms'])
 def test_partial_progress_tracks_real_volume_without_passing_gate_early(self):
  rows=[[STEP*i,100+i*.01,101+i*.01,99+i*.01,100+i*.01,10] for i in range(240)]
  before=evaluate(rows,STEP*240)
  rows[-1][5]=11
  after=evaluate(rows,STEP*240)
  self.assertGreater(after['technical_progress_pct'],before['technical_progress_pct'])
  self.assertEqual(after['readiness_pct'],before['readiness_pct'])
  self.assertFalse(after['checks'][2]['passed'])
  self.assertFalse(after['ready'])
  self.assertLess(after['technical_progress_pct'],100)
  self.assertEqual(after['completed_conditions'],sum(c['passed'] for c in after['checks']))
 def test_persistent_isolated_wallet_and_roundtrip_costs(self):
  self.enter();pos=self.engine.state['position'];self.assertIsNotNone(pos)
  self.assertLessEqual(pos['cost'],10.)
  self.assertAlmostEqual(self.engine.state['cash']+pos['cost'],25.)
  self.engine.update_exit('BTC/USDT',{'bids':[[102.,10]],'asks':[[102.01,10]]},STEP*201)
  trade=self.engine.state['trades'][-1]
  self.assertAlmostEqual(trade['pnl'],trade['gross_pnl']-trade['total_fees'])
  self.engine.save();self.assertEqual(PaperFive(self.engine.path).state['cash'],self.engine.state['cash'])
  self.assertEqual(self.engine.snapshot()['settings']['timeframe'],'5m')
 def test_time_exit_and_cooldown(self):
  self.enter();self.engine.update_exit('BTC/USDT',self.book,STEP*213)
  self.assertEqual(self.engine.state['trades'][-1]['reason'],'time_exit')
  self.enter();self.assertIsNone(self.engine.state['position'])
 def test_bad_depth_and_daily_limit_never_debit(self):
  self.book['bids']=[[99.99,1e-8]];self.enter();self.assertEqual(self.engine.state['cash'],25.)
  self.engine.state['daily_pnl']=-.75;self.enter();self.assertIsNone(self.engine.state['position'])
 def test_alert_only_never_opens(self):
  self.engine.configure(True,False,False);self.enter();self.assertIsNone(self.engine.state['position'])
if __name__=='__main__':unittest.main()
