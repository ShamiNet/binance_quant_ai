import math,tempfile,unittest
from pathlib import Path
from execution.paper_five import STEP,evaluate
from execution.paper_five_comparison import evaluate_challenger,ComparisonFive
class ComparisonTests(unittest.TestCase):
 def test_no_future_and_regime(self):
  rows=[[i*STEP,100+i*.02,101+i*.02,99+i*.02,100+i*.02,10] for i in range(240)]
  for mode in ['pullback_v2','breakout_v2']:
   a=evaluate_challenger(rows[:200],200*STEP,mode)
   b=evaluate_challenger(rows[:200]+[[200*STEP,999,999,1,999,999]],200*STEP,mode)
   self.assertEqual(a,b);self.assertEqual(a['regime'],'trending')
   self.assertEqual(a['ready'],all(c['passed'] for c in a['checks']))
 def test_wallets_and_baseline_independence(self):
  with tempfile.TemporaryDirectory() as folder:
   a=ComparisonFive(Path(folder)/'a.db','pullback_v2');b=ComparisonFive(Path(folder)/'b.db','breakout_v2')
   a.state['cash']=22.;a.save()
   self.assertEqual(b.state['cash'],25.)
   self.assertEqual(a.snapshot()['settings']['strategy'],'pullback_v2')
 def test_no_inactivity_promotion_and_baseline_hook_unchanged(self):
  from execution.paper_five_promotion import promotion
  from execution.paper_five import PaperFive
  empty={'trades':0,'wins':0,'net_usdt':0.,'max_drawdown_pct':0.}
  report={'folds':[{'results':{key:dict(empty) for key in ['baseline_v1','pullback_v2','breakout_v2']}} for _ in range(3)]}
  self.assertEqual(promotion(report)['eligible'],[])
  rows=[[i*STEP,100+i*.02,101+i*.02,99+i*.02,100+i*.02,10] for i in range(240)]
  with tempfile.TemporaryDirectory() as folder:
   self.assertEqual(PaperFive(Path(folder)/'base.db').evaluate_signal(rows,240*STEP),evaluate(rows,240*STEP))
 def test_bearish_market_rejected(self):
  rows=[[i*STEP,200-i*.02,201-i*.02,199-i*.02,200-i*.02,10] for i in range(240)]
  self.assertFalse(evaluate_challenger(rows,240*STEP,'breakout_v2')['ready'])
if __name__=='__main__':unittest.main()
