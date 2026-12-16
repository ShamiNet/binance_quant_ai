import asyncio,tempfile,unittest
from pathlib import Path
from datetime import datetime,timezone
from unittest.mock import patch,AsyncMock,MagicMock
from execution.paper_trial import PaperTrial
from notifications.paper_five_alerts import enqueue
from api import paper_five_routes as routes
class FifteenDeliveryTests(unittest.IsolatedAsyncioTestCase):
 async def test_fifteen_queue_delivered_by_shared_worker_without_orders(self):
  with tempfile.TemporaryDirectory() as folder:
   five=PaperTrial(Path(folder)/'five.db');fifteen=PaperTrial(Path(folder)/'fifteen.db');fifteen.state['telegram']=True
   at=int(datetime.now(timezone.utc).timestamp()*1e3)
   enqueue(fifteen,'BTC/USDT:15m:test','opened','15m test payload',at)
   signal=asyncio.Event();notifier=MagicMock();notifier.is_configured=True
   async def send(text):signal.set();return True
   notifier.send_text=AsyncMock(side_effect=send)
   cash=fifteen.state['cash']
   with patch.object(routes,'engine',return_value=five),patch.object(routes,'comparisons',return_value={}),patch('api.paper_trial_routes.engine',return_value=fifteen),patch.object(routes,'TelegramNotifier',return_value=notifier):
    task=asyncio.create_task(routes.send_alerts())
    try:
     await asyncio.wait_for(signal.wait(),2)
     self.assertEqual(fifteen.state['zone_alert_outbox'],[])
     self.assertEqual(fifteen.state['cash'],cash)
     notifier.send_text.assert_awaited_once()
    finally:
     task.cancel()
     with self.assertRaises(asyncio.CancelledError):await task
if __name__=='__main__':unittest.main()
