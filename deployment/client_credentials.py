"""SSH credential courier. The deployment client encrypts stdout immediately."""
import json
import sys
from dotenv import dotenv_values

values = dotenv_values(sys.argv[1] if len(sys.argv) > 1 else '/opt/binance_quant_ai/.env')
print(json.dumps({'api_token': values.get('QUANT_API_TOKEN'),
                  'strategy_token': values.get('STRATEGY_ADMIN_TOKEN')}))
