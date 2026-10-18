"""Continue with revised code after the original coordinator exits normally."""
from response_core import *
import os,traceback
if (C/'immediate-queue-authorization.json').exists():
 save(C/'amended-manager-superseded.json',dict(reason='Immediate coordinator owns revised production; no duplicate submission'));sys.exit(0)
placeholder=C/'production-submission.json'
if placeholder.exists() and json.loads(placeholder.read_text()).get('amendment_handoff_only'):
 os.replace(placeholder,C/'coordinator-handoff-placeholder.json')
import manage
try:manage.main()
except Exception:
 save(C/'coordinator-amended-error.json',dict(traceback=traceback.format_exc()));manage.finish('incomplete_amended_execution_error');raise
