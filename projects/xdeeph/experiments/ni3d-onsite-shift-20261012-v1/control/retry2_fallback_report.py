from onsite_lib import *
import runpy
if not (E/'final-completion.json').exists():
 runpy.run_path(str(E/'control/retry2_report.py'),run_name='__main__')
 runpy.run_path(str(E/'control/retry2_supplement.py'),run_name='__main__')
else:print('Primary report complete; existing supplement job handles supplementary tables.',flush=True)
