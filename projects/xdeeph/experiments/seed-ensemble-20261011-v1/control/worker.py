import sys
import ensemble as e
t=e.js(e.C/sys.argv[1])[int(sys.argv[2])]
if t['mode']=='mechanism':e.mechanism(t['combo'])
else:e.wide_one(t['combo'],t['sid'],t['mode']=='pilot')
