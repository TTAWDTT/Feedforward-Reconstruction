"""Extend the candidate pool with the lower crop experiment. Preserve the initial IDs."""
from pitch import *
import shutil
def extend():
    verify_plan(PLAN+EXTRA_PLAN)
    ref=CACHE/'pool'
    orig=read(ref/'views.json')[:len(PLAN)]
    for q in read(CACHE/'pitch/views.json'):
        dest='v%02d'%len(orig)
        for sub,ext in [('rgb','.png'),('ranges','.npy')]:
            shutil.copyfile(CACHE/'pitch'/sub/(q['name']+ext),ref/sub/(dest+ext))
        orig.append(dict(q,name=dest))
    save(ref/'views.json',orig)
if __name__=='__main__':extend()
