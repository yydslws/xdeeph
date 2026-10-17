"""Explicitly recorded geometry-only shell repair; numerical core unchanged."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1')
import sys
import nc_workflow as workflow
from nc_shells import Response
workflow.Response=Response
if __name__=='__main__':workflow.run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
