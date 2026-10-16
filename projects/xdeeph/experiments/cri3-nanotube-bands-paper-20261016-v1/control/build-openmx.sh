#!/bin/bash
set -euo pipefail
install_root=/share/lws/environments/openmx-3.9-overlap
cd "$install_root"
tar -xzf openmx3.9-complete.tar.gz
cd openmx3.9/source
tar -xzf ../../patch3.9.9.tar.gz
cp ../../overlap_only_patch/openmx.c ../../overlap_only_patch/truncation.c .
export I_MPI_ROOT=/data/apps/intel/2025.3.1/mpi/2021.17
export PATH=$I_MPI_ROOT/bin:/data/apps/intel/2025.3.1/compiler/2025.3/bin:$PATH
export LD_LIBRARY_PATH=$I_MPI_ROOT/lib:/data/apps/intel/2025.3.1/compiler/2025.3/lib:/data/apps/intel/2025.3.1/mkl/2025.3/lib:${LD_LIBRARY_PATH:-}
python3 - <<'PY'
from pathlib import Path
p=Path('makefile');text=p.read_text();Path('makefile.upstream').write_text(text)
import re
mkl='/data/apps/intel/2025.3.1/mkl/2025.3'
hdf='/share/lws/environments/openmx-3.9-overlap/hdf5-dev/usr/include/hdf5/serial'
vals={'CC':f'mpicc -O2 -fopenmp -fcommon -fgnu89-inline -I{mkl}/include/fftw -I{hdf}', 'FC':'mpif90 -O2 -fopenmp -fallow-argument-mismatch', 'LIB':f'-L{mkl}/lib -Wl,-rpath,{mkl}/lib -Wl,-rpath,/data/apps/intel/2025.3.1/mpi/2021.17/lib -lmkl_scalapack_lp64 -lmkl_blacs_intelmpi_lp64 -lmkl_intel_lp64 -lmkl_sequential -lmkl_core /usr/lib/x86_64-linux-gnu/libhdf5_serial.so.103 -lgfortran -lpthread -lm -ldl'}
for k,v in vals.items():
 text,n=re.subn(r'^'+k+r'\s*=.*$',k+' = '+v,text,flags=re.M);assert n>=1,(k,n)
p.write_text(text)
PY
make -j1 openmx
