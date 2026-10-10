"""Remove only this task's regenerated Ni inference after complete scalar/spectral archival."""
import task as t
import numpy as np
import zipfile

def main():
    plan=t.read(t.C/'plan.json');points=[p for p in plan['points'] if p['material']=='NiBr2'];indices=t.read(t.C/'Ni-prediction-index.json')
    receipts=t.OUT/'inference-cleanup';receipts.mkdir(exist_ok=True);count=0;size=0
    for archive in sorted((t.OUT/'structures').glob('*.npz')):
        receipt=receipts/(archive.stem+'.json')
        if receipt.exists():continue
        try:
            with np.load(archive) as z:
                sid=str(z['structure_id']);ev=z['prediction'];comp=z['first_order'];mae=z['MAE'];hashes=list(map(str,z['source_hashes']))
                assert ev.shape==(22,16,936) and ev.dtype==np.float64 and np.isfinite(ev).all()
                assert comp.shape==(22,2,3) and np.isfinite(comp).all() and mae.shape==(22,2) and np.isfinite(mae).all()
                assert len(hashes)==22 and all(len(h)==64 for h in hashes)
        except (OSError,ValueError,EOFError,zipfile.BadZipFile):continue # Writer has not finished this new archive.
        records=[]
        for point,h in zip(points,hashes):
            path=t.Path(indices[point['directory']][sid]);root=t.Path(point['directory'])/'outputs'
            assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
            assert root.resolve().is_relative_to((t.OUT/'points').resolve())
            assert t.read(t.Path(point['directory'])/'source-integrity.json')['unchanged']
            assert (t.Path(point['directory'])/'config.toml').is_file()
            if path.exists():
                assert t.sha(path)==h
                with t.h5py.File(path) as f:assert f['entries'].dtype==np.complex128
                records.append(dict(path=str(path),sha256=h,bytes=path.stat().st_size,checkpoint=point['source'],mode=point['mode'],epoch=point['epoch'],config=str(t.Path(point['directory'])/'config.toml')))
        # Write the concrete regeneration bindings before removing any task-generated files.
        t.save(receipt,dict(structure_id=sid,spectrum_archive=str(archive),spectrum_archive_sha256=t.sha(archive),preserved=['full 16x936 float64 spectra for all22 checkpoints','DFT occupied spectra','both valence and occupied first-order onsite/hopping components','matrix MAE','original inference SHA256','source checkpoints, float64 input graph and exact configurations'],policy='only current-task reproducible inference; no retained source removed',records=records))
        for record in records:
            t.Path(record['path']).unlink();count+=1;size+=record['bytes']
    print('Archived task inference removed',count,'files',round(size/2**30,3),'GiB',flush=True)

if __name__=='__main__':main()
