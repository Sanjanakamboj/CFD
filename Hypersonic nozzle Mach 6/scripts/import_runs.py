"""Import only named, local Fluent result files from the remote export."""
from zipfile import ZipFile
from pathlib import Path
import sys, re, shutil, hashlib
path=Path(__file__).resolve().parents[1]/'runs'
path.mkdir(exist_ok=True)
for item in sys.argv[1:]:
    with ZipFile(item) as z:
        assert z.testzip() is None
        for name in z.namelist():
            assert re.fullmatch(r'(?:(?:moc24|moc48|moc96|cone24|cone48|cone96|lam)(?:_[a-z](?:_exit\.csv|\.ip)|\.txt)|(?:pilot|grids|viscous|means)\.trn)',name),name
            payload=z.read(name)
            assert len(payload)>120,name
            (path/name).write_bytes(payload)
        print(len(z.namelist()),'verified result files')
