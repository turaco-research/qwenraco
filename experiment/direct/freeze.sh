set -eu
shasum -a 256 direct/{selected.txt,setup_data.py,run.py,edit.py,analysis.py,build.py,final.py,states.npy,echo.npy,heads.json,anchor.npz,base-test.json,test.json} direct/stop"$(cat direct/selected.txt)"-validation.json mt_{focus,edit,geometry,metrics}.py translation/{counts.npz,whole.npy} model/model*.safetensors > direct/freeze.sha256
