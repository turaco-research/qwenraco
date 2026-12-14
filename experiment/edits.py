"""Static weight operations. Every variant starts from the original BF16 data."""
from evaluate import *
import hashlib

def unit(x):return x/(np.linalg.norm(x)+1e-12)

def bits(a):
    return np.array(a.view(mx.uint16))

def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def published(m):
    # Reconstitute Takehi et al.'s p50c control and verify both hashes.
    diff=np.load('reference/edit.npz')
    for j,item in enumerate(read('reference/manifest')['tensors']):
        layer=m.layers[int(item['name'].split('.')[3])].mlp.down_proj
        b=bits(layer.weight).copy()
        assert digest(b)==item['base_sha256']
        b.flat[diff[f't{j}_idx']]=diff[f't{j}_val']
        assert digest(b)==item['edited_sha256']
        layer.weight=mx.array(b).view(mx.bfloat16)
