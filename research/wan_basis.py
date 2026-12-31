"""Measure shared subspaces in real AniSora activations. Never approximate the render."""
import ctypes as c
import math

if __package__:
    from . import wan_live as w
else:
    import wan_live as w


def sample_rows(batch, spatial):
    if spatial < 16 or batch % spatial or batch < spatial * 2:
        raise ValueError("Expected full groups of video patches")
    # The same 16 positions in up to eight successive latent time slices.
    return [frame * spatial + col * spatial // 16
            for frame in range(min(batch // spatial, 8)) for col in range(16)]


class Probe(w.Distributed):
    """Use the existing local GGML projector, observing its unmodified outputs."""
    def __init__(self, native, a):
        super().__init__(native, a, None)
        a.basis_dir.mkdir(mode=0o700)
        self.spatial = (a.width // 16) * (a.height // 16)
        self.batch = self.spatial * (1 + a.frames // 4)
        self.rows = sample_rows(self.batch, self.spatial)

    def compute(self, nodes, count):
        if count != 4:
            raise ValueError('Probe expects a complete FFN')
        first, last = w.tensor(nodes[0]), w.tensor(nodes[3])
        up, x = w.tensor(first.src[0]), w.tensor(first.src[1])
        down = w.tensor(last.src[0])
        bias = w.tensor(w.tensor(nodes[1]).src[1]).data
        k, m = up.ne[:2]
        n = x.ne[1]
        if (not all((x.data, up.data, down.data, bias, last.data)) or n != self.batch or
                (k, m) != (self.layout.width, self.layout.hidden) or last.ne[:] != [k,n,1,1]):
            raise ValueError('Invalid probe layout')
        index = self.lookup[w.fingerprint(up.data, self.layout.weight_length(k, m))]
        layer = int(self.index[index][0].split('.')[1])
        step = self.fusions // 40
        packed = self.native.pack(x.data, k * n)
        trace = getattr(self.a, 'forecast_trace', False)

        def save(linear):
            path = self.a.basis_dir / f's{step:02}-b{layer:02}.bin'
            with path.open('xb') as out:
                for ptr, width in ((x.data, k), (linear, m), (last.data, k)):
                    for row in self.rows:
                        out.write(c.string_at(ptr + row * width * 4, width * 4))
            if trace:
                stride = w.length(k,1,self.layout.activation)
                with path.with_suffix('.q8').open('xb') as out:
                    for row in self.rows:
                        out.write(c.string_at(c.addressof(packed)+row*stride, stride))
            w.log(sample=path.name, positions=len(self.rows))

        selected = layer in (0, 5, 19, 39) and step < (self.a.steps if trace else min(self.a.steps, 3))
        self.native.project(up.data, c.addressof(packed), last.data, k, m, n, bias,
                            down.data, observe=save if selected else None)
        self.fusions += 1
        self.calls += 1


def load_sample(path):
    import numpy as np
    k, m = w.ANI_LAYOUT.width, w.ANI_LAYOUT.hidden
    raw = np.fromfile(path, dtype='<f4')
    n, rem = divmod(raw.size, 2*k + m)
    if rem or not 32 <= n <= 128 or n % 16 or not np.isfinite(raw).all():
        raise ValueError('Invalid FFN sample')
    return (raw[:n*k].reshape(n,k), raw[n*k:n*(k+m)].reshape(n,m), raw[n*(k+m):].reshape(n,k))


def spectrum(x, y, z):
    """Retain leading modes of X. This is an offline upper bound for input energy."""
    import numpy as np
    def gram(t):
        t = t.astype('float64')
        return t @ t.T
    g = gram(x)
    s, u = np.linalg.eigh(g)
    if s[-1] <= 0:
        raise ValueError('Empty signal')
    u = u[:, ::-1]
    vals = np.maximum(s[::-1], 0)
    cum = np.cumsum(vals) / vals.sum()
    result = {'rows':len(x)}
    for threshold in (.1, .05, .01):
        result[f'rank_{threshold:g}'] = int(np.searchsorted(cum, 1-threshold**2)+1)
    for name, a in [('input', g), ('linear', gram(y)), ('ffn', gram(z))]:
        total = np.trace(a)
        if total <= 0:
            raise ValueError('Empty output')
        # For the nonlinear FFN this measures output alignment only.
        captured = np.cumsum(np.sum(u * (a @ u), axis=0))
        result[name] = {r: round(math.sqrt(max(0, 1-captured[r-1]/total)), 7)
                        for r in (1, len(x)//4, len(x)//2, 3*len(x)//4)}
    return result


def motion_test(x, y, rank, stride=16):
    """Project onto input modes and measure the temporal detail lost in Y.

    This optimistic replay projects *existing* outputs. A fresh multiplication
    of the input basis can add quantization error. Neither alters the video.
    """
    import numpy as np
    if len(y) != len(x) or not 0 < rank <= len(x) or not 0 < stride < len(x):
        raise ValueError('Incompatible sample or rank')
    x = x.astype('float64')
    y = y.astype('float64')
    basis = np.linalg.eigh(x @ x.T)[1][:,-rank:]
    predicted = basis @ (basis.T @ y)
    return errors(y, predicted, stride)


def errors(y, predicted, stride):
    import numpy as np
    def norm(t):
        return float(np.linalg.norm(t))
    def delta(t):
        return t[stride:] - t[:-stride]
    def ratio(a,b):
        return round(a/b,7) if b else None
    residual = predicted - y
    return {'linear':ratio(norm(residual),norm(y)),
            'temporal':ratio(norm(delta(residual)),norm(delta(y)))}


def paired(x, y, threshold, stride=16):
    """Average neighboring time slices, retaining differences in high-contrast pairs."""
    import numpy as np
    if not 0 <= threshold <= 1 or len(y)!=len(x) or stride < 1 or len(x)%(2*stride):
        raise ValueError('Expected complete consecutive pairs of time slices')
    a, b = np.arange(len(x)).reshape(-1,2,stride).transpose(1,0,2).reshape(2,-1)
    strength = np.linalg.norm(x[a]-x[b],axis=1)
    scale = np.hypot(np.linalg.norm(x[a],axis=1),np.linalg.norm(x[b],axis=1))
    use = strength <= threshold * math.sqrt(2) * scale
    predicted = y.copy()
    predicted[a[use]] = predicted[b[use]] = (y[a[use]]+y[b[use]])*.5
    return dict(saved=int(use.sum()), **errors(y, predicted, stride))


def best_rank(y, tolerance):
    """Minimum rank for a given relative Frobenius error, even with exact outputs."""
    import numpy as np
    if not 0 < tolerance < 1:
        raise ValueError('Expected a relative tolerance')
    y = y.astype('float64')
    energy = np.maximum(np.linalg.eigvalsh(y @ y.T)[::-1],0)
    if not energy[0]:
        return 0
    return int(np.searchsorted(energy.cumsum(),(1-tolerance**2)*energy.sum())+1)


def pilot(x, y, rank, columns=256, stride=16):
    """Try choosing the subspace using a small deterministic slice of output channels."""
    import numpy as np
    if not 0 < rank <= columns < y.shape[1] or len(y)!=len(x):
        raise ValueError('Incompatible probe width')
    ids = np.arange(columns)*y.shape[1]//columns
    subset = y[:,ids].astype('float64')
    basis = np.linalg.eigh(subset @ subset.T)[1][:,-rank:]
    # The pilot channels themselves have already been computed.
    predicted = basis @ (basis.T @ y)
    predicted[:,ids] = subset
    return errors(y,predicted,stride)


def analyze(path):
    """Evaluate one sample. All errors are dimensionless fractions, not percentages."""
    x,y,z = load_sample(path)
    result = spectrum(x,y,z)
    result['file'] = path.name
    result['best_linear_rank'] = {t:best_rank(y,t) for t in (.01,.05,.1)}
    result['best_ffn_rank_1pct'] = best_rank(z,.01)
    result['pilot'] = pilot(x,y,len(x)//2)
    result['time_change'] = {r:motion_test(x,y,r) for r in (len(x)//2, 3*len(x)//4)}
    if len(x) % 32 == 0:
        result['pairs'] = {t:paired(x,y,t) for t in (0.,.01,.05,.1,1.)}
    return result


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('samples', type=Path, nargs='+')
    for sample in ap.parse_args().samples:
        w.log(**analyze(sample))
