class PolyKernel:
    def __init__(self, coeffs, grid=200001):
        self.c = np.asarray(coeffs, float)
        self.dc = np.array([l * self.c[l] for l in range(1, len(self.c))]) if len(self.c) > 1 else np.zeros(1)
        self.table = len(self.c) > 8
        if self.table:
            self.g = np.linspace(-1, 1, grid)
            self.kg = np.polynomial.polynomial.polyval(self.g, self.c)
            self.dkg = np.polynomial.polynomial.polyval(self.g, self.dc)

    def k(self, r):
        if self.table:
            return np.interp(np.clip(r, -1, 1), self.g, self.kg)
        return np.polynomial.polynomial.polyval(r, self.c)

    def dk(self, r):
        if self.table:
            return np.interp(np.clip(r, -1, 1), self.g, self.dkg)
        return np.polynomial.polynomial.polyval(r, self.dc)


class ReluKernel:         
    def k(self, r):
        r = np.clip(r, -1, 1)
        return (np.sqrt(1 - r * r) + r * (np.pi - np.arccos(r))) / (2 * np.pi)

    def dk(self, r):
        r = np.clip(r, -1, 1)
        return (np.pi - np.arccos(r)) / (2 * np.pi)


class AbsKernel:           
    def k(self, r):
        r = np.clip(r, -1, 1)
        return 2 / np.pi * (np.sqrt(1 - r * r) + r * np.arcsin(r))

    def dk(self, r):
        r = np.clip(r, -1, 1)
        return 2 / np.pi * np.arcsin(r)


_CACHE = {}


def coeffs_of(name, L=80):
    if name not in _CACHE:
        _CACHE[name] = hermite_coeffs(ACTS[name][0], L=L)
    return _CACHE[name]


def kernel(name, L=80):
    if isinstance(name, tuple) and name[0] == 'poly':
        c = np.asarray(name[1], float)
        return PolyKernel(c ** 2), c
    if name == 'relu':
        return ReluKernel(), coeffs_of('relu', L)
    if name == 'abs':
        return AbsKernel(), coeffs_of('abs', L)
    c = coeffs_of(name, L)
    return PolyKernel(c ** 2), c


class Model:
    def __init__(self, act, U, B):
        self.kern, self.coef = kernel(act)
        self.U = np.asarray(U, float)            
        self.B = np.asarray(B, float)            
        self.const = 0.5 * np.sum((self.B @ self.B.T) * self.kern.k(self.U @ self.U.T))

    def loss(self, W, A):
        P = W @ np.swapaxes(W, -1, -2); X = W @ self.U.T
        AA = A @ np.swapaxes(A, -1, -2); AB = A @ self.B.T
        return 0.5 * np.sum(AA * self.kern.k(P), (-1, -2)) - np.sum(AB * self.kern.k(X), (-1, -2)) + self.const

    def grads(self, W, A):
        P = W @ np.swapaxes(W, -1, -2); X = W @ self.U.T
        kP, kX = self.kern.k(P), self.kern.k(X)
        gA = kP @ A - kX @ self.B
        AA = A @ np.swapaxes(A, -1, -2); AB = A @ self.B.T
        gW = (AA * self.kern.dk(P)) @ W - (AB * self.kern.dk(X)) @ self.U
        gW = gW - np.sum(gW * W, -1, keepdims=True) * W
        return gW, gA


def retract(W):
    return W / np.linalg.norm(W, axis=-1, keepdims=True)


def run(model, W, A, eta, steps, T=0.0, rng=None, record=None, every=100, train_A=True):
    out = []
    for s in range(steps + 1):
        if record is not None and s % every == 0:
            out.append(record(s * eta, W, A))
        if s == steps:
            break
        gW, gA = model.grads(W, A)
        W = W - eta * gW
        if train_A:
            A = A - eta * gA
        if T > 0:
            nW = rng.normal(size=W.shape)
            nW = nW - np.sum(nW * W, -1, keepdims=True) * W
            W = W + np.sqrt(2 * eta * T) * nW
            if train_A:
                A = A + np.sqrt(2 * eta * T) * rng.normal(size=A.shape)
        W = retract(W)
    return W, A, out


def specialization(W, U):
    S = (W @ U.T) ** 2
    p = S / np.maximum(S.sum(-1, keepdims=True), 1e-300)
    K = U.shape[0]
    return (K * p.max(-1) - 1) / (K - 1)


def order_residuals(model, W, A, L=12):
    c = model.coef
    P = W @ np.swapaxes(W, -1, -2); X = W @ model.U.T; Q = model.U @ model.U.T
    AA = A @ np.swapaxes(A, -1, -2); AB = A @ model.B.T; BB = model.B @ model.B.T
    res = []
    for l in range(L + 1):
        v = np.sum(BB * Q ** l) - 2 * np.sum(AB * X ** l, (-1, -2)) + np.sum(AA * P ** l, (-1, -2))
        res.append((c[l] ** 2) * v)
    return np.array(res)
