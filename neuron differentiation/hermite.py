SQ2 = np.sqrt(2.0)


def gelu(z):
    return 0.5 * z * (1.0 + special.erf(z / SQ2))


def dgelu(z):
    return 0.5 * (1.0 + special.erf(z / SQ2)) + z * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)


def silu(z):
    return z * special.expit(z)


def dsilu(z):
    s = special.expit(z)
    return s + z * s * (1 - s)


ACTS = {       'linear':    (lambda z: z,                      lambda z: np.ones_like(z)),
    'quadratic': (lambda z: z + z * z / SQ2,        lambda z: 1 + SQ2 * z),          # h1 + h2 (+ const)
    'relu':      (lambda z: np.maximum(z, 0.0),     lambda z: (z > 0).astype(float)),
    'abs':       (lambda z: np.abs(z),              lambda z: np.sign(z)),
    'tanh':      (np.tanh,                          lambda z: 1 - np.tanh(z) ** 2),
    'gelu':      (gelu,                             dgelu),
    'silu':      (silu,                             dsilu),
    'softplus':  (lambda z: np.logaddexp(0, z),     lambda z: special.expit(z)),
    'sin':       (np.sin,                           np.cos),
    'erf':       (lambda z: special.erf(z),         lambda z: 2 / np.sqrt(np.pi) * np.exp(-z * z)),
    'cubic':     (lambda z: z ** 3,                 lambda z: 3 * z * z),
    'relu2':     (lambda z: np.maximum(z, 0.0) ** 2, lambda z: 2 * np.maximum(z, 0.0)),
}


def gauss_expect(fun, kinks=(0.0,)):
    pts = [-np.inf] + sorted(kinks) + [np.inf]
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        val, _ = integrate.quad(lambda z: fun(np.array(z)) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi),
                                a, b, limit=400, epsabs=1e-13, epsrel=1e-12)
        tot += val
    return tot


def hermite_h(l, z):
    z = np.asarray(z, dtype=float)
    h0 = np.ones_like(z)
    if l == 0:
        return h0
    h1 = z.copy()
    for n in range(1, l):
        h0, h1 = h1, (z * h1 - np.sqrt(n) * h0) / np.sqrt(n + 1)
    return h1


def hermite_coeffs(sigma, L=40):
    return np.array([gauss_expect(lambda z, l=l: sigma(z) * hermite_h(l, z)) for l in range(L + 1)])


def pinning_closed_form(dsigma):
    m2 = gauss_expect(lambda z: dsigma(z) ** 2)
    m1 = gauss_expect(lambda z: dsigma(z))
    mz = gauss_expect(lambda z: z * dsigma(z))
    return m2 - m1 ** 2 - mz ** 2, m2
