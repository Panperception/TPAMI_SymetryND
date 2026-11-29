def _idx_images(path):
    with gzip.open(path, 'rb') as f:
        buf = f.read()
    magic, n, r, c = np.frombuffer(buf[:16], dtype='>i4')
    assert magic == 2051, path
    return np.frombuffer(buf[16:], dtype=np.uint8).reshape(n, r * c)


def _idx_labels(path):
    with gzip.open(path, 'rb') as f:
        buf = f.read()
    magic, n = np.frombuffer(buf[:8], dtype='>i4')
    assert magic == 2049, path
    return np.frombuffer(buf[8:], dtype=np.uint8)


def prepare_mnist():
    if os.path.exists(MNIST_NPZ):
        return
    src = MNIST_RAW or 'mnist_raw'
    os.makedirs(src, exist_ok=True)
    for fname in MNIST_FILES:
        dst = os.path.join(src, fname)
        if os.path.exists(dst):
            continue
        for base in MNIST_MIRRORS:
            try:
                print('downloading', base + fname, flush=True)
                urllib.request.urlretrieve(base + fname, dst)
                break
            except Exception as e:                       # try the next mirror
                print('  failed:', e)
        if not os.path.exists(dst):
            sys.exit(f'MNIST file {fname} not found; put the four .gz files in a folder and pass --mnist-raw')
    Xtr = _idx_images(os.path.join(src, MNIST_FILES[0])); ytr = _idx_labels(os.path.join(src, MNIST_FILES[1]))
    Xte = _idx_images(os.path.join(src, MNIST_FILES[2])); yte = _idx_labels(os.path.join(src, MNIST_FILES[3]))
    np.savez_compressed(MNIST_NPZ, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print('MNIST:', Xtr.shape, Xte.shape, np.bincount(ytr))


def load_mnist(n_train=None, seed=0):
    prepare_mnist()
    D = np.load(MNIST_NPZ)
    X = D['Xtr'].astype(np.float64) / 255.0; y = D['ytr'].astype(int)
    Xte = D['Xte'].astype(np.float64) / 255.0; yte = D['yte'].astype(int)
    rng = np.random.default_rng(seed)
    if n_train is not None:
        idx = rng.permutation(len(y))[:n_train]; X, y = X[idx], y[idx]
    mu = X.mean(0)
    X = X - mu; Xte = Xte - mu
    s = np.sqrt(np.mean(np.sum(X ** 2, 1)) / X.shape[1])
    return X / s, y, Xte / s, yte


def onehot(y, classes):
    cl = list(classes)
    Y = np.zeros((len(y), len(cl)))
    for i, c in enumerate(cl):
        Y[y == c, i] = 1.0
    return Y


def class_specialization(H, y, classes):
    mu = H.mean(0)
    dev = np.stack([np.abs(H[y == c].mean(0) - mu) for c in classes], 1)        p = dev / np.maximum(dev.sum(1, keepdims=True), 1e-12)
    K = len(classes)
    return (K * p.max(1) - 1) / (K - 1)


def distinctiveness(H, ridge=1e-6):
    Hc = H - H.mean(0); sd = Hc.std(0); alive = sd > 1e-10
    Z = Hc[:, alive] / sd[alive]
    G = Z.T @ Z / len(Z)
    Gi = np.linalg.inv(G + ridge * np.eye(len(G)))
    D = np.full(H.shape[1], np.nan); D[alive] = 1 / np.diag(Gi)
    Gn = np.abs(G - np.eye(len(G)))
    Dnn = np.full(H.shape[1], np.nan); Dnn[alive] = 1 - Gn.max(1)
    return D, Dnn, G


def _jax():
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    return jax, jnp
