def exp_s1_rate():
    rng = np.random.default_rng(3)
    out = []
    for K in [2, 3, 4, 5, 6, 7, 8]:
        ws = np.ones(K) / np.sqrt(K)
        for c2 in np.linspace(0, 3.0, 13):
            v = rng.normal(size=K); v -= v.mean(); v /= np.linalg.norm(v)
            eps, dt, T = 1e-7, 1e-3, 3.0
            S = ws + eps * v; S /= np.linalg.norm(S)
            d0 = np.linalg.norm(S - ws)
            for _ in range(int(T / dt)):
                g = 1 + 3 * c2 * S ** 2; g -= np.dot(g, S) * S
                S = S + dt * g; S /= np.linalg.norm(S)
            rate = np.log(np.linalg.norm(S - ws) / d0) / T
            out.append(dict(K=K, c2=float(c2), rate=float(rate), theory=float((3 * c2 - K) / np.sqrt(K))))
    print('S1 rate: max |measured - theory| =', max(abs(o['rate'] - o['theory']) for o in out))
    dump(out, 's1_rate.json', indent=1)


def exp_s1_phase():
    rng = np.random.default_rng(0)
    Ks = [2, 3, 4, 5, 6, 7, 8]
    c2s = np.round(np.linspace(0.0, 3.0, 61), 3)
    N, eta, steps = 2000, 0.02, 6000
    frac_mixed = np.zeros((len(Ks), len(c2s))); meanS = np.zeros_like(frac_mixed)
    t0 = time.time()
    for i, K in enumerate(Ks):
        S0 = np.abs(rng.normal(size=(N, K))); S0 /= np.linalg.norm(S0, axis=1, keepdims=True)
        for j, c2 in enumerate(c2s):
            S = S0.copy()
            for _ in range(steps):
                g = 1 + 3 * c2 * S ** 2                         
                g -= np.sum(g * S, 1, keepdims=True) * S         
                S = S + eta * g
                S /= np.linalg.norm(S, axis=1, keepdims=True)
            p = S ** 2 / np.sum(S ** 2, 1, keepdims=True)
            spec = (K * p.max(1) - 1) / (K - 1)
            dist_mixed = np.linalg.norm(S - 1 / np.sqrt(K), axis=1)
            frac_mixed[i, j] = np.mean(dist_mixed < 1e-2)
            meanS[i, j] = spec.mean()
        print(f'S1 phase: K={K} done ({time.time() - t0:.0f}s); theory c2 = K/3 = {K / 3:.3f}', flush=True)
    dump(dict(Ks=Ks, c2s=c2s.tolist(), frac_mixed=frac_mixed.tolist(), meanS=meanS.tolist()), 's1_phase.json')


def exp_s3_onset(act):
    K = d = 4; m = 4
    U = np.eye(d); B = np.ones((K, 1)); M = Model(act, U, B)
    ws = np.ones(d) / np.sqrt(d)
    W = np.tile(ws, (1, m, 1)); A = 1e-3 * np.ones((1, m, 1))
    W, A, _ = run(M, W, A, 0.02, 200000)
    gW, gA = M.grads(W, A)
    astar = A[0, 0, 0]
    print(act, 'plateau a* =', astar, ' |grad| =', np.abs(gW).max(), np.abs(gA).max(), ' loss =', M.loss(W, A)[0])

    if isinstance(M.kern, PolyKernel):
        k = lambda r: np.polynomial.polynomial.polyval(r, M.kern.c)
    else:
        k = M.kern.k

    def phi(w):
        return np.sum(B[:, 0] * k(U @ w)) - np.sum(A[0, :, 0] * k(W[0] @ w))
    v = np.zeros(d); v[0], v[1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    h = 1e-4
    curv = (phi(np.cos(h) * ws + np.sin(h) * v) - 2 * phi(ws) + phi(np.cos(-h) * ws + np.sin(-h) * v)) / h ** 2
    lam1 = astar * curv
    print('lambda_1 (theory) =', lam1)
    rng = np.random.default_rng(5)
    res = []
    for eps in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]:
        xi = rng.normal(size=(16, m, d)); xi -= np.sum(xi * ws, -1, keepdims=True) * ws; xi -= xi.mean(1, keepdims=True)
        xi /= np.sqrt(np.mean(np.sum(xi ** 2, -1), 1))[:, None, None]
        Wp = retract(W + eps * xi); Ap = np.repeat(A, 16, 0)

        def rec(t, Wc, Ac):
            D = np.mean(np.sum((Wc - Wc.mean(1, keepdims=True)) ** 2, -1), 1)
            return t, D.tolist(), specialization(Wc, U).mean(1).tolist()
        _, _, log = run(M, Wp, Ap, 0.01, 60000, record=rec, every=20)
        ts = np.array([l[0] for l in log]); D = np.array([l[1] for l in log]); S = np.array([l[2] for l in log])
        tD = [ts[np.argmax(D[:, r] >= 1e-2)] if (D[:, r] >= 1e-2).any() else np.nan for r in range(16)]
        tS = [ts[np.argmax(S[:, r] >= 0.5)] if (S[:, r] >= 0.5).any() else np.nan for r in range(16)]
        res.append(dict(eps=eps, tD=float(np.nanmedian(tD)), tS=float(np.nanmedian(tS)), finalS=float(np.median(S[-1]))))
        print(res[-1], flush=True)
    slope = np.polyfit(np.log(1 / np.array([r['eps'] for r in res[3:]])), [r['tD'] for r in res[3:]], 1)[0]
    print('measured slope dt*/dlog(1/eps) =', slope, ' theory 1/lambda_1 =', 1 / lam1)
    dump(dict(act=act, astar=float(astar), lam1=float(lam1), res=res, slope=float(slope)), f's3_onset_{act}.json', indent=1)


def exp_s2_staircase(act='relu', steps=20000, every=10, d=64, init=1e-6):
    K, m, R = 4, 4, 16
    U = np.eye(d)[:K]; B = np.ones((K, 1))
    M = Model(act, U, B)
    rng = np.random.default_rng(11)
    W = retract(rng.normal(size=(R, m, d)))
    A = init * np.ones((R, m, 1))
    ws = U.sum(0) / np.sqrt(K)

    def rec(t, W, A):
        res = order_residuals(M, W, A, L=12)              
        tail = np.sum(res[3:], 0)
        Pin = W @ U.T                                    
        S = specialization(W, U)                          
        cosm = np.abs(W @ ws)                             
        C = np.abs(W @ np.swapaxes(W, -1, -2)); iu = np.triu_indices(m, 1)
        return dict(t=t, loss=M.loss(W, A).tolist(), r0=res[0].tolist(), r1=res[1].tolist(), r2=res[2].tolist(),
                    r3=tail.tolist(), S=S.mean(1).tolist(), cosmix=cosm.mean(1).tolist(),
                    paircos=C[:, iu[0], iu[1]].mean(1).tolist(), inspan=np.sum(Pin ** 2, -1).mean(1).tolist(),
                    a=np.abs(A[..., 0]).mean(1).tolist())
    t0 = time.time()
    W, A, log = run(M, W, A, 0.05, steps=steps, record=rec, every=every)
    L = np.array([l['loss'] for l in log]); S = np.array([l['S'] for l in log])
    print(f'S2 staircase ({time.time() - t0:.0f}s): final loss per run', np.round(L[-1], 6), 'final S', np.round(S[-1], 3))
    dump(log, f's2_staircase_{act}_d{d}.json')


def exp_l2_law_mc():
    SQ6 = np.sqrt(6.0)
    acts = {   # name: (sigma, sigma', sigma'')
        'tanh': (np.tanh, lambda z: 1 - np.tanh(z) ** 2, lambda z: -2 * np.tanh(z) * (1 - np.tanh(z) ** 2)),
        'sin':  (np.sin, np.cos, lambda z: -np.sin(z)),
        'gelu': (gelu, dgelu, lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * (2 - z * z)),
        'h1+0.8h3': (lambda z: z + 0.8 * (z ** 3 - 3 * z) / SQ6, lambda z: 1 + 0.8 * (3 * z * z - 3) / SQ6,
                     lambda z: 0.8 * 6 * z / SQ6),
        'h1+2h3':   (lambda z: z + 2.0 * (z ** 3 - 3 * z) / SQ6, lambda z: 1 + 2.0 * (3 * z * z - 3) / SQ6,
                     lambda z: 2.0 * 6 * z / SQ6),
    }
    d, N, CH = 12, 4_000_000, 400_000
    out = []
    for K in [2, 3, 5, 8]:
        U = np.eye(d)[:K]; ws = U.sum(0) / np.sqrt(K)
        v = np.zeros(d); v[0], v[1] = 1 / np.sqrt(2), -1 / np.sqrt(2)      
        for name, (s, ds, d2s) in acts.items():
            c = hermite_coeffs(s, L=40)
            l = np.arange(len(c))
            theory = np.sum(l * (l - 2) * c ** 2 * K ** (-(l - 2) / 2.0))
            acc = 0.0; r2 = np.random.default_rng(7)
            for _ in range(N // CH):
                X = r2.normal(size=(CH, d))
                y = s(X @ U.T).sum(1); zs = X @ ws; pv = X @ v
                acc += np.sum(y * (d2s(zs) * pv ** 2 - ds(zs) * zs))
            mc = acc / N
            out.append(dict(K=K, act=name, theory=theory, mc=mc))
            print(f'K={K} {name:9s} lambda_spec theory={theory: .5f}  MC={mc: .5f}', flush=True)
    dump(out, 'verify_l2_law.json', indent=1)


_U3 = np.eye(3); _B3 = np.ones((3, 1)); _N3 = np.ones(3) / np.sqrt(3)
_GAM = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]]) / np.sqrt(6); _VC = _GAM @ _U3     
_S4_ACTS = ['quadratic', 'softplus', 'gelu', 'relu', 'tanh', 'abs']


def _rot(phi):
    n = _N3
    Kx = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) * np.cos(phi) + (1 - np.cos(phi)) * np.outer(n, n) + np.sin(phi) * Kx


def _pi_of(a):
    return 0.0 if a == 'quadratic' else pinning_closed_form(ACTS[a][1])[0]


def _model3(a):
    return Model(('poly', [0.0, 1.0, 1.0]) if a == 'quadratic' else a, _U3, _B3)


def exp_s4_relax():
    out = {}
    for a in _S4_ACTS:
        M = _model3(a); Pi = _pi_of(a)
        c0 = 0.02
        W0 = (_rot(c0 / np.sqrt(2)).T @ _U3)[None]; A0 = np.ones((1, 3, 1))
        rec = lambda t, W, A: (t, float(np.sum(W[0] * _VC)))
        tmax = 8.0 / max(Pi, 0.02); eta = 0.01
        _, _, log = run(M, W0, A0, eta, int(tmax / eta), record=rec, every=max(1, int(tmax / eta) // 400))
        t = np.array([l[0] for l in log]); c = np.array([l[1] for l in log])
        win = (t > 0.5 / max(Pi, 0.02)) & (np.abs(c) > 1e-9)
        rate = -np.polyfit(t[win], np.log(np.abs(c[win])), 1)[0] if win.sum() > 5 else 0.0
        out[a] = dict(Pi=Pi, rate=float(rate), c_end=float(c[-1]), t_end=float(t[-1]))
        print(f'{a:9s} Pi={Pi:.6f} measured relaxation rate={rate:.6f}  c(end)={c[-1]:.4f}', flush=True)
    dump(out, 's4b_relax.json')


def exp_s4_identity(T=1e-3, tmax=6000.0):
    out = {}
    for a in _S4_ACTS:
        M = _model3(a); Pi = _pi_of(a); t0 = time.time()
        R_ = 64; eta = 0.02
        W0 = np.tile(_U3, (R_, 1, 1)); A0 = np.ones((R_, 3, 1))
        rec = lambda t, W, A: (t, np.mean(A[..., 0] * np.sum(W * _U3, -1), 1).tolist())
        _, _, log = run(M, W0, A0, eta, int(tmax / eta), T=T, rng=np.random.default_rng(2), record=rec,
                        every=int(tmax / eta) // 300)
        ov = np.array([l[1] for l in log])
        out[a] = dict(Pi=Pi, T=T, t=[l[0] for l in log], mean=ov.mean(1).tolist(), sem=(ov.std(1) / np.sqrt(R_)).tolist())
        print(f'{a:9s} Pi={Pi:.5f} T={T} overlap(t_end)={ov.mean(1)[-1]:.3f} ({time.time() - t0:.0f}s)', flush=True)
    dump(out, f's4b_identity_T{T:g}.json')


def exp_s4_diffusion():
    M = Model(('poly', [0.0, 1.0, 1.0]), _U3, _B3)
    n = _N3
    out = {}
    for T in [1e-3, 3e-3]:
        R_ = 512; W0 = np.tile(_U3, (R_, 1, 1)); A0 = np.ones((R_, 3, 1))
        state = {'phi': np.zeros(R_), 'prev': np.zeros(R_)}

        def rec(t, W, A):
            Q = np.swapaxes(W, -1, -2)                      
            S = (Q - np.swapaxes(Q, -1, -2)) / 2               
            s = np.array([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]]).T @ n
            c = (np.trace(Q, axis1=1, axis2=2) - 1) / 2
            ang = np.arctan2(s, c)
            dang = np.angle(np.exp(1j * (ang - state['prev']))); state['prev'] = ang; state['phi'] = state['phi'] + dang
            return (t, float(np.mean(state['phi'] ** 2)), float(np.mean(A[..., 0] * np.sum(W * _U3, -1))))
        eta = 0.02; tmax = 3000 if T == 1e-3 else 1000
        _, _, log = run(M, W0, A0, eta, int(tmax / eta), T=T, rng=np.random.default_rng(42), record=rec, every=50)
        t = np.array([l[0] for l in log]); v = np.array([l[1] for l in log]); ov = np.array([l[2] for l in log])
        slope = np.polyfit(t, v, 1)[0]
        out[str(T)] = dict(t=t.tolist(), varphi=v.tolist(), overlap=ov.tolist(), slope=float(slope))
        print(f'T={T}: d Var(phi)/dt = {slope:.3e} (theory {T:.1e}); overlap(t_end) = {ov[-1]:.3f}, '
              f'theory {1 / 3 + 2 / 3 * np.exp(-T * t[-1] / 2):.3f}', flush=True)
    dump(out, 's4c_diffusion_quadratic.json')


def exp_pinning_mc():
    rng = np.random.default_rng(0)
    d, K, N, CH = 8, 4, 4_000_000, 500_000
    U = np.eye(d)[:K]                            
    a = np.array([1.0, 0.7, 1.3, 0.9])          
    def tangent():
        alpha = rng.normal(size=K)
        V = rng.normal(size=(K, d)); V -= (V * U).sum(1, keepdims=True) * U      
        return alpha, V

    def cyclic(K):                               
        S = []
        for i in range(K):
            for j in range(i + 1, K):
                G = np.zeros((K, K)); G[i, j], G[j, i] = 1, -1; S.append(G.ravel())
        S = np.array(S).T
        Rs = np.kron(np.eye(K), np.ones((1, K)))      
        _, s, vt = np.linalg.svd(Rs @ S)
        null = vt[(s > 1e-9).sum():].T
        return [(S @ null[:, i]).reshape(K, K) for i in range(null.shape[1])]
    cyc = cyclic(K)
    tests = [('random', *tangent()) for _ in range(3)]
    for G in cyc[:2]:
        tests.append(('cyclic', np.zeros(K), (G / a[:, None]) @ U))      
    out = []
    for name in ['linear', 'quadratic', 'relu', 'abs', 'tanh', 'gelu', 'softplus', 'sin']:
        s, ds = ACTS[name]
        c = hermite_coeffs(s, L=4); Pi, _ = pinning_closed_form(ds)
        Es2 = gauss_expect(lambda z: s(z) ** 2)
        E3 = Es2 - c[0] ** 2 - c[1] ** 2 - c[2] ** 2
        for tname, alpha, V in tests:
            q = c[0] ** 2 * alpha.sum() ** 2                                          
            q += c[1] ** 2 * np.sum((alpha[:, None] * U + a[:, None] * V).sum(0) ** 2)
            M2 = sum(alpha[j] * np.outer(U[j], U[j]) + a[j] * (np.outer(V[j], U[j]) + np.outer(U[j], V[j])) for j in range(K))
            q += c[2] ** 2 * np.sum(M2 ** 2)
            q += E3 * np.sum(alpha ** 2) + Pi * np.sum(a ** 2 * np.sum(V ** 2, 1))
            acc = 0.0; rng2 = np.random.default_rng(123)                               
            for _ in range(N // CH):
                X = rng2.normal(size=(CH, d)); Z = X @ U.T; P = X @ V.T
                Df = (alpha * s(Z) + a * ds(Z) * P).sum(1)
                acc += np.sum(Df ** 2)
            mc = acc / N
            nv = np.sum(alpha ** 2) + np.sum(V ** 2)
            out.append(dict(act=name, mode=tname, theory=q / nv, mc=mc / nv))
            print(f'{name:9s} {tname:7s} curvature theory={q / nv: .5f}  MC={mc / nv: .5f}', flush=True)
    dump(out, 'verify_pinning_mc.json', indent=1)
