def exp_m1_onset(n_homog=20):
    jax, jnp = _jax()
    N, m = 3000, 32
    X, y, Xte, yte = load_mnist(n_train=N, seed=0)
    Y = onehot(y, range(10)) - 0.1
    d, C = X.shape[1], 10
    Xj, Yj = jnp.array(X), jnp.array(Y)
    eta = 0.05

    def full_step(A, W):                      
        Z = Xj @ W.T; S = jnp.tanh(Z); R = Yj - S @ A
        gA = -(S.T @ R) / N
        gW = -(((R @ A.T) * (1 - S ** 2)).T @ Xj) / N
        return A - eta * gA, W - eta * gW

    def homog_step(a, w):                     
        z = Xj @ w; s = jnp.tanh(z); R = Yj - m * jnp.outer(s, a)
        ga = -(R.T @ s) / N; gw = -(Xj.T @ ((R @ a) * (1 - s ** 2))) / N
        return a - eta * ga, w - eta * gw, R, z

    def lin_step(a, w, R, z, Va, Vw):         
        s = jnp.tanh(z); s1 = 1 - s ** 2; s2 = -2 * s * s1
        xv = Xj @ Vw.T
        outa = ((s1[:, None] * xv).T @ R) / N
        outw = (Xj.T @ (s1[:, None] * (R @ Va.T) + ((R @ a) * s2)[:, None] * xv)).T / N
        return Va + eta * outa, Vw + eta * outw

    @jax.jit
    def advance(state, n):
        def body(_, st):
            A, W, a, w, Va, Vw = st
            a2, w2, R, z = homog_step(a, w)
            Va2, Vw2 = lin_step(a, w, R, z, Va, Vw)
            A2, W2 = full_step(A, W)
            return (A2, W2, a2, w2, Va2, Vw2)
        return jax.lax.fori_loop(0, n, body, state)

    @jax.jit
    def homog_only(a, w):
        def body(_, st):
            a2, w2, _, _ = homog_step(*st); return (a2, w2)
        return jax.lax.fori_loop(0, 1000, body, (a, w))

    rng = np.random.default_rng(0)
    a, w = jnp.array(0.01 * rng.normal(size=C)), jnp.array(rng.normal(size=d) / np.sqrt(d))
    for _ in range(n_homog):                  
        a, w = homog_only(a, w)
    abar, wbar = np.array(a), np.array(w)
    z = X @ wbar; s = np.tanh(z); r = Y - m * np.outer(s, abar); s1 = 1 - s ** 2; s2 = -2 * s * s1; ra = r @ abar

    def Hmv(v):                              
        va, vw = v[:C], v[C:]; xv = X @ vw
        return np.concatenate([(r * (s1 * xv)[:, None]).mean(0), X.T @ (s1 * (r @ va) + ra * s2 * xv) / N])
    vals, vecs = eigsh(LinearOperator((C + d, C + d), matvec=Hmv, dtype=float), k=6, which='LA')
    o = np.argsort(-vals); vals, vecs = vals[o], vecs[:, o]
    ga = (r.T @ s) / N; gw = X.T @ (ra * s1) / N
    print('M1: homogeneous risk', 0.5 * np.mean(np.sum(r ** 2, 1)), ' |grad|', np.sqrt(np.sum(ga ** 2) + np.sum(gw ** 2)),
          ' top eigenvalues of H', vals[:4], flush=True)

    seeds = rng.normal(size=(m, C + d)); seeds -= seeds.mean(0); seeds /= np.sqrt(np.mean(np.sum(seeds ** 2, 1)))
    results = []
    for eps in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]:
        st = (jnp.array(abar[None] + eps * seeds[:, :C]), jnp.array(wbar[None] + eps * seeds[:, C:]),
              jnp.array(abar), jnp.array(wbar), jnp.array(eps * seeds[:, :C]), jnp.array(eps * seeds[:, C:]))
        hist = []; t_act = t_pred = None; t0 = time.time(); rec_at = None
        for k in range(1, 1201):
            st = advance(st, 25)
            A_, W_, a_, w_, Va, Vw = [np.array(v) for v in st]
            dev = np.concatenate([A_ - a_[None], W_ - w_[None]], 1)      
            pred = np.concatenate([Va, Vw], 1)
            full = np.concatenate([A_, W_], 1)
            Dact = float(np.mean(np.sum((full - full.mean(0)) ** 2, 1)))
            Dpred = float(np.mean(np.sum(pred ** 2, 1)))
            rel = float(np.linalg.norm(dev - pred) / np.linalg.norm(pred))
            tt = k * 25 * eta
            hist.append((tt, Dact, Dpred, rel))
            if t_act is None and Dact >= 1e-3:
                t_act = tt
                nact = np.linalg.norm(dev, axis=1); npred = np.linalg.norm(pred, axis=1)
                v1 = vecs[:, 0]
                rec_at = dict(spearman_pred=float(spearmanr(npred, nact).correlation),
                              spearman_v1=float(spearmanr(np.abs(seeds @ v1), nact).correlation),
                              sign_agree_v1=float(np.mean(np.sign(dev @ v1) == np.sign(seeds @ v1))), rel_err=rel)
            if t_pred is None and Dpred >= 1e-3:
                t_pred = tt
            if t_act is not None and t_pred is not None:
                break
        results.append(dict(eps=eps, t_act=t_act, t_pred=t_pred, at_onset=rec_at, hist=hist))
        print(f'eps={eps:.0e} t*_actual={t_act} t*_predicted={t_pred} at onset: {rec_at} ({time.time() - t0:.0f}s)', flush=True)
    E = np.array([r_['eps'] for r_ in results]); TA = np.array([r_['t_act'] for r_ in results], float)
    slope = np.polyfit(np.log(1 / E[3:]), TA[3:], 1)[0]
    print('M1: slope dt*/dlog(1/eps) =', slope, '  1/lambda_1 =', 1 / vals[0], flush=True)
    dump(dict(eta=eta, lam=vals.tolist(), slope=float(slope), results=results), 'm1_onset.json')
    np.savez(rpath('m1_state.npz'), abar=abar, wbar=wbar, seeds=seeds, v=vecs, lam=vals)


def exp_m4_staircase(init=1e-3, last_step=40000):
    jax, jnp = _jax()
    N, m = 5000, 64
    X, y, Xte, yte = load_mnist(n_train=N, seed=4)
    cls = list(range(10)); Y = onehot(y, cls) - 0.1
    d, C = X.shape[1], 10
    Xj, Yj = jnp.array(X), jnp.array(Y)
    Cxy = Y.T @ X / N; nCxy = np.linalg.norm(Cxy)           

    def risk(P):
        A, W = P
        return 0.5 * jnp.mean(jnp.sum((Yj - jax.nn.relu(Xj @ W.T) @ A) ** 2, 1))
    g = jax.jit(jax.grad(risk))

    @jax.jit
    def gd(P, eta, n):
        def body(_, P):
            G = g(P); return (P[0] - eta * G[0], P[1] - eta * G[1])
        return jax.lax.fori_loop(0, n, body, P)
    rng = np.random.default_rng(0)
    P = (jnp.array(init * rng.normal(size=(m, C)) / np.sqrt(m)), jnp.array(init * rng.normal(size=(m, d)) / np.sqrt(d)))
    eta = 0.05
    checkpoints = np.unique(np.round(np.geomspace(1, 40000, 100)).astype(int))
    log = []; done = 0; t0 = time.time()
    for ck in checkpoints:
        if ck > last_step:
            break
        P = gd(P, eta, int(ck - done)); done = ck
        A, W = np.array(P[0]), np.array(P[1])
        Z = X @ W.T; H = np.maximum(Z, 0); F = H @ A; R = Y - F
        rho1 = np.linalg.norm(R.T @ X / N) / nCxy
        imp = np.linalg.norm(A, axis=1) * np.linalg.norm(W, axis=1)
        alive = (H.std(0) > 1e-12) & (imp > 1e-3 * imp.max())
        Wd = W / np.linalg.norm(W, axis=1, keepdims=True)
        cosW = np.abs(Wd[alive] @ Wd[alive].T)[np.triu_indices(int(alive.sum()), 1)]
        if alive.sum() >= 2:
            D, Dnn, Gm = distinctiveness(H[:, alive])
            corr = np.abs(Gm[np.triu_indices(len(Gm), 1)])
            S = class_specialization(H[:, alive], y, cls)
            wts = imp[alive] / imp[alive].sum()
            rec = dict(step=int(ck), t=float(ck * eta), loss=float(np.mean(np.sum(R ** 2, 1)) / 2),
                       acc=float(np.mean(np.argmax(F, 1) == y)), rho1=float(rho1), alive=int(alive.sum()),
                       mean_abs_corr=float(corr.mean()), mean_cosW=float(cosW.mean()),
                       D=float(np.nanmean(D)), Dnn=float(np.nanmean(Dnn)), S=float(S.mean()), S_w=float(np.sum(wts * S)),
                       norm=float(np.sqrt(np.sum(A ** 2) + np.sum(W ** 2))))
            log.append(rec)
            if len(log) % 10 == 0:
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, f'{time.time() - t0:.0f}s', flush=True)
    dump(log, f'm4_staircase_init{init:g}.json')
