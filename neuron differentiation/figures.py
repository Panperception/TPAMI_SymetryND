INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
ACT_COLOR = {'quadratic': SER[0], 'softplus': SER[1], 'gelu': SER[2], 'relu': SER[3], 'tanh': SER[4], 'abs': SER[5],
             'linear': SER[6], 'sin': SER[7]}
ACT_MARK = {'quadratic': 'o', 'softplus': 's', 'gelu': '^', 'relu': 'D', 'tanh': 'v', 'abs': 'P', 'linear': 'X', 'sin': '*'}
ACT_NAME = {'quadratic': 'quadratic', 'softplus': 'softplus', 'gelu': 'GELU', 'relu': 'ReLU', 'tanh': 'tanh', 'abs': '|z|',
            'linear': 'linear', 'sin': 'sin'}
BLUES = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab',
         '#184f95', '#104281', '#0d366b']


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
                         'axes.titlecolor': INK, 'legend.frameon': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                         'lines.linewidth': 1.6, 'savefig.dpi': 200, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})
    return plt


def tag(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight='bold', color=INK, va='bottom')


def fig2():
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.2))
    ax = axs[0, 0]; rate = jload('s1_rate.json')
    Ks = sorted(set(r['K'] for r in rate))
    mk = ['o', 's', '^', 'D', 'v', 'P', 'X']
    for i, K in enumerate(Ks):
        rr = [r for r in rate if r['K'] == K]
        c2 = np.array([r['c2'] for r in rr]); y = np.array([r['rate'] for r in rr]) * np.sqrt(K) + K
        ax.plot(c2, y, mk[i], ms=7 - 0.6 * i, color=BLUES[4 + i], mfc='none', mew=1.0, label=f'K = {K}')
    xx = np.linspace(0, 3, 10); ax.plot(xx, 3 * xx, color=INK, lw=1.0, zorder=0, label='theory 3c²')
    ax.set_xlabel('order-3 strength c²'); ax.set_ylabel('√K · λ_measured + K')
    ax.set_title('ℓ(ℓ−2) law: all K collapse'); ax.legend(fontsize=7, ncol=2, loc='upper left'); tag(ax, 'a')
    ax = axs[0, 1]; ph = jload('s1_phase.json')
    F = np.array(ph['frac_mixed']); c2s = np.array(ph['c2s']); Ksp = np.array(ph['Ks'])
    cmap = LinearSegmentedColormap.from_list('b', ['#fcfcfb'] + BLUES[2:])
    im = ax.imshow(F, aspect='auto', origin='lower', cmap=cmap, vmin=0, vmax=1,
                   extent=[c2s[0] - 0.025, c2s[-1] + 0.025, Ksp[0] - 0.5, Ksp[-1] + 0.5])
    kk = np.linspace(Ksp[0] - 0.5, Ksp[-1] + 0.5, 100)
    ax.plot(kk / 3, kk, color=INK, lw=1.2); ax.plot(2 / 3 * np.sqrt(np.maximum(kk - 1, 0)), kk, color=INK, lw=1.2, ls='--')
    ax.text(2.55, 7.15, 'c² = K/3\n(Thm. 3)', fontsize=7, color=INK, ha='center')
    ax.text(0.62, 6.3, 'c² = ⅔√(K−1)\n(saddle-node)', fontsize=7, color='white', ha='center')
    ax.text(0.35, 2.4, 'all neurons\nmixed', fontsize=7, color='white', ha='center')
    ax.text(2.4, 2.7, 'all\nspecialist', fontsize=7, color=INK2, ha='center')
    ax.set_xlabel('order-3 strength c²'); ax.set_ylabel('number of features K'); ax.grid(False)
    ax.set_title('Alignment-phase fates')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('fraction ending mixed', fontsize=7)
    cb.outline.set_visible(False); tag(ax, 'b')
    ax = axs[0, 2]
    for act, col in [('relu', ACT_COLOR['relu']), ('tanh', ACT_COLOR['tanh'])]:
        d = jload(f's3_onset_{act}.json')
        e = np.array([r['eps'] for r in d['res']]); t = np.array([r['tD'] for r in d['res']])
        x = np.log(1 / e); sel = x > 4
        b = np.mean(t[sel] - x[sel] / d['lam1'])
        ax.plot(x, t, ACT_MARK[act], color=col, ms=5, mec='white', mew=0.4,
                label=f"{ACT_NAME[act]}: slope {d['slope']:.2f} (theory {1 / d['lam1']:.2f})")
        ax.plot(x, x / d['lam1'] + b, color=col, lw=1.0)
    ax.set_xlabel('log(1/ε)'); ax.set_ylabel('onset time t*'); ax.set_title('Onset law t* ≈ log(1/ε)/λ₁')
    ax.legend(fontsize=7, loc='upper left'); tag(ax, 'c')
    d = jload('s2_staircase_relu_d64.json')
    t = np.array([r['t'] for r in d])[1:]
    med = lambda k: np.median(np.array([r[k] for r in d]), 1)[1:]
    ax = axs[1, 0]
    for k, lab, col in [('r1', 'order 1', SER[0]), ('r2', 'order 2', SER[1]), ('r3', 'orders ≥ 3', SER[2])]:
        v = med(k); ax.plot(t, v / v[0], color=col, label=lab)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-6, 3)
    ax.set_xlabel('training time t'); ax.set_ylabel('residual energy (relative)'); ax.set_title('Residual is fitted order by order')
    ax.legend(fontsize=7, loc='lower left'); tag(ax, 'd')
    ax = axs[1, 1]
    ax.plot(t, med('S'), color=SER[0], label='mean specialization S')
    ax.plot(t, med('cosmix') / np.sqrt(np.maximum(med('inspan'), 1e-12)), color=SER[1], label='alignment with mixed direction')
    ax.plot(t, med('paircos'), color=SER[6], label='mean |cos| between neurons')
    ax.set_xscale('log'); ax.set_ylim(0, 1.05); ax.set_xlabel('training time t'); ax.set_title('Mixing, then specialization (ReLU)')
    ax.legend(fontsize=7, loc='center right', bbox_to_anchor=(1.0, 0.27)); tag(ax, 'e')
    ax = axs[1, 2]; l2 = jload('verify_l2_law.json')
    for act, mk_ in [('tanh', 'v'), ('sin', '*'), ('gelu', '^'), ('h1+0.8h3', 'o'), ('h1+2h3', 's')]:
        rr = [r for r in l2 if r['act'] == act]
        col = ACT_COLOR.get(act, SER[6] if act == 'h1+0.8h3' else SER[7])
        ax.plot([r['theory'] for r in rr], [r['mc'] for r in rr], mk_, color=col, ms=5, mec='white', mew=0.4, label=act)
    lim = [-2.5, 7.5]; ax.plot(lim, lim, color=INK, lw=0.8, zorder=0); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('λ_spec from Theorem 3'); ax.set_ylabel('λ_spec by Monte Carlo (4·10⁶ samples)')
    ax.set_title('Monte Carlo check, K = 2–8'); ax.legend(fontsize=7, loc='upper left'); tag(ax, 'f')
    fig.tight_layout(); _save(fig, 'fig2_emergence.png'); plt.close(fig)


def fig3():
    plt = _plt()
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.3))
    ax = axs[0]; rel = jload('s4b_relax.json')
    for a, v in rel.items():
        if v['Pi'] > 0:
            ax.plot(v['Pi'], v['rate'], ACT_MARK[a], color=ACT_COLOR[a], ms=7, mec='white', mew=0.5, label=ACT_NAME[a])
    xx = np.array([3e-4, 1]); ax.plot(xx, xx, color=INK, lw=0.8, zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('a²Π(σ) from Lemma 2'); ax.set_ylabel('measured relaxation rate')
    ax.set_title('Role-trading mode relaxes at a²Π'); ax.legend(fontsize=7, loc='upper left')
    ax.text(0.97, 0.05, 'quadratic: rate 0\n(Goldstone mode)', transform=ax.transAxes, ha='right', fontsize=7, color=INK2)
    tag(ax, 'a')
    ax = axs[1]; dif = jload('s4c_diffusion_quadratic.json')
    for (T, v), col in zip(dif.items(), [SER[0], SER[6]]):
        t = np.array(v['t'])
        ax.plot(t * float(T), v['varphi'], color=col, lw=1.6, label=f'T = {float(T):.0e}: slope {v["slope"] / float(T):.2f}·T')
    xx = np.linspace(0, 3, 10); ax.plot(xx, xx, color=INK, ls='--', lw=1.0, label='Prop. 5: Var φ = Tt')
    ax.set_xlabel('T·t'); ax.set_ylabel('Var of role-trading angle φ'); ax.set_title('Quadratic net: identity diffuses')
    ax.legend(fontsize=7, loc='upper left'); tag(ax, 'b')
    ax = axs[2]; idn = jload('s4b_identity_T0.001.json')
    q = dif['0.001']; tq = np.array(q['t']); oq = np.array(q['overlap'])
    ax.plot(tq, oq, color=ACT_COLOR['quadratic'], lw=1.6, label='quadratic (512 chains)')
    for a in ['softplus', 'gelu', 'relu', 'tanh', 'abs']:
        v = idn[a]; tt = np.array(v['t']); mm = np.array(v['mean'])
        ax.plot(tt[tt <= 3000], mm[tt <= 3000], color=ACT_COLOR[a], lw=1.3, label=ACT_NAME[a])
    T = 1e-3; tt = np.linspace(0, 3000, 200)
    ax.plot(tt, 1 / 3 + 2 / 3 * np.exp(-T * tt / 2), color=INK, ls='--', lw=1.0, label='Prop. 5 (Π = 0)')
    ax.axhline(1 / 3, color=MUTED, lw=0.8, ls=':'); ax.set_ylim(0.3, 1.05)
    ax.set_xlabel('time t (T = 10⁻³)'); ax.set_ylabel('identity overlap aⱼ ŵⱼᵀuⱼ'); ax.set_title('Pinned vs unpinned identities')
    ax.legend(fontsize=6.5, loc='upper right', bbox_to_anchor=(1.0, 0.93), ncol=2); tag(ax, 'c')
    ax = axs[3]; mc = jload('verify_pinning_mc.json')
    for a in ['linear', 'quadratic', 'relu', 'abs', 'tanh', 'gelu', 'softplus', 'sin']:
        rr = [r for r in mc if r['act'] == a]
        ax.plot([r['theory'] for r in rr], [r['mc'] for r in rr], ACT_MARK[a], color=ACT_COLOR[a], ms=5, mec='white',
                mew=0.4, label=ACT_NAME[a])
    ax.plot([0, 3.5], [0, 3.5], color=INK, lw=0.8, zorder=0)
    ax.set_xlabel('curvature from Theorem 5'); ax.set_ylabel('curvature by Monte Carlo'); ax.set_title('Hessian at the specialist minimum')
    ax.legend(fontsize=6.5, loc='upper left', ncol=2); tag(ax, 'd')
    fig.tight_layout(); _save(fig, 'fig3_pinning.png'); plt.close(fig)


def fig4():
    plt = _plt()
    d = jload('m1_onset.json'); lam1 = d['lam'][0]
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.3))
    ax = axs[0]
    shades = {1e-2: BLUES[4], 1e-4: BLUES[8], 1e-6: BLUES[12]}
    for r in d['results']:
        if r['eps'] in shades:
            h = np.array(r['hist']); c = shades[r['eps']]
            ax.plot(h[:, 0], h[:, 1], color=c, lw=1.6, label=f"ε = {r['eps']:.0e}: actual")
            ax.plot(h[:, 0], h[:, 2], color=c, lw=1.2, ls='--', label='linear theory')
    ax.axhline(1e-3, color=MUTED, lw=0.8, ls=':'); ax.text(0.5, 1.4e-3, 'onset level Δc', fontsize=7, color=INK2)
    ax.set_yscale('log'); ax.set_xlabel('training time t'); ax.set_ylabel('differentiation index Δ')
    ax.set_title('Deviations follow εP(t)ξ'); ax.legend(fontsize=6.5, loc='lower right', ncol=1); tag(ax, 'a')
    ax = axs[1]
    ramp = [BLUES[i] for i in np.linspace(3, 12, len(d['results'])).round().astype(int)]
    for r, col in zip(d['results'], ramp):
        h = np.array(r['hist'])
        ax.plot(h[:, 0], h[:, 3], color=col, lw=1.2, label=f"ε = {r['eps']:.0e}" if r['eps'] in (1e-2, 1e-4, 1e-6) else None)
    ax.set_yscale('log'); ax.set_xlabel('training time t'); ax.set_ylabel('relative error of the prediction')
    ax.set_title('Error is O(ε) until onset'); ax.legend(fontsize=7, loc='lower right'); tag(ax, 'b')

    def cross(h, col):
        h = np.array(h); yv = np.log(h[:, col]); k = np.argmax(h[:, col] >= 1e-3)
        if k == 0:
            return h[0, 0]
        t0, t1, y0, y1 = h[k - 1, 0], h[k, 0], yv[k - 1], yv[k]
        return t0 + (np.log(1e-3) - y0) / (y1 - y0) * (t1 - t0)
    ax = axs[2]
    E = np.array([r['eps'] for r in d['results']]); x = np.log(1 / E)
    ta = np.array([cross(r['hist'], 1) for r in d['results']]); tp = np.array([cross(r['hist'], 2) for r in d['results']])
    ax.plot(x, ta, 'o', color=SER[0], ms=6, mec='white', mew=0.5, label='actual onset')
    ax.plot(x, tp, 'x', color=INK, ms=6, label='predicted by Theorem 2')
    sl = np.polyfit(x[2:], ta[2:], 1)
    xx = np.linspace(x.min(), x.max(), 10); b = np.mean(ta[2:] - x[2:] / lam1)
    ax.plot(xx, xx / lam1 + b, color=SER[1], lw=1.0, label=f'slope 1/λ₁ = {1 / lam1:.2f}')
    ax.set_xlabel('log(1/ε)'); ax.set_ylabel('onset time t*'); ax.set_title(f'Onset law on MNIST (fit {sl[0]:.2f})')
    ax.legend(fontsize=7, loc='upper left'); tag(ax, 'c')
    ax = axs[3]
    sp = [r['at_onset']['spearman_pred'] for r in d['results']]; sv = [r['at_onset']['spearman_v1'] for r in d['results']]
    sg = [r['at_onset']['sign_agree_v1'] for r in d['results']]
    ax.plot(x, sp, 'o-', color=SER[0], ms=5, lw=1.2, label='rank corr., full linear theory')
    ax.plot(x, sv, 's-', color=SER[1], ms=5, lw=1.2, label='rank corr., top eigenvector only')
    ax.plot(x, sg, '^-', color=SER[2], ms=5, lw=1.2, label='branch (sign) agreement')
    ax.set_ylim(0.9, 1.005); ax.set_xlabel('log(1/ε)'); ax.set_ylabel('agreement at onset')
    ax.set_title('Fate lottery: who differentiates'); ax.legend(fontsize=7, loc='lower right'); tag(ax, 'd')
    fig.tight_layout(); _save(fig, 'fig4_mnist_onset.png'); plt.close(fig)
    dump(dict(t_act=ta.tolist(), t_pred=tp.tolist(), fit_slope=float(sl[0]), inv_lam1=1 / lam1), 'm1_summary.json')
    print('Fig. 4: onset slope', sl[0], ' 1/lambda_1', 1 / lam1, ' max |t_act - t_pred|', np.max(np.abs(ta - tp)))


def fig5():
    plt = _plt()
    m4 = jload('m4_staircase_init0.001.json')
    t = np.array([r['t'] for r in m4])
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 3.6))
    ax.plot(t, [r['rho1'] for r in m4], color=SER[0], label='first-order residual ρ₁')
    ax.plot(t, [r['mean_abs_corr'] for r in m4], color=SER[6], label='mean |corr| between neurons')
    ax.plot(t, [r['D'] for r in m4], color=SER[2], label='distinctiveness D (mean)')
    ax.plot(t, [r['S'] for r in m4], color=SER[1], label='class specialization (mean)')
    ax.set_xscale('log'); ax.set_ylim(0, 1.02); ax.set_xlabel('training time t')
    ax.set_title('MNIST: distinct, not class-selective')
    ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.0, 0.93))
    fig.tight_layout(); _save(fig, 'fig5_mnist_staircase.png'); plt.close(fig)


def exp_fig1_trajectory():
    M = Model('relu', np.eye(2), np.ones((2, 1)))
    rng = np.random.default_rng(0); m, eps, eta, T = 8, 1e-4, 0.004, 3000.0
    ang = np.sort(rng.uniform(np.deg2rad(5), np.deg2rad(85), m))
    w = eps * np.stack([np.cos(ang), np.sin(ang)], 1); a = eps * np.ones(m)
    rec_t = np.geomspace(0.02, T, 400); k = 0; t = 0.0; out = []
    while k < len(rec_t):
        r = np.linalg.norm(w, axis=1); wh = w / r[:, None]; c = (a * r)[None, :, None]
        if t == 0.0 or t >= rec_t[k]:
            out.append(dict(t=t, ang=np.degrees(np.arctan2(wh[:, 1], wh[:, 0])).tolist(), c=(a * r).tolist(),
                            loss=float(M.loss(wh[None], c)[0])))
            while k < len(rec_t) and rec_t[k] <= t:
                k += 1
        gW, gA = M.grads(wh[None], c); gW = gW[0]; gA = gA[0, :, 0]
        a = a - eta * r * gA                 w = w - eta * (gW / r[:, None] + (gA * a)[:, None] * wh)          t += eta
    dump(out, 'fig1_trajectory.json')


def fig1():
    plt = _plt()
    traj = jload('fig1_trajectory.json')
    tt = np.array([o['t'] for o in traj]); AN = np.array([o['ang'] for o in traj])
    sel = tt > 0
    fate = np.where(AN[-1] < 45, 0, 1)
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.6))
    fl = 7.0
    ax = axs[0]
    for j in range(AN.shape[1]):
        ax.plot(tt[sel], AN[sel, j], color=SER[0] if fate[j] == 0 else SER[1], lw=1.6)
    for y0 in (0, 45, 90):
        ax.axhline(y0, color=MUTED, lw=0.7, ls='--', zorder=0)
    ax.axvspan(1.0, 12.0, color='#f2f1ec', zorder=-1, lw=0)
    ax.text(np.sqrt(1.0 * 12.0), 101, 'condense', fontsize=fl, color=INK2, ha='center')
    ax.text(80.0, 101, 'split', fontsize=fl, color=INK2, ha='center')
    ax.set_xscale('log'); ax.set_ylim(-12, 110); ax.set_yticks([0, 45, 90])
    ax.set_yticklabels(['u₁  0°', 'ŵₛ  45°', 'u₂  90°'])
    ax.set_xlim(tt[sel][0], tt[sel][-1])
    ax.set_xlabel('training time t'); ax.set_ylabel('neuron direction')
    ax.set_title('Emergence: condense, then split'); tag(ax, 'a')
    ax = axs[1]
    ell = np.arange(1, 7)
    drive = ell * (ell - 2); stiff = np.where(ell >= 3, ell, 0)
    wbar = 0.38
    ax.axvspan(2.5, 6.6, color='#f2f1ec', zorder=-1, lw=0)
    ax.bar(ell - wbar / 2 - 0.02, drive, wbar, color=SER[0], label='drive to specialize, ℓ(ℓ−2)', zorder=2)
    ax.bar(ell + wbar / 2 + 0.02, stiff, wbar, color=SER[1], label='role-trading stiffness, ℓ·[ℓ≥3]', zorder=2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.text(1, -4.6, 'mixes', fontsize=fl, color=INK2, ha='center')
    ax.text(2, 1.6, 'blind to\nrotations', fontsize=fl, color=INK2, ha='center')
    ax.text(4.55, -4.6, 'identity (ℓ ≥ 3)', fontsize=fl, color=INK, ha='center', fontweight='bold')
    ax.set_xticks(ell); ax.set_xlabel('Hermite order ℓ'); ax.set_ylabel('weight of order ℓ')
    ax.set_ylim(-6.5, 31); ax.set_xlim(0.4, 6.6)
    ax.legend(fontsize=fl, loc='upper left', handlelength=1.0, borderaxespad=0.3)
    ax.set_title('Order-Three Principle'); tag(ax, 'b')
    ax = axs[2]
    K = 3; V = np.linalg.qr(np.c_[np.ones(K), np.eye(K)[:, :K - 1]])[0][:, 1:]

    def Qm(phi):
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        return np.ones((K, K)) / K + V @ R @ V.T
    phis = np.linspace(0, 2 * np.pi / 3, 121)
    PI = {'quadratic': '0', 'softplus': '0.0007', 'gelu': '0.027', 'relu': '0.091', 'tanh': '0.098', 'abs': '0.363'}
    barrier = {}
    for act in ['abs', 'tanh', 'relu', 'gelu', 'softplus', 'quadratic']:
        M = Model(act, np.eye(K), np.ones((K, 1)))
        L = np.array([float(M.loss(Qm(p).T[None], np.ones((1, K, 1)))[0]) for p in phis])
        barrier[act] = float(L.max())
        lab = f'{ACT_NAME[act]}, Π = {PI[act]}' + (' (flat)' if act == 'quadratic' else '')
        ax.plot(phis, np.maximum(L, 0), color=ACT_COLOR[act], lw=1.6, label=lab)
    ax.set_xticks([0, np.pi / 3, 2 * np.pi / 3]); ax.set_xticklabels(['0', 'π/3', '2π/3'])
    ax.set_xlim(0, 2 * np.pi / 3); ax.set_ylim(-0.004, 0.152)
    ax.set_xlabel('role-exchange angle φ (2π/3: roles permuted)'); ax.set_ylabel('loss along the path')
    ax.legend(fontsize=fl - 0.3, loc='upper center', ncol=2, handlelength=1.0, columnspacing=0.8, borderaxespad=0.2)
    ax.set_title('Persistence: the role-swap barrier'); tag(ax, 'c')
    fig.tight_layout(); _save(fig, 'fig1_overview.png'); plt.close(fig)
    print('Fig. 1: role-swap barriers', {k: round(v, 5) for k, v in barrier.items()})
