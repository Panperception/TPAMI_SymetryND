EXPERIMENTS = {   
    's1_rate':       (exp_s1_rate, ['s1_rate.json'], '5 s'),
    's1_phase':      (exp_s1_phase, ['s1_phase.json'], '9 min'),
    's3_onset_relu': (lambda: exp_s3_onset('relu'), ['s3_onset_relu.json'], '1 min'),
    's3_onset_tanh': (lambda: exp_s3_onset('tanh'), ['s3_onset_tanh.json'], '2.5 min'),
    's2_staircase':  (lambda: exp_s2_staircase('relu', 20000, 10, 64, 1e-6), ['s2_staircase_relu_d64.json'], '10 s'),
    'l2_law_mc':     (exp_l2_law_mc, ['verify_l2_law.json'], '4 min'),
    's4_relax':      (exp_s4_relax, ['s4b_relax.json'], '1.5 min'),
    's4_diffusion':  (exp_s4_diffusion, ['s4c_diffusion_quadratic.json'], '2 min'),
    's4_identity':   (lambda: exp_s4_identity(1e-3, 6000.0), ['s4b_identity_T0.001.json'], '10 min'),
    'pinning_mc':    (exp_pinning_mc, ['verify_pinning_mc.json'], '2.5 min'),
    'm1_onset':      (exp_m1_onset, ['m1_onset.json'], '1.5 min'),
    'm4_staircase':  (lambda: exp_m4_staircase(1e-3), ['m4_staircase_init0.001.json'], '40 min'),
    'fig1_traj':     (exp_fig1_trajectory, ['fig1_trajectory.json'], '1 min'),
}
FIGURES = {   
    'fig2': (fig2, ['s1_rate', 's1_phase', 's3_onset_relu', 's3_onset_tanh', 's2_staircase', 'l2_law_mc']),
    'fig3': (fig3, ['s4_relax', 's4_diffusion', 's4_identity', 'pinning_mc']),
    'fig4': (fig4, ['m1_onset']),
    'fig5': (fig5, ['m4_staircase']),
    'fig1': (fig1, ['fig1_traj']),
}


def run_experiment(name, force):
    fn, files, _ = EXPERIMENTS[name]
    if not force and all(os.path.exists(rpath(f)) for f in files):
        print(f'[{name}] results exist, skipped (use --force to rerun)')
        return
    print(f'[{name}] running ...', flush=True)
    t0 = time.time(); fn(); print(f'[{name}] done in {time.time() - t0:.0f}s', flush=True)


def main():
    global RESULTS, FIGS, MNIST_NPZ, MNIST_RAW
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('targets', nargs='*', help='figure names (fig1..fig5), experiment names, "all", "experiments" or "draw"')
    p.add_argument('--results', default=RESULTS); p.add_argument('--figs', default=FIGS)
    p.add_argument('--mnist-npz', default=MNIST_NPZ); p.add_argument('--mnist-raw', default=None)
    p.add_argument('--force', action='store_true', help='rerun experiments even if their results exist')
    p.add_argument('--list', action='store_true', help='list targets')
    args = p.parse_args()
    RESULTS, FIGS, MNIST_NPZ, MNIST_RAW = args.results, args.figs, args.mnist_npz, args.mnist_raw
    _share_settings()
    if args.list or not args.targets:
        print('figures:'); [print(f'  {k:14s} needs {", ".join(v[1])}') for k, v in FIGURES.items()]
        print('experiments:'); [print(f'  {k:14s} -> {", ".join(v[1])}  (~{v[2]})') for k, v in EXPERIMENTS.items()]
        return
    for tgt in args.targets:
        if tgt == 'all':
            for name in EXPERIMENTS:
                run_experiment(name, args.force)
            for f in ['fig2', 'fig3', 'fig4', 'fig5', 'fig1']:
                FIGURES[f][0]()
        elif tgt == 'experiments':
            for name in EXPERIMENTS:
                run_experiment(name, args.force)
        elif tgt == 'draw':
            for f in ['fig2', 'fig3', 'fig4', 'fig5', 'fig1']:
                FIGURES[f][0]()
        elif tgt in FIGURES:
            for name in FIGURES[tgt][1]:
                run_experiment(name, args.force)
            FIGURES[tgt][0]()
        elif tgt in EXPERIMENTS:
            run_experiment(tgt, True)                      
        else:
            sys.exit(f'unknown target {tgt!r}; use --list')


if __name__ == '__main__':
    main()
