"""Exercise the actual isolated-torus initializer, MPI seed, and Kerr ADM output."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / 'circumbinary_mad'), str(ROOT / 'vis' / 'python')]
import athena_read
from inputs import read_header, write_blocks
from isolated_control import control_input

EXE = os.environ.get('ATHENA_DIAGNOSTICS_EXE')
SPIN = 0.7


def metric(x, y, z):
    offset = x*x + y*y + z*z - SPIN*SPIN
    r = np.sqrt(0.5*(offset + np.hypot(offset, 2*SPIN*z)))
    denom = r*r + SPIN*SPIN
    k = np.array([1., (r*x + SPIN*y)/denom, (r*y - SPIN*x)/denom, z/r])
    g = np.diag([-1., 1., 1., 1.]) + (2*r**3/(r**4 + (SPIN*z)**2))*np.outer(k, k)
    return r, g


def keplerian_ell(r):
    omega = 1/(r**1.5 + SPIN)
    gtt, gtp, gpp = -1 + 2/r, -2*SPIN/r, r*r + SPIN**2*(1 + 2/r)
    ell = -(gtp + omega*gpp)/(gtt + omega*gtp)
    return ell, np.sqrt(ell/omega)


@unittest.skipUnless(EXE, 'set ATHENA_DIAGNOSTICS_EXE to the dynbbh binary')
class IsolatedKerr(unittest.TestCase):
    def run_initial_data(self, ranks):
        blocks = control_input(read_header(ROOT/'scripts/circumbinary_mad/aligned_reference.par'),
                               zoom=False, compact=True)
        blocks = {k: v for k, v in blocks.items() if not k.startswith('refined_region')}
        for d in range(1, 4):
            blocks['mesh'].update({f'nx{d}': 48, f'x{d}min': -24, f'x{d}max': 24})
            blocks['meshblock'][f'nx{d}'] = 12
        blocks['time']['nlim'] = 0
        blocks['problem'].update(flux_diagnostics='false', user_hist='false')
        for i, variable in enumerate(('adm', 'mhd_w_bcc'), 1):
            blocks[f'output{i}'] = dict(file_type='tab', variable=variable, dt=1,
                                        slice_x2=0.5, slice_x3=1.5, data_format='%24.16e')
        with tempfile.TemporaryDirectory() as temp:
            indir = Path(temp)
            deck = indir/'input'
            deck.write_text(write_blocks(blocks))
            cmd = [EXE, '-i', str(deck), '-d', str(indir)]
            if ranks > 1:
                cmd = [os.environ.get('MPIEXEC', 'mpiexec'), '-n', str(ranks), *cmd]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            tables = {}
            for name in ('adm', 'mhd_w_bcc'):
                raw = athena_read.tab(next((indir/'tab').glob(f'*.{name}.*.tab')))
                ix = np.argsort(raw['x1v'])
                tables.update({k: v[ix] for k, v in raw.items() if isinstance(v, np.ndarray)})
        return tables

    def test_metric_rotation_law_and_seed(self):
        table = self.run_initial_data(1)
        l0, lam0 = keplerian_ell(5.)
        l1, lam1 = keplerian_ell(12.)
        slope = np.log(l1/l0)/np.log(lam1/lam0)
        disk_cells = 0
        for i, x in enumerate(table['x1v']):
            y, z = .5, 1.5
            r, g = metric(x, y, z)
            gi = np.linalg.inv(g)
            alpha = np.sqrt(-1/gi[0, 0])
            beta = -gi[0, 1:]/gi[0, 0]
            np.testing.assert_allclose(table['adm_alpha'][i], alpha, rtol=2e-13)
            np.testing.assert_allclose([table['adm_beta'+axis][i] for axis in 'xyz'], beta, rtol=2e-13)
            for m, axis in enumerate('xyz'):
                for n in range(m, 3):
                    np.testing.assert_allclose(table['adm_g'+axis+'xyz'[n]][i], g[1+m, 1+n], rtol=2e-13)
            if table['dens'][i] < 1e-3 or r < 5.:
                continue
            disk_cells += 1
            projected = np.array([table['vel'+axis][i] for axis in 'xyz'])
            ut = np.sqrt(1 + projected @ g[1:, 1:] @ projected)/alpha
            u = np.r_[ut, projected - beta*ut]
            cov = g @ u
            omega = (x*u[2] - y*u[1])/((x*x + y*y)*ut)
            ell = -(-y*cov[1] + x*cov[2])/cov[0]
            np.testing.assert_allclose(ell, l1*(np.sqrt(ell/omega)/lam1)**slope, rtol=2e-6)
            np.testing.assert_allclose(u[1:], np.array([-y, x, 0.])*omega*ut, atol=3e-13)
        self.assertGreater(disk_cells, 8)
        self.assertGreater(np.max(np.abs(table['bcc3'])), 0.)
        if os.environ.get('ATHENA_DIAGNOSTICS_MPI'):
            second = self.run_initial_data(2)
            for name in table:
                np.testing.assert_array_equal(table[name], second[name], err_msg=name)


if __name__ == '__main__':
    unittest.main()
