import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from audit import evaluate, exclude_queries, peak_signature
from demo import demo
from formula_screen import formula_mass, PROTON
from fusion_scores import fuse_order, paired_mrr_bootstrap
from hard_negatives import MassWindowSampler
from peak_encoder023 import encode


class RetrievalTest(unittest.TestCase):
    def test_leakage(self):
        self.assertEqual(demo(), (['A','B','C'], ['B','A','C'], {'query':2,'missing':None}))
        pool, removed = exclude_queries([('x','a'),('y','b'),('z','c')],[('x','b')])
        self.assertEqual(pool, [('z','c')])
        self.assertEqual(removed, {'identity':1,'spectrum':1})
        with self.assertRaises(ValueError):
            peak_signature([],[])

    def test_full_denominator_and_cutoff(self):
        scores, ranks = evaluate({'a':'x','b':'x','c':'x'}, {
            'a':['y']*24+['x'], 'b':['y']*25+['x']})
        self.assertEqual(ranks, {'a':25,'b':26,'c':None})
        self.assertAlmostEqual(scores['mrr25'],1/75)
        self.assertEqual(scores['coverage'],2/3)

    def test_encoding(self):
        self.assertIsNone(encode([99],[1],100))
        bins, weights = encode([20,20,25],[.1,1,.5],100)
        self.assertEqual(len(set(bins)),4)
        self.assertAlmostEqual(float(np.linalg.norm(weights)),1.,places=6)

    def test_negative_identity(self):
        pool = MassWindowSampler([100.,100.,100.,100.],['a','a','b','c'],[0,1,2])
        self.assertEqual(pool.sample([0],rng=np.random.default_rng(1),max_negatives=2).tolist(),[[2,-1]])

    def test_fusion(self):
        self.assertEqual(fuse_order(['a','b'],[0.,1.],0.),['a','b'])
        delta = paired_mrr_bootstrap([None,2],[1,2],['g','g'],repetitions=20)
        self.assertEqual(delta['ci95'],[.5,.5])

    def test_backfill(self):
        from expand import shortlist
        old = ['C[C@H](O)N','C[C@@H](O)N','CC']
        new, _, count, _ = shortlist(old,['CC','O'],np.zeros(2048))
        self.assertEqual(new,[old[0],'CC','O'])
        self.assertEqual(count,1)

    def test_synthetic_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from direct_spectrum_match import load_spectra, spectrum_match
        # Artificial peak locations, no experimental spectra.
        precursor = formula_mass('C2H6O')+PROTON
        train, test = [], []
        for i, (smiles,peak) in enumerate([('CCO',23.),('COC',27.)]):
            row = dict(adduct='[M+H]+', precursor_mz=precursor, ionization_mode='positive',
                       ms2_mzs=[peak,peak+3],ms2_normalized_intensities=[1.,.3])
            test.append(dict(row,molecule_id=f'q{i}'))
            train.append(dict(row,inchikey14=f'key{i}',normalized_smiles=smiles,
                              molecular_formula='C2H6O',num_peaks=2))
        with tempfile.TemporaryDirectory() as d:
            a,b,c = [Path(d)/name for name in ['train.parquet','test.parquet','pred.csv']]
            pq.write_table(pa.Table.from_pylist(train),a,row_group_size=1)
            pq.write_table(pa.Table.from_pylist(test),b)
            ref = load_spectra(pq.ParquetFile(a),{1:precursor})[1]
            self.assertEqual(spectrum_match(ref,ref)[1],2)
            subprocess.run([sys.executable,str(Path(__file__).with_name('baseline.py')),
                            '--train',str(a),'--test',str(b),'--output',str(c)],check=True)
            with c.open(newline='') as f:
                values = {r['molecule_id']:r['smiles'] for r in csv.DictReader(f)}
            self.assertEqual(values,{'q0':'CCO;COC','q1':'COC;CCO'})


if __name__=='__main__':
    unittest.main()
