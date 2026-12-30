import unittest
from src.stats import *
class TestStats(unittest.TestCase):
    def test_axis(self):
        a=np.arange(32).reshape(16,2)
        np.testing.assert_array_equal(paired(a),a[:8]+8)
    def test_cancel(self):
        rng=np.random.default_rng(22)
        a=rng.normal(size=(3,8,10))
        np.testing.assert_allclose(ci(np.concatenate([a,-a],1),256),0)
    def test_group(self):
        require(check_files()>=30,'inputs')
        self.assertEqual(len(rows(DATA/'E/groups.csv')),2500)
        self.assertEqual(len(rows(DATA/'dev/runs.csv')),480)
    def test_denominator(self):
        self.assertAlmostEqual(gains(np.array([[10.,20.],[9.,16.]]))[1].mean(),15.)
    def test_primary(self):
        r=[x for x in rows(DATA/'F/effects.csv') if x['role']=='primary']
        self.assertEqual([(x['steps'],x['protocol'],x['contrast']) for x in r],[('1000','B','R_gate - F_gate')])
    def test_badshape(self):
        self.assertRaises(ValueError,paired,np.ones((8,12)))
