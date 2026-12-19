from unittest import TestCase,main
from placement_study import (BASE, EXPERT, HISTORY, INSTALLED, SLOTS, assess, open_trial, rank)
from pin_transfer import freeze


class TestBank(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace=open_trial('extended-v6-2560')

    def test_no_future(self):
        with self.assertRaises(ValueError):
            rank(['prose'],open_trial('code-m6-r1'),(1370,1),'misses')
        with self.assertRaises(ValueError):
            rank(['prose'],open_trial('prose-v5-peer-r2'),(1370,1),'misses')
        with self.assertRaises(ValueError):
            rank(['json','json'],self.trace,(1370,1),'misses')

    def test_profile(self):
        ordered=rank(HISTORY[:2],self.trace,(1370,1),'loads')
        baseline=[divmod(x,384) for x,_ in freeze(['math','json'])['rank']]
        self.assertEqual(ordered,baseline)
        self.assertFalse(set(ordered)&BASE.keys())
        self.assertEqual(len(INSTALLED),SLOTS)

    def test_coverage(self):
        demand=assess(self.trace,INSTALLED)
        self.assertEqual(demand[2],1633*EXPERT)
        self.assertEqual(demand[4],13611*EXPERT)
        self.assertEqual(demand[1],70780492672-30150817408)
        with self.assertRaises(ValueError):
            assess(self.trace,list(INSTALLED)*2)
        with self.assertRaises(ValueError):
            assess(self.trace,list(BASE))


if __name__=='__main__':
    main()
