from unittest import TestCase,main
from trace_admit import plan,replay,EXPERT,ROW_BYTES

class TestReplay(TestCase):
    def test_switch(self):
        a,b,c=(0,1),(0,2),(0,3)
        # A hit on b is staged before the same group replaces b.
        passes=[[[(a,1)],[(b,1)]],[[(c,1),(b,1)]],[[(b,1)]]]
        result=replay(passes,2,{},1,1)
        self.assertEqual(result[1]['hits'],1)
        self.assertEqual(result[1]['evictions'],2)
        self.assertEqual(result[2]['misses'],4)
        self.assertEqual(result[2]['compulsory'],3*EXPERT)
    def test_multiplicity(self):
        a,b,c=(0,1),(0,2),(3,2)
        passes=plan(2,[[b,a,c],[a,c]])
        self.assertEqual(passes,[[[(a,2)],[(b,1)],[(c,2)]]])
        result=replay(passes,2,{b:EXPERT,c:100},1,2)[0]
        self.assertEqual((result['writes'],result['misses']),(1,1))
        self.assertEqual(result['source'],2*ROW_BYTES+2*EXPERT-100)
        self.assertEqual(result['local_expert_hit_bytes'],EXPERT+100)
    def test_no_lookahead(self):
        a,b,c=(0,1),(0,2),(0,3)
        past=[[[(a,1)],[(b,1)]],[[(a,1),(c,1)]]]
        x=replay(past,1,{},2,2)
        self.assertEqual(x[0]['writes'],0)
        self.assertEqual(x[1]['writes'],1)
        for future in (a,b,c):
            y=replay(past+[[[(future,1)]]],1,{},2,2)
            self.assertEqual(x,y[:2])
if __name__=='__main__':main()
