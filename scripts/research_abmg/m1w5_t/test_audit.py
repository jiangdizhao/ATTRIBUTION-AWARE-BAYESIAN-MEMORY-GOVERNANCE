"""Scalar hand-checks only."""
import unittest
import audit as a
from audit import B, M, np
from tables import segments


class Logic(unittest.TestCase):
    def test_monotone(self):
        mat, u, v = a.rank_pair(2, 7, [1,2,3], [4,7,10])
        self.assertEqual((u,v), (3,3))
        self.assertEqual(mat, [1,0,0,0,1,0,0,0,1])

    def test_saturation(self):
        self.assertEqual(a.rank_pair(0,4,[1,2],[1,2])[1:], (0,4))

    def test_cancellation(self):
        mat, u, v = a.rank_pair(1,1,[0,2],[2,0])
        self.assertEqual((mat[2],mat[6],u,v), (1,1,2,2))

    def test_nextafter(self):
        r, e, direction = a.threshold(.5, None)
        self.assertEqual(r, .5+2**-24)
        self.assertEqual((e,direction), (r,"NONE"))
        self.assertFalse(.5 >= r)

    def test_clipped(self):
        r, e, direction = a.threshold(.7, float(np.float32(.4)))
        x = float(np.float32(e))
        self.assertFalse(x >= e)
        self.assertTrue(x >= float(np.float32(e)))
        self.assertEqual(direction, "DOWN")
        self.assertEqual(a.threshold(.1,.6)[2], "UP")

    def test_first_last(self):
        self.assertEqual([a.d.effective([0,4,7],i) for i in (0,3,4,6,7)], [0,0,1,1,2])

    def test_unregistered(self):
        old = ["n","b","m"]
        self.assertEqual(a.grade(old,old)[2], "BOTH_MATCH")
        self.assertEqual(a.grade(["n","new","m"],old), ["MISMATCH","MATCH","MISMATCH"])
        self.assertEqual(a.grade(["new","b","m"],old)[:2], ["MISMATCH","MISMATCH"])

    def test_irrelevant(self):
        x = dict(normal="n", c1={M:"m","B0":"u"})
        y = dict(normal="n", c1={M:"m","B0":"v"})
        self.assertNotEqual(a.canonical(x),a.canonical(y))
        self.assertEqual(a.grade(a.triple(x,"b"),a.triple(y,"b"))[2], "BOTH_MATCH")

    def test_unknown(self):
        self.assertEqual(a.grade(["n",None,"m"],["n","b","m"])[2],"UNKNOWN")
        self.assertEqual(a.grade(["n",None,"u"],["n","b","m"])[2],"MISMATCH")

    def test_pure_and_update(self):
        x = dict(ref=0,epoch=1,state=["n","b","m"],scope="BOTH_MATCH",y=1,index=0,B=0,M=2,dR=.5)
        y = dict(x, y=0, index=1, B=0,M=1,dR=0)
        self.assertIsNone(segments([x,dict(y,epoch=2)])[0]["pairs"]["dA"])
        self.assertEqual(segments([x,y])[0]["pairs"]["dA"], .5)

    def test_H(self):
        self.assertTrue(a.suppression(.5,.49,.5))
        self.assertFalse(a.suppression(.6,.5,.5))
        self.assertFalse(a.suppression(.49,.48,.5))

    def test_seal(self):
        with self.assertRaises(ValueError):
            a.associate(None,None,None,{})

    def test_future_label(self):
        def before(row):
            t = dict(Q=.5,r=.5+2**-24,e=.5,h=-(2**-24),z=[.5,.6],
                     P50=.5,P90=.6,P95=.6,P99=.6)
            return a.project(row["b"],row["m"],row["base"],{B:t,M:t})
        x = dict(b=.5,m=.25,base=.75,future=0)
        self.assertEqual(before(x),before(dict(x,future=1)))

    def test_skip(self):
        x = b'{"discard":{"unused":[1,"},"]},"wanted":1}'
        self.assertEqual(a.raw_fields(x,{b"wanted"}),{b"wanted":b"1"})
        self.assertEqual(a.selective(x,{"wanted"}),{"wanted":1})


if __name__ == "__main__":
    unittest.main()
