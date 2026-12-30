import math
import unittest
import numpy as np
from lab import (fro, orthogonal_direction, absolute_delta, angular_delta, angular_step,
                 angle_degrees, loss_grad, make_data, train,target_schedule)
class LabTests(unittest.TestCase):
    def test_polar(self):
        u=orthogonal_direction(np.arange(1,13,dtype=float).reshape(3,4))
        self.assertTrue(np.allclose(u@u.T,np.eye(3)))
    def test_delta_norm(self):
        w=np.eye(3);d=np.ones((3,3))
        self.assertAlmostEqual(fro(absolute_delta(d,.05)),.05)
        self.assertAlmostEqual(angular_step(w,angular_delta(w,d,.02)),.02)
    def test_scale_equivariance(self):
        w=np.eye(3);d=np.ones((3,3))
        self.assertTrue(np.allclose(angular_delta(16*w,d,.02),16*angular_delta(w,d,.02)))
        self.assertAlmostEqual(angular_step(16*w,absolute_delta(d,.05)),
                               angular_step(w,absolute_delta(d,.05))/16)
    def test_exact_angle_not_ratio(self):
        w=np.array([[1.,0.]])
        self.assertAlmostEqual(angle_degrees(w,np.array([[.1,0.]])),0)
        self.assertAlmostEqual(angle_degrees(w,np.array([[0.,.1]])),math.degrees(math.atan(.1)))
    def test_gradient(self):
        w,x,y,_,_=make_data(42);eps=1e-6
        _,g=loss_grad(w,x,y)
        v=np.zeros_like(w);v[0,0]=eps
        numerical=(loss_grad(w+v,x,y)[0]-loss_grad(w-v,x,y)[0])/(2*eps)
        self.assertAlmostEqual(g[0,0],numerical,places=7)
    def test_scale_invariance(self):
        w,x,y,_,_=make_data(42)
        l,g=loss_grad(w,x,y);l2,g2=loss_grad(16*w,x,y)
        self.assertAlmostEqual(l,l2)
        self.assertTrue(np.allclose(g/16,g2))
        self.assertAlmostEqual(float(np.sum(w*g)),0)
    def test_train_scale_covariance(self):
        a,sa=train(42,1,"asm",50,.02,.9)
        b,sb=train(42,16,"asm",50,.02,.9)
        self.assertAlmostEqual(sa["final_test_loss"],sb["final_test_loss"],places=11)
        self.assertTrue(np.allclose([r["relative_step"] for r in a],.02))
        self.assertTrue(np.allclose([r["test_loss"] for r in a],[r["test_loss"] for r in b]))
    def test_decay(self):
        self.assertAlmostEqual(target_schedule(1,100,transition=10),.02)
        self.assertAlmostEqual(target_schedule(100,100,transition=10),.02/math.sqrt(10))
    def test_zero(self):
        self.assertTrue(np.array_equal(orthogonal_direction(np.zeros((2,3))),np.zeros((2,3))))
        self.assertEqual(fro(angular_delta(np.zeros((2,3)),np.ones((2,3)),.02)),0)
if __name__=="__main__":unittest.main()
