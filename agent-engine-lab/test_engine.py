import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import World, Editor

class ContractTests(unittest.TestCase):
    def test_destroy_preserves_hierarchy(self):
        w=World(); p=w.create(x=10); c=w.create(p,x=3)
        seen=[]
        w.on_destroy.append(lambda world,i: seen.append((i,world.world_x(i))))
        w.destroy(p); self.assertFalse(w.valid(c)); self.assertEqual(w.world_x(c),13)
        w.flush(); self.assertEqual(seen,[(c,13),(p,10)]); self.assertFalse(w.entities)

    def test_reentrant_destroy_is_idempotent(self):
        w=World(); p=w.create(); w.on_destroy.append(lambda world,i: world.destroy(i))
        w.destroy(p); w.flush(); self.assertEqual(w.events,[('destroy',p)])

    def test_callback_can_queue_more(self):
        w=World(); a=w.create(); b=w.create()
        w.on_destroy.append(lambda world,i: world.destroy(b) if i==a else None)
        w.destroy(a); self.assertEqual(w.flush(1),1); self.assertEqual(w.flush(),0)

    def test_play_isolation(self):
        e=Editor(); i=e.world.create(x=2,velocity=60)
        e.rpc('play.start',{}); self.assertEqual(e.rpc('play.step',{'count':3})[i],5)
        e.rpc('play.stop',{}); self.assertEqual(e.world.world_x(i),2)

    def test_rpc_and_ui_share_undo(self):
        e=Editor(); i=e.world.create(x=1); e.move(i,2)
        e.rpc('editor.move',{'i':i,'x':3}); e.undo(); self.assertEqual(e.world.world_x(i),2)
        e.rpc('editor.undo',{}); self.assertEqual(e.world.world_x(i),1)

    def test_rpc_rejects_unknown(self):
        with self.assertRaises(ValueError): Editor().rpc('__dict__',{})

    def test_step_budget(self):
        e=Editor(); e.start()
        for n in (0,601,True,1.5):
            with self.assertRaises(ValueError): e.step(n)

    def test_repeatable_fixed_ticks(self):
        def run():
            w=World(); i=w.create(velocity=3)
            for _ in range(60): w.tick()
            return w.world_x(i)
        self.assertEqual(run(),run()); self.assertAlmostEqual(run(),3)

if __name__=='__main__': unittest.main()
