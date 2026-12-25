import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

import continuous as c
from test_multi3 import fixture


class ContinuousTests(unittest.TestCase):
    def test_equal_budget_and_fixed_exploration(self):
        pool=[dict(features=[i,1],operator='fresh') for i in range(18)]
        arms=c.choose_arms(pool,6,np.array([1.,0.]),42)
        self.assertEqual(len(set(arms['control'])),6)
        self.assertEqual(len(set(arms['learned'])),6)
        self.assertEqual(len(arms['exploration']),2)
        self.assertTrue(set(arms['exploration'])<=set(arms['control'])&set(arms['learned']))
        cold=c.choose_arms(pool,6,None,42)
        self.assertEqual(cold['control'],cold['learned'])

    def test_store_checkpoint_and_split(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'archive'
            st=c.Store(path,{'engine':'fixture'})
            st.add('a','Base04','s',{},dict(valid=False))
            with self.assertRaises(ValueError):st.add('b','Base17','s',{},dict(valid=True))
            st.save_batch(1,'Base04',{'pool':[1]})
            st.lesson('a',{'decisions':[1]})
            st.close()
            st=c.Store(path,{'engine':'fixture'})
            self.assertEqual(st.get('a'),{'valid':False})
            self.assertEqual(st.batch(1,'Base04'),({'pool':[1]},False))
            self.assertEqual(st.lesson('a'),{'decisions':[1]})
            st.close()
            with self.assertRaises(ValueError):c.Store(path,{'engine':'different'})

    def test_integrated_fixture(self):
        torch.set_num_threads(1)
        env,_=fixture('Base04')
        with TemporaryDirectory() as d:
            out=Path(d);st=c.Store(out/'archive',{})
            args=SimpleNamespace(seed=42,budget=2,pool=6,out=out,teachers=1,policy_steps=1,search_budget=1,offline_budget=2)
            deadline=c.monotonic()+120
            first=c.batch(st,env.engine,'Base04',1,args,deadline)
            self.assertEqual(first['control']['games'],2)
            self.assertEqual(first['learned']['games'],2)
            self.assertEqual(first,c.batch(st,env.engine,'Base04',1,args,deadline))
            state=c.train_policy(st,env.engine,args,1,deadline)
            self.assertGreater(state['samples'],0)
            self.assertTrue(st.lesson(state['teacher_ids'][0])['decisions'])
            with patch.object(c.l,'VALIDATION_BASES',('Base17',)):
                result=c.validate(st,env.engine,args,1,state,deadline)
            self.assertEqual(set(result['Base17']),{'standalone','public_budgeted','offline_oracle'})
            self.assertTrue(all(b=='Base04' for _,b,*_ in st.experiences()))
            st.close()


if __name__=='__main__':unittest.main()
