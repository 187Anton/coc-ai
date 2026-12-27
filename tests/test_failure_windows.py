import json
from pathlib import Path
import tempfile
import unittest
import support  # noqa: F401  (sets the import paths)
from failure_windows import symptom, audit


def sample(tick, balloons, defenses, damage, ward):
    return dict(tick=tick, balloons=balloons, living_defenses=defenses, destruction=damage,
                warden_deployed=True, warden_alive=ward, troop_cards_left=0, spell_cards_left=1,
                air_threat_remaining=100, hall_hp_fraction=0.)


def record():
    frames=[sample(100,10,20,20,True),sample(400,0,10,60,False),sample(700,0,8,75,False)]
    return dict(seed=1,stars=2,destruction=75,tick=700,source='attack_search',privileged=True,
                rejected=[],moves=[[200,'Balloon Squad',1,2]],frames=frames,
                diagnostic=dict(flags=[],opening=frames[0],final=frames[-1]))


class FailureWindowTests(unittest.TestCase):
    def test_loss_window(self):
        result=symptom(record())
        self.assertEqual(result['category'],'balloons_lost_defenses_remain')
        self.assertEqual(result['collapse_tick'],400)
        self.assertEqual(result['last_positive_tick'],100)
        self.assertEqual(result['warden_loss_tick'],400)

    def test_late_squads_and_cleanup(self):
        row=record()
        row['moves']=[[700,'Balloon Squad',1,2]]
        self.assertEqual(symptom(row)['category'],'other')
        row['frames'][-1]['living_defenses']=0
        self.assertEqual(symptom(row)['category'],'no_defenses_cleanup')

    def test_dedup_and_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            runs=[]
            for name in ('one','two'):
                path=Path(d)/name
                (path/'Base06').mkdir(parents=True)
                (path/'summary.json').write_text(json.dumps(dict(status='completed',privileged=True,
                    split='training',engine='rev',evaluation='native_full_horizon',bases={'Base06':{},'Base20':{}})))
                (path/'Base06'/'games.json').write_text(json.dumps([record()]))
                runs.append(path)
            result=audit(runs,'rev',12)
            self.assertEqual(result['bases']['Base06']['all']['count'],1)
            self.assertNotIn('Base20',result['bases'])
            self.assertEqual(result['suggested_next_experiment'],'main_army_survival_counterfactual')
