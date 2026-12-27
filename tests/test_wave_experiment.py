import unittest
import support  # noqa: F401  (sets the import paths)
from lalo_tactics import wave_floor, cohesive_reinforcement
import wave_experiment


class WaveTests(unittest.TestCase):
    def test_deadlines_monotone(self):
        self.assertEqual([wave_floor(t) for t in (0,1.5,6,12,24,90)],[0,2,6,12,16,16])
        self.assertEqual(sorted(wave_floor(t/10) for t in range(300)),
                         [wave_floor(t/10) for t in range(300)])

    def test_cohesion_uses_covered_cluster(self):
        ward=dict(x=10,y=10)
        self.assertEqual(cohesive_reinforcement(ward,[(10,11),(12,11),(30,30)],(30,30)),(11,11))
        self.assertEqual(cohesive_reinforcement(ward,[(30,30)],(30,30)),(10,10))
        self.assertEqual(cohesive_reinforcement(None,[(30,30)],(30,30)),(30,30))

    def test_factorial_metrics(self):
        def row(arm,source,damage):
            return dict(arm=arm,source=source,verified=True,live=dict(stars=2,destruction=damage,tick=1000),
                        samples=[dict(age=12,squads_sent=8)])
        rows=[row('control','a',65),row('control','b',64),row('mass','a',80),row('mass','b',60)]
        result=wave_experiment.summarize(rows,'mass')
        self.assertEqual(result['wins'],1)
        self.assertEqual(result['losses'],1)
        self.assertEqual(result['mean_paired_delta'],5.5)
        self.assertEqual(result['squads_12'],8)


if __name__=='__main__':
    unittest.main()
