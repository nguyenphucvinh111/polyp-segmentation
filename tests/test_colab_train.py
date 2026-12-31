import unittest

import colab_train as ct


class PlanTest(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(sum(len(jobs) for jobs in ct.STAGES.values()), 91)
        self.assertEqual(len(ct.PLANNED), 91)                           # run names are unique
        self.assertEqual([len(ct.STAGES[s]) for s in ('1a', '1b', '1c')], [10, 9, 9])

    def test_one_network(self):
        jobs = ct.select(model='pranet:scratch', seeds=[43, 44])
        self.assertEqual([j['tag'] for j in jobs], ['v2_pranet_scratch_s43', 'v2_pranet_scratch_s44'])
        self.assertEqual({(j['model'], j['flags']) for j in jobs}, {('pranet', '--no_pretrained')})
        self.assertEqual(ct.label(model='pranet:scratch', seeds=[43, 44]), 'pranet_scratch_s43_s44')
        self.assertEqual(len(ct.plain_networks([43, 44])), 11)

    def test_stage(self):
        jobs = ct.select('3a', 'edanet_orig')
        self.assertEqual([j['tag'] for j in jobs], ['v2_edanet_orig_lr0.0003_s42', 'v2_edanet_orig_lr0.001_s42'])
        self.assertEqual(ct.label('3a', 'edanet_orig'), 'stage_3a_edanet_orig')
        self.assertEqual(ct.label('1b'), 'stage_1b')

    def test_refused(self):
        for kwargs in (dict(), dict(model='polyporient'), dict(model='unet', seeds=[43]),
                       dict(model='polyporient', seeds=[47]), dict(model='polyporient_c8', seeds=[43, 44]),
                       dict(stage='1b', model='unet'), dict(stage='9')):
            with self.assertRaises(ValueError, msg=kwargs):
                ct.select(**kwargs)


if __name__ == '__main__':
    unittest.main()
