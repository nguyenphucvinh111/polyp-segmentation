import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from unittest.mock import patch

import colab_train as ct


class PlanTest(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(sum(len(jobs) for jobs in ct.STAGES.values()), 110)
        self.assertEqual(len(ct.PLANNED), 110)                          # run names are unique
        self.assertEqual([len(ct.STAGES[s]) for s in ('1a', '1b', '1c', '4d', '5', '6b')], [10, 9, 9, 7, 3, 9])

    def test_every_planned_network_exists(self):
        from models import list_models
        missing = {j['model'] for j in ct.PLANNED.values()} - set(list_models())
        if importlib.util.find_spec('e2cnn') is None:
            missing.discard('e2unet')                                   # needs e2cnn, as in requirements.txt
        self.assertEqual(missing, set())

    def test_one_network(self):
        jobs = ct.select(model='pranet:scratch', seeds=[43, 44])
        self.assertEqual([j['tag'] for j in jobs], ['v2_pranet_scratch_s43', 'v2_pranet_scratch_s44'])
        self.assertEqual({(j['model'], j['flags']) for j in jobs}, {('pranet', '--no_pretrained')})
        self.assertEqual(ct.label(model='pranet:scratch', seeds=[43, 44]), 'pranet_scratch_s43_s44')
        self.assertEqual(len(ct.plain_networks([43, 44])), 15)

    def test_runs_added_after_seeds_43_and_44(self):
        jobs = ct.select(model='polyporient_abl_perm', seeds=[42, 43, 44])
        self.assertEqual([j['tag'] for j in jobs], [f'v2_polyporient_abl_perm_s{s}' for s in (42, 43, 44)])
        self.assertEqual({j['flags'] for j in jobs}, {''})
        for model in ('polyporient_abl_c2_wide', 'polyporient_abl_c4_wide'):
            self.assertEqual(len(ct.select(model=model, seeds=[42, 43, 44])), 3)
        jobs = ct.select('5')
        self.assertEqual([j['tag'] for j in jobs], [f'v2_e2unet_s{s}' for s in (42, 43, 44)])
        self.assertEqual({j['flags'] for j in jobs}, {''})
        self.assertEqual(ct.select(model='e2unet', seeds=[42, 43, 44]), jobs)
        jobs = ct.select('6b')
        self.assertEqual({j['model'] for j in jobs}, {'polyporient_abl_no_rr_wide'})
        self.assertEqual(jobs[0]['tag'], 'v2_polyporient_abl_no_rr_wide_f010_s42')
        self.assertEqual(jobs[0]['flags'], '--fraction 0.1 --steps_per_epoch 161')

    def test_stage(self):
        jobs = ct.select('3a', 'edanet_orig')
        self.assertEqual([j['tag'] for j in jobs], ['v2_edanet_orig_lr0.0003_s42', 'v2_edanet_orig_lr0.001_s42'])
        self.assertEqual(ct.label('3a', 'edanet_orig'), 'stage_3a_edanet_orig')
        self.assertEqual(ct.label('1b'), 'stage_1b')

    def test_refused(self):
        for kwargs in (dict(), dict(model='polyporient'), dict(model='unet', seeds=[43]),
                       dict(model='polyporient', seeds=[47]), dict(model='polyporient_c8', seeds=[43, 44]),
                       dict(model='polyporient_abl_perm', seeds=[45]), dict(stage='1b', model='unet'),
                       dict(stage='9')):
            with self.assertRaises(ValueError, msg=kwargs):
                ct.select(**kwargs)

    def test_every_run_is_copied_to_drive(self):
        commands = []

        def train(cmd, *args, **kwargs):
            commands.append(cmd)
            results = f"{local}/results/{cmd[cmd.index('--run_name') + 1]}"
            os.makedirs(results)
            open(f'{results}/per_image.csv', 'w').close()

        with tempfile.TemporaryDirectory() as drive:
            local = f'{drive}/local'
            runner = ct.Runner(drive, local, f'{drive}/data', 30)
            jobs = ct.select(model='pranet', seeds=[42]) + ct.select(model='pranet:scratch', seeds=[44])
            jobs += ct.select(model='unet', seeds=[42]) + ct.select(model='polyporient_abl_perm', seeds=[42])
            with patch.object(ct.subprocess, 'run', train), patch.object(ct.Runner, 'record_attempt'), \
                    patch.object(ct.Runner, 'publish'), contextlib.redirect_stdout(io.StringIO()):
                for j in jobs:
                    runner.run(j)
        self.assertEqual(len(commands), 4)
        for j, cmd in zip(jobs, commands):
            with self.subTest(j['tag']):
                self.assertEqual(cmd[cmd.index('--backup_dir') + 1], f"{drive}/runs/backup/{j['tag']}")
                self.assertEqual(cmd[cmd.index('--backup_minutes') + 1], '30')


if __name__ == '__main__':
    unittest.main()
