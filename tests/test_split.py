import csv
import os
import tempfile
import unittest

import train


def rows(groups):
    out = {}
    for source, sizes in groups.items():
        for g, n in enumerate(sizes):
            for k in range(n):
                out[f'{source[0]}{g}_{k}.png'] = dict(image=f'{source[0]}{g}_{k}.png', source=source,
                                                      group=f'{source[0]}{g:03d}', subset='train')
    return out


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.rows = rows({'CVC-ClinicDB': [18, 22, 9, 25, 14, 20, 16, 19], 'Kvasir-SEG': [1] * 300 + [2] * 10})
        self.names = sorted(self.rows)
        self.train = list(range(len(self.names)))

    def subset(self, fraction, seed=42):
        return train.nested_subset(self.train, self.names, self.rows, fraction, seed)

    def test_subsets_are_nested_and_keep_groups_whole(self):
        previous = set()
        for fraction in (.05, .1, .25, .5, .75, 1):
            chosen = set(self.subset(fraction))
            self.assertTrue(previous <= chosen, fraction)
            for source in ('CVC-ClinicDB', 'Kvasir-SEG'):
                ids = [i for i in self.train if self.rows[self.names[i]]['source'] == source]
                taken = [i for i in ids if i in chosen]
                self.assertGreaterEqual(len(taken), fraction * len(ids))
            groups = {self.rows[self.names[i]]['group'] for i in chosen}
            whole = {i for i in self.train if self.rows[self.names[i]]['group'] in groups}
            self.assertEqual(whole, chosen)
            previous = chosen
        self.assertEqual(previous, set(self.train))

    def test_seed_changes_the_subset(self):
        self.assertNotEqual(self.subset(.25, 42), self.subset(.25, 43))
        self.assertEqual(self.subset(.25, 42), self.subset(.25, 42))

    def test_read_split_checks_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'split.csv')
            with open(path, 'w', newline='', encoding='utf-8') as handle:
                w = csv.DictWriter(handle, fieldnames=['image', 'source', 'group', 'subset'])
                w.writeheader()
                w.writerows(self.rows.values())
            self.assertEqual(len(train.read_split(path, self.names)), len(self.names))
            with self.assertRaises(ValueError):
                train.read_split(path, self.names + ['extra.png'])
            with self.assertRaises(ValueError):
                train.read_split(path, self.names[1:])


if __name__ == '__main__':
    unittest.main()
