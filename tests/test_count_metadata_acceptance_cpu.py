"""Check threshold and sample-identity failures independently of device code."""

import unittest

from summarize_count_metadata import summarize


def rows(duration):
    return [dict(rank=r, sample=s, core=c, duration_us=duration)
            for r in range(64) for s in range(3) for c in range(32)]


class AcceptanceTests(unittest.TestCase):
    def test_strict_threshold(self):
        self.assertTrue(summarize(rows(14.999))['metadata_goal_met'])
        self.assertFalse(summarize(rows(15))['metadata_goal_met'])
        self.assertFalse(summarize(rows(19))['metadata_goal_met'])

    def test_complete_pool_mean_is_the_metric(self):
        data = rows(14)
        data[0]['duration_us'] = 30
        report = summarize(data)
        self.assertTrue(report['metadata_goal_met'])
        self.assertAlmostEqual(report['aiv_metadata_us']['mean'], 14 + 16 / 6144)
        self.assertEqual(report['aiv_metadata_us']['max'], 30)
        self.assertEqual(report['aiv_metadata_us']['p95'], 14)
        self.assertEqual(report['per_rank_metadata_us'][0]['count'], 96)
        self.assertEqual(report['per_round_metadata_us'][0]['count'], 2048)
        self.assertEqual(report['per_rank_per_round_metadata_us'][0]['count'], 32)

    def test_missing_and_duplicate_samples_are_rejected(self):
        data = rows(14)
        with self.assertRaises(ValueError):
            summarize(data[:-1])
        data[-1] = data[0]
        with self.assertRaises(ValueError):
            summarize(data)

    def test_invalid_identity_or_duration_is_rejected(self):
        data = rows(14)
        data[0]['core'] = 32
        with self.assertRaises(ValueError):
            summarize(data)
        for duration in (float('nan'), float('inf'), 0, -1):
            data = rows(14)
            data[0]['duration_us'] = duration
            with self.assertRaises(ValueError):
                summarize(data)

    def test_fractional_and_boolean_identities_are_rejected(self):
        for field in ('rank', 'sample', 'core'):
            for value in (0.5, False, '0.5'):
                data = rows(14)
                data[0][field] = value
                with self.assertRaises(ValueError):
                    summarize(data)


if __name__ == '__main__':
    unittest.main()
