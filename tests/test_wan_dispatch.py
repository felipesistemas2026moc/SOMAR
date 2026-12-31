import importlib.util
import json
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is optional in the lab")
class DispatchTrial(unittest.TestCase):
    @staticmethod
    def records():
        from research import wan_dispatch as d
        return [dict(phase=phase,rows=n,rep=rep,tile=t,seconds=(n/1000)*(1 if t==432 else 2),
                     exact=True,threads=6,seed=7357)
                for phase,sizes,count in [('train',d.TRAIN,2),('test',d.TEST,3)]
                for n in sizes for rep in range(count) for t in d.TILES]

    def test_consistent_winner_and_holdout_isolation(self):
        from research import wan_dispatch as d
        records=self.records()
        self.assertEqual(len(records),125)
        first=d.evaluate(d.read_records(map(json.dumps,records)))
        for row in records:
            if row['phase']=='test':
                row['seconds']=1/row['seconds']
        change=d.evaluate(d.read_records(map(json.dumps,records)))
        for n in d.TEST:
            self.assertEqual(first['cases'][n]['neural']['tile'],432)
            for name in ['best_fixed','nearest','neural']:
                self.assertEqual(first['cases'][n][name]['tile'],change['cases'][n][name]['tile'])
        self.assertGreater(change['total']['neural'],change['total']['oracle'])

    def test_rejected_measurements(self):
        from research import wan_dispatch as d
        for edit in [dict(exact=False),dict(seconds=0),dict(seconds=float('nan')),
                     dict(phase='test'),dict(seed=1),dict(tile=18),dict(rep=-1)]:
            rows=self.records()
            rows[0].update(edit)
            with self.assertRaises(ValueError):
                d.read_records(map(json.dumps,rows))
        records=self.records()
        for rows in [records[:-1],records+[records[0]]]:
            with self.assertRaises(ValueError):
                d.read_records(map(json.dumps,rows))

    def test_scheduler_inputs(self):
        from research import wan_dispatch as d
        self.assertEqual(d.features(2160).shape,(5,6))
        for n in [0,-5,1.2]:
            with self.assertRaises(ValueError):
                d.features(n)
