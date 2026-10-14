"""Small, local regression tests; no 14 GB source files needed.
Run: python -m unittest discover -s tests -p 'test_publication_metadata.py' -v
"""
import ast
import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_ROOT / 'notebooks/merge_mediapipe_datasets.ipynb'
SCRIPT = PROJECT_ROOT / 'scripts/preprocessing/repair_publication_class_labels.py'


def load_notebook_functions():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    codes = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    ns = {}
    import csv as mod_csv, hashlib as mod_hashlib, math, re, os, sqlite3, tempfile as mod_tempfile
    from collections import Counter
    from urllib.parse import quote
    from pathlib import Path
    from datetime import datetime, timezone
    from itertools import islice
    ns.update(csv=mod_csv, hashlib=mod_hashlib, math=math, re=re, os=os,
              sqlite3=sqlite3, tempfile=mod_tempfile, Counter=Counter, quote=quote,
              Path=Path, datetime=datetime, timezone=timezone, islice=islice)
    source = codes[1]  # schema definitions
    exec(source.split('def inspect_sources(',1)[0],ns)
    source = codes[3]  # canonical converters, exporter
    exec(source, ns)
    ns['REQUIRE_DISSERTATION_COVERAGE'] = True
    ns['MAX_ROWS_PER_DATASET'] = None
    ns['HASH_SOURCE_INPUTS'] = False
    return ns


def write_dicts(path, cols, rows):
    with path.open('w', newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');w.writeheader();w.writerows(rows)


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns=load_notebook_functions()

    def test_minds_signer_and_class_integrity(self):
        ns=self.ns
        self.assertEqual(ns['minds_sign_label']('01','01AcontecerSinalizador05-1.mp4','5'),'Acontecer')
        for code, name, signer in [('02','01AcontecerSinalizador05-1.mp4','5'),
                                   ('01','01AcontecerSinalizador05-1.mp4','1'),
                                   ('01','bad_name.mp4','5')]:
            with self.subTest(code=code, name=name, signer=signer):
                with self.assertRaises(ValueError):
                    ns['minds_sign_label'](code, name, signer)

    def test_official_include50_label_is_used(self):
        ns=self.ns
        row={col:'' for col in ns['SOURCE_METADATA']['include50']}
        row.update(sign_id='27', category='Places', sign='Store or Shop',
                   official_sign='Shop', sign_key='Places::Store or Shop',
                   sequence_id='abc', video_name='v.MOV', frame_id='0', split='train')
        for col in ns['LANDMARK_COLUMNS']:row[col]='0.3'
        _,cls,_=ns['normalize_row']('include50',row)
        self.assertEqual(cls['label'],'Shop')
        self.assertEqual(cls['source_class_key'],'Places::Store or Shop')
        del row['official_sign']
        with self.assertRaisesRegex(ValueError,'missing official_sign'):
            ns['normalize_row']('include50',row)

    def test_missing_landmarks_canonical_and_no_overwrite(self):
        ns=self.ns
        row={col:'' for col in ns['SOURCE_METADATA']['minds']}
        row.update(category='01',video_name='01AcontecerSinalizador05-1.mp4',frame='0',person='5')
        for col in ns['LANDMARK_COLUMNS']:row[col]='0.0'
        row['hand_0_0_x']='NaN'
        frame,cls,sample=ns['normalize_row']('minds',row)
        self.assertEqual(frame['hand_0_0_x'],'')
        self.assertTrue(frame['missing_hand_0'])
        self.assertFalse(frame['missing_hand_1'])
        self.assertEqual(frame['pose_1_z'],'0.0')
        self.assertEqual(cls['label'],'Acontecer')
        self.assertEqual(sample['source_signer_id'],'5')

    def test_actual_coverage_is_checked_before_publication(self):
        ns=self.ns
        with tempfile.TemporaryDirectory() as d:
            temp=Path(d)
            ns['ROOT']=temp
            (temp/'notebooks').mkdir()
            (temp/'notebooks'/'merge_mediapipe_datasets.ipynb').write_text('{}')
            (temp/'data').mkdir()
            (temp/'data'/'README.md').write_text('test bundle')
            row={col:'' for col in ns['SOURCE_METADATA']['minds']}
            row.update(category='01',video_name='01AcontecerSinalizador05-1.mp4',frame='0',person='5')
            for col in ns['LANDMARK_COLUMNS']:row[col]='0.0'
            inputfile=temp/'minds.csv'
            write_dicts(inputfile,list(row),[row])
            ns['inspect_sources']=lambda src: {'minds':{'original':list(row),'normalized':list(row),'required':{'category','video_name','frame','person'}}}
            target=temp/'final-bundle'
            with self.assertRaisesRegex(ValueError,'coverage mismatch'):
                ns['merge_datasets']({'minds':inputfile},target,progress_every=0)
            self.assertFalse(target.exists())


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('repair_labels',SCRIPT)
        cls.repair=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.repair)

    def fixture(self, temp):
        b=temp/'publication';b.mkdir()
        i=temp/'inventory.csv'
        classes=[{'class_id':'minds::01','source_class_id':'01','label':'',
                  'category_name':'','source_category_id':'','source_class_key':'','source_class_id_in_category':''},
                 {'class_id':'include50::27','source_class_id':'27','label':'Store or Shop',
                  'category_name':'Places','source_category_id':'',
                  'source_class_key':'Places::Store or Shop','source_class_id_in_category':''}]
        samples=[{'sample_id':'minds::5::01AcontecerSinalizador05-1.mp4',
                  'source_sample_id':'','source_sequence_id':'','source_signer_id':'5',
                  'source_video_name':'01AcontecerSinalizador05-1.mp4',
                  'source_video_relpath':'','source_start_frame':'','source_end_frame':''},
                 {'sample_id':'include50::test123', 'source_sample_id':'','source_sequence_id':'test123',
                  'source_signer_id':'','source_video_name':'video.MOV',
                  'source_video_relpath':'Places::Store or Shop/video.MOV',
                  'source_start_frame':'','source_end_frame':''}]
        write_dicts(b/'classes.csv',list(classes[0]),classes)
        write_dicts(b/'samples.csv',list(samples[0]),samples)
        dictionaries=[{'table':'classes.csv','column':col,'type':'string','nullable':'True','description':'old'}
                      for col in ['label','source_class_id','source_class_key']]
        write_dicts(b/'data_dictionary.csv',list(dictionaries[0]),dictionaries)
        (b/'README.md').write_text('# Demo\n')
        (b/'manifest.json').write_text(json.dumps({'complete_export':True}))
        (b/'frames.csv').write_text('KEEP_FRAMES_UNCHANGED\n')
        sums=[]
        for f in ['frames.csv','classes.csv','samples.csv','data_dictionary.csv','README.md','manifest.json']:
            sums.append(hashlib.sha256((b/f).read_bytes()).hexdigest()+'  '+f)
        (b/'SHA256SUMS').write_text('\n'.join(sums)+'\n')
        write_dicts(i,['sign_id','official_sign','sign','class_key','category'],
                    [{'sign_id':'27','official_sign':'Shop','sign':'Store or Shop',
                      'class_key':'Places::Store or Shop','category':'Places'}])
        return b,i

    def do_prepare(self,b,i):
        return self.repair.prepare(b,i,1,1,1,1)

    def test_dry_run_then_edit_metadata_without_touching_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);b,i=self.fixture(root)
            before={file:(b/file).read_bytes() for file in ['frames.csv','samples.csv']}
            data=self.do_prepare(b,i)
            self.assertEqual(len(data[6]),2)  # MINDS and INCLUDE-50 label updates
            self.repair.apply(b,data,True)
            self.assertEqual((b/'classes.csv').read_text().splitlines()[1].split(',')[2],'')
            self.repair.apply(b,data,False)
            for key,payload in before.items():self.assertEqual((b/key).read_bytes(),payload)
            _,classes=self.repair.read_table(b/'classes.csv')
            self.assertEqual({x['class_id']:x['label'] for x in classes},
                             {'minds::01':'Acontecer','include50::27':'Shop'})
            checks=self.repair.parse_sums(b/'SHA256SUMS')
            for name, digest in checks.items():
                self.assertEqual(self.repair.digest_file(b/name), digest)
            backups=list(root.glob('.publication-metadata-backup-*'))
            self.assertEqual(len(backups),1)
            self.assertFalse(any(f.suffix=='.bak' for f in b.iterdir()))

    def test_rejects_wrong_signer_without_any_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);b,i=self.fixture(root)
            p=b/'samples.csv';p.write_text(p.read_text().replace('Sinalizador05','Sinalizador03'))
            # Recompute input sums so the negative case actually reaches the signer check.
            lines=self.repair.parse_sums(b/'SHA256SUMS')
            lines['samples.csv']=self.repair.digest_file(p)
            (b/'SHA256SUMS').write_text(''.join(f'{h}  {name}\n' for name,h in lines.items()))
            with self.assertRaisesRegex(ValueError,'Signer differs'):
                self.do_prepare(b,i)
            self.assertFalse(list(root.glob('.publication-metadata-backup-*')))


if __name__=='__main__':unittest.main()
