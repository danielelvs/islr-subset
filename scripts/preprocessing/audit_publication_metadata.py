#!/usr/bin/env python3
"""Audit publication bundle metadata without loading its large coordinate table.

Usage:
 python audit_publication_metadata.py --bundle data/processed/multilingual-islr-mediapipe-dissertation
 python audit_publication_metadata.py --bundle ... --check-hashes  # slower, reads frames.csv
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv, hashlib, json, re, sys
from pathlib import Path

EXPECTED_SAMPLES = {"include50": 958, "ksl": 1229, "minds": 1158, "ufop": 3040}
EXPECTED_CLASSES = {"include50": 50, "ksl": 67, "minds": 20, "ufop": 56}
EXPECTED_SIGNERS = {"ksl": 20, "minds": 12, "ufop": 5}
EXPECTED_FRAMES = {"include50": 60897, "ksl": 108373, "minds": 161439, "ufop": 115656}
MINDS_RE = re.compile(r'^(\d{2})(.+?)Sinalizador(\d+)(?:-\d+)?\.mp4$', re.I)

def rows_from_file(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rd = csv.DictReader(stream)
        if not rd.fieldnames or len(set(rd.fieldnames)) != len(rd.fieldnames):
            raise ValueError(f'CSV has no header or duplicate column names: {path}')
        rows = list(rd)
        for i,r in enumerate(rows,2):
            if None in r or None in r.values():
                raise ValueError(f'Malformed CSV at {path}:{i}')
    return rd.fieldnames,rows

def source(r):
    return r.split('::',1)[0]

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle',required=True,type=Path)
    ap.add_argument('--inventory', type=Path, default=Path('data/interim/include50_official/include50_official_class_inventory.csv'), help='Official INCLUDE-50 class inventory; required for complete label validation')
    ap.add_argument('--check-hashes',action='store_true',help='Read entire large frames.csv; verifies SHA256SUMS')
    ap.add_argument('--full-frames',action='store_true',help='Stream every frame and check keys, joins, and 689/77/192 split; slower')
    args=ap.parse_args()
    root=args.bundle
    issues=[]; warnings=[]
    def check(test,msg):
        if not test:issues.append(msg)
    header,classes=rows_from_file(root/'classes.csv')
    _,samples=rows_from_file(root/'samples.csv')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    check(len(header)==7 and header==['class_id','source_class_id','label','category_name','source_category_id','source_class_key','source_class_id_in_category'],'Unexpected classes.csv header')
    check(len({r['class_id'] for r in classes})==len(classes),'Repeated class_id')
    check(len({r['sample_id'] for r in samples})==len(samples),'Repeated sample_id')
    class_groups=defaultdict(list); sample_groups=defaultdict(list)
    for r in classes:
        class_groups[source(r['class_id'])].append(r)
        check(r['source_class_id'] != '',f"Empty source_class_id: {r['class_id']}")
        check(r['class_id'].split('::',1)[1] == r['source_class_id'],f"Class ID mismatch: {r['class_id']}")
        for k,v in r.items():
            check(not (v.startswith('*') or '&#x' in v),f"Unexpected markup in {r['class_id']} column {k}: {v!r}")
    for r in samples:sample_groups[source(r['sample_id'])].append(r)
    for ds in EXPECTED_CLASSES:
        check(len(class_groups[ds])==EXPECTED_CLASSES[ds],f'{ds}: {len(class_groups[ds])} classes vs {EXPECTED_CLASSES[ds]} expected')
        check(len(sample_groups[ds])==EXPECTED_SAMPLES[ds],f'{ds}: {len(sample_groups[ds])} samples vs {EXPECTED_SAMPLES[ds]} expected')
    class_map={r['class_id']:r for r in classes}
    expected_minds_ids={f'minds::{i:02d}' for i in range(1,21)}
    expected_include_ids={f'include50::{i}' for i in range(50)}
    check({x['class_id'] for x in class_groups['minds']} == expected_minds_ids,
          'MINDS class ID set is not exactly 01-20')
    check({x['class_id'] for x in class_groups['include50']} == expected_include_ids,
          'INCLUDE-50 class ID set is not exactly 0-49')
    if not args.inventory.is_file():
        issues.append(f'INCLUDE-50 official inventory is missing: {args.inventory}')
    else:
        _, inventory_rows=rows_from_file(args.inventory)
        inv_ids=set()
        for row in inventory_rows:
            try: key=f'include50::{int(row["sign_id"])}'
            except (KeyError, ValueError, TypeError):
                issues.append(f'Malformed INCLUDE-50 inventory item: {row!r}')
                continue
            check(key not in inv_ids, f'Duplicate inventory item: {key}')
            inv_ids.add(key)
            item=class_map.get(key)
            if item is None:
                issues.append(f'INCLUDE-50 inventory has class missing from classes.csv: {key}')
                continue
            check(item['label']==row['official_sign'], f'INCLUDE-50 label {key} differs: CSV={item["label"]!r} official={row["official_sign"]!r}')
            check(item['source_class_key']==row['class_key'],f'INCLUDE-50 class source key differs for {key}')
            check(item['category_name']==row['category'],f'INCLUDE-50 category differs for {key}')
        check(inv_ids==expected_include_ids, 'INCLUDE-50 class inventory IDs do not match exactly 0-49')
        if manifest.get('metadata_include50_inventory_sha256'):
            check(sha256(args.inventory)==manifest['metadata_include50_inventory_sha256'],
                  'INCLUDE-50 class inventory SHA256 differs from the repair provenance')
    labels_seen=defaultdict(set)
    signer_ids=defaultdict(set)
    for r in samples:
        ds=source(r['sample_id'])
        if r['source_signer_id']:signer_ids[ds].add(r['source_signer_id'])
        if ds=='minds':
            filename=r['source_video_name']; match=MINDS_RE.fullmatch(filename)
            if match is None:
                issues.append(f'MINDS filename unexpected: {filename!r}')
                continue
            code,label,signer=match.groups()
            class_id='minds::'+code
            labels_seen[class_id].add(label)
            if class_id not in class_map:
                issues.append(f'MINDS class not found for {filename}: {class_id}')
                continue
            check(class_map[class_id]['label']==label, f"Wrong/empty label {class_id}: CSV={class_map[class_id]['label']!r} filename={label!r}")
            check(str(int(signer))==str(int(r['source_signer_id'])),f'MINDS signer mismatch: {filename}')
    for cls,variants in labels_seen.items():check(len(variants)==1,f'Inconsistent MINDS labels: {cls} {variants}')
    for ds,n in EXPECTED_SIGNERS.items():
        check(len(signer_ids[ds])==n,f'{ds}: {len(signer_ids[ds])} signers vs {n} expected')
    for ds in ['include50','ksl']:
        missing=[r['class_id'] for r in class_groups[ds] if not r['label'].strip()]
        check(not missing,f'{ds}: empty labels: {missing}')
    check(all(r['label'].strip() for r in class_groups['minds']), 'One or more MINDS class labels are empty')
    if any(not r['label'].strip() for r in class_groups['ufop']):
        warnings.append('UFOP class labels are blank; preserve IDs unless an authoritative mapping is available')
    raw_aliases={'Store or Shop':'Shop','big large':'Large','small little':'Small'}
    aliases=[(r['class_id'],r['label'],raw_aliases[r['label']]) for r in class_groups['include50'] if r['label'] in raw_aliases]
    if aliases:issues.append(f'INCLUDE labels are raw-folder aliases, not official vocabulary names: {aliases}')
    summary={x['dataset']:x for x in manifest['summary']}
    for ds in EXPECTED_FRAMES:
        check(ds in summary, f'Missing manifest summary for {ds}')
        if ds in summary:
            for field,expected in [('frames',EXPECTED_FRAMES[ds]),('samples',EXPECTED_SAMPLES[ds]),('classes',EXPECTED_CLASSES[ds]),('signers',EXPECTED_SIGNERS.get(ds,0))]:
                check(summary[ds][field]==expected,f'{ds} manifest {field}={summary[ds][field]}, expected {expected}')
    check(manifest.get('complete_export') is True,'manifest complete_export is not true')
    check(manifest['totals']['frames']==sum(EXPECTED_FRAMES.values()),'manifest frame total differs')
    check(manifest['totals']['samples']==sum(EXPECTED_SAMPLES.values()),'manifest sample total differs')
    check(manifest['totals']['classes']==sum(EXPECTED_CLASSES.values()),'manifest class total differs')
    check(manifest.get('frame_columns')==1641,'Frame column count not 1,641')
    with (root/'frames.csv').open(encoding='utf-8-sig',newline='') as f: frame_header=next(csv.reader(f))
    check(len(frame_header)==1641 and len(set(frame_header))==1641,'frames.csv header not 1,641 unique columns')
    if args.full_frames:
        import pandas as pd
        columns = ['dataset','class_id','sample_id','sequence_id','signer_id','frame_id','split']
        known_samples = {r['sample_id']: r for r in samples}
        known_classes = set(class_map)
        frame_counts = Counter()
        split_by_sample = {}
        seen_frame_keys = set()
        class_by_sample = {}
        for chunk in pd.read_csv(root/'frames.csv', usecols=columns, dtype='string',
                                 keep_default_na=False, chunksize=20_000):
            for row in chunk.itertuples(index=False):
                ds, cls, sample, seq, signer, frame, split = row
                frame_counts[ds] += 1
                check(cls in known_classes, f'Unknown class_id {cls}')
                check(sample in known_samples, f'Unknown sample_id {sample}')
                check(source(cls)==ds and source(sample)==ds, f'Dataset prefix mismatch for {sample}')
                if ds=='minds' and sample in known_samples:
                    m=MINDS_RE.fullmatch(known_samples[sample]['source_video_name'])
                    if m:check(cls=='minds::'+m.group(1),f'MINDS sample class mismatch: {sample}: {cls}')
                check(sample not in class_by_sample or class_by_sample[sample]==cls,
                      f'Multiple classes assigned to {sample}')
                class_by_sample.setdefault(sample,cls)
                check(sample not in split_by_sample or split_by_sample[sample]==split,
                      f'Multiple splits assigned to {sample}')
                split_by_sample.setdefault(sample,split)
                check(seq==sample if ds!='ufop' else seq.startswith('ufop::'),
                      f'Unexpected sequence group for {sample}')
                check(split in {'train','val','test'} if ds=='include50' else split=='',
                      f'Unexpected split for {sample}: {split}')
                if sample in known_samples:
                    expected_signer = '' if ds=='include50' else ds+'::'+known_samples[sample]['source_signer_id']
                    check(signer == expected_signer,f'Unexpected signer mapping for {sample}: {signer}')
                try:frame_int=int(frame);check(frame_int>=0, f'Negative frame ID for {sample}')
                except (ValueError,TypeError):frame_int=frame;issues.append(f'Invalid frame ID {frame} for {sample}')
                key=(sample, frame_int)
                check(key not in seen_frame_keys, f'Duplicate frame key {key}')
                seen_frame_keys.add(key)
        for ds,count in EXPECTED_FRAMES.items():check(frame_counts[ds]==count, f'{ds}: actual frames={frame_counts[ds]}, expected={count}')
        check(set(class_by_sample)==set(known_samples), 'Some samples have no frames or sample metadata is extraneous')
        actual_split_counts=Counter(split_by_sample[s] for s in split_by_sample if source(s)=='include50')
        check(actual_split_counts==Counter({'train':689,'val':77,'test':192}),
              f'INCLUDE sample split counts incorrect: {dict(actual_split_counts)}')
        print('Actual frame counts from frames.csv:',dict(frame_counts))
        print('INCLUDE sample splits:',dict(actual_split_counts))
    if args.check_hashes:
        checksums=(root/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
        for line in checksums:
            expected,name=line.split('  ',1)
            print('Hashing',name,flush=True)
            check(sha256(root/name)==expected, f'SHA256 mismatch {name}')
    print('Dataset  Samples  Classes  Signers  Frames(manifest)')
    for ds in EXPECTED_SAMPLES:
        print(f'{ds:9s} {len(sample_groups[ds]):7d} {len(class_groups[ds]):8d} {len(signer_ids[ds]):8d} {summary[ds]["frames"]:16d}')
    print('Total:',sum(len(v) for v in sample_groups.values()),'samples,',len(classes),'classes,',manifest['totals']['frames'],'frames in manifest')
    for w in warnings:print('WARNING:',w)
    if issues:
        print('\nAUDIT FAILED with',len(issues),'issues:')
        for x in issues[:50]:print('-',x)
        if len(issues)>50:print('...more omitted')
        sys.exit(1)
    print('\nMETADATA AUDIT PASSED', '(including checksums)' if args.check_hashes else '(without full-file checksums)')
    print('Note: detailed frame content validation remains the responsibility of the merge; manifest counts alone do not prove all frame rows.')

if __name__=='__main__':main()
