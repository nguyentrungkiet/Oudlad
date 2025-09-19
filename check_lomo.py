#!/usr/bin/env python3
import json
with open('outputs/lomo_splits.json', 'r') as f:
    data = json.load(f)
print('Number of folds:', len(data['folds']))
for i, fold in enumerate(data['folds']):
    test = f"{fold['test'][0]}-{fold['test'][1]}"
    valid = f"{fold['valid'][0]}-{fold['valid'][1]}"
    train_count = len(fold['train'])
    print(f'Fold {i+1}: test={test}, valid={valid}, train={train_count} MPs')
