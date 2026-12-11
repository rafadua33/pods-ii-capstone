"""Small CSV/JSON helpers shared by the Q3/Q4 workflows."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from features_weekly import make_split


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def scalar(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, indent=2, default=scalar, allow_nan=False) + '\n', encoding='utf-8')


def verify_saved_inputs(data, results):
    """Do not silently load scores for another input file or player split."""
    results = Path(results)
    manifest = read_json(results / 'run_manifest.json')
    if data['source_hashes'] != manifest['input_sha256']:
        expected_lf = manifest.get('input_lf_sha256')
        if expected_lf is None or data.get('canonical_source_hashes') != expected_lf:
            raise ValueError('Source files differ from the preserved Q3/Q4 run. Review before recomputing.')
    for question in ['q3', 'q4']:
        saved = pd.read_csv(results / f'{question}_split.csv').set_index('player_id')
        pd.testing.assert_frame_equal(saved, make_split(data['outcomes'], question))


def load_task(question, results):
    results = Path(results)
    summary = read_json(results / f'{question}.json')
    names = ['logistic', 'svm', 'random_forest', 'boosting']
    return {
        'question': question, 'selected': summary['selected_model'], 'summary': summary,
        'parameters': {name: summary['models'][name]['best_params'] for name in names},
        'comparison': pd.read_csv(results / f'{question}_model_comparison.csv'),
        'validation': pd.read_csv(results / f'{question}_validation_scores.csv').set_index('player_id'),
        'cv_results': {name: pd.read_csv(results / f'{question}_{name}_cv.csv') for name in names},
    }
