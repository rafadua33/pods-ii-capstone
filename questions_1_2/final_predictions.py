"""Refit the locked Q1 specification and export predictions for blank scores."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
from sklearn.base import clone

from final_evaluation import digest, input_matrix
from regression_workflow import write_csv
from regularized_workflow import fit_converged


def export_final_predictions(root):
    root = Path(root)
    source = root / 'data/PTB_VI_Players.csv'
    results = root / 'questions_1_2/results'
    lock_path = results / 'final_model_lock.json'
    lock = json.loads(lock_path.read_text())
    frozen_path = results / lock['frozen_pipeline_file']
    summary = json.loads((results / 'final_test_summary.json').read_text())
    lock_hash = digest(lock_path)
    source_hash = digest(source)
    frozen_hash = digest(frozen_path)
    if (
        lock_hash != summary['lock_sha256']
        or frozen_hash != lock['frozen_pipeline_sha256']
        or source_hash != lock['source_csv_sha256']
        or digest(results / 'final_test_predictions.csv') != summary['predictions_sha256']
    ):
        raise ValueError('The source or locked evaluation artifacts failed verification.')

    with source.open(newline='') as file:
        rows = list(csv.DictReader(file))
    ids = [row['player_id'] for row in rows]
    if any(not player_id.strip() for player_id in ids) or len(set(ids)) != len(ids):
        raise ValueError('Source player IDs must be nonblank and unique.')

    labeled = [row for row in rows if row['grand_depart'].strip()]
    withheld = [row for row in rows if not row['grand_depart'].strip()]
    if (len(labeled), len(withheld)) != (9600, 2400):
        raise ValueError('Expected 9,600 labeled and 2,400 withheld players.')
    labeled_ids = {row['player_id'] for row in labeled}
    test_ids = set(lock['test_player_ids'])
    if len(test_ids) != 960 or not test_ids <= labeled_ids:
        raise ValueError('All 960 reserved test players must be in the labeled refit.')

    frozen = joblib.load(frozen_path)
    features = lock['features']
    logs = lock['log1p_features']
    log_indices = frozen.named_steps['functiontransformer'].kw_args['log_indices']
    if (
        len(features) != 39
        or len(logs) != 35
        or {features[index] for index in log_indices} != set(logs)
        or frozen[-1].alpha != lock['alpha']
        or frozen.named_steps['standardscaler'].n_samples_seen_ != 8640
    ):
        raise ValueError('The frozen pipeline does not match the locked Q1 specification.')

    y = np.array([float(row['grand_depart']) for row in labeled])
    if not np.isfinite(y).all():
        raise ValueError('Labeled scores must be finite.')
    production = fit_converged(clone(frozen), input_matrix(labeled, features), y)
    if production.named_steps['standardscaler'].n_samples_seen_ != len(labeled):
        raise RuntimeError('The scaler did not fit on all 9,600 labeled rows.')
    withheld_inputs = input_matrix(withheld, features)
    predictions = production.predict(withheld_inputs)

    csv_name = 'q1_final_predictions.csv'
    model_name = 'q1_lasso_all_labeled.joblib'
    manifest_name = 'q1_production_manifest.json'
    headers = ['player_id', 'predicted_grand_depart']
    withheld_ids = [row['player_id'] for row in withheld]
    with TemporaryDirectory(prefix='.q1_predictions_', dir=results) as staging:
        staged = Path(staging)
        write_csv(staged / csv_name, [
            dict(player_id=player_id, predicted_grand_depart=float(prediction))
            for player_id, prediction in zip(withheld_ids, predictions, strict=True)
        ])
        joblib.dump(production, staged / model_name)

        with (staged / csv_name).open(newline='') as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != headers:
                raise ValueError('Unexpected prediction CSV columns.')
            exported = list(reader)
        if [row['player_id'] for row in exported] != withheld_ids:
            raise ValueError('The export must cover every withheld ID once in source order.')
        scores = np.array([float(row['predicted_grand_depart']) for row in exported])
        if not np.isfinite(scores).all() or not np.array_equal(scores, predictions):
            raise ValueError('The prediction CSV did not preserve finite scores.')
        if not np.array_equal(joblib.load(staged / model_name).predict(withheld_inputs), scores):
            raise RuntimeError('The saved production model did not reproduce the export.')

        manifest = {
            'model': 'Locked expanded-log B LASSO refitted on all labeled players',
            'alpha': lock['alpha'],
            'features': features,
            'log1p_features': logs,
            'feature_engineering': 'challenges_succeeded = 1 - failed / attempted; missing at zero attempts',
            'preprocessing': ['log1p on selected inputs', 'median imputation', 'standardization'],
            'target_transform': lock['target_transform'],
            'interactions': lock['interactions'],
            'training_players': len(labeled),
            'reserved_test_players_in_training': len(test_ids),
            'prediction_players': len(exported),
            'nonzero_coefficients': int(np.count_nonzero(production[-1].coef_)),
            'lasso_iterations': int(production[-1].n_iter_),
            'sklearn_version': sklearn.__version__,
            'source_csv_sha256': source_hash,
            'lock_sha256': lock_hash,
            'frozen_pipeline_sha256': frozen_hash,
            'production_pipeline_file': f'models/{model_name}',
            'production_pipeline_sha256': digest(staged / model_name),
            'predictions_file': csv_name,
            'predictions_sha256': digest(staged / csv_name),
            'validation': {
                'unique_source_ids': True,
                'all_reserved_players_in_training': True,
                'lasso_converged': True,
                'exact_withheld_id_coverage_in_source_order': True,
                'finite_csv_predictions': True,
                'saved_pipeline_reproduces_export': True,
            },
        }
        (staged / manifest_name).write_text(json.dumps(manifest, indent=2) + '\n')
        (staged / model_name).replace(results / 'models' / model_name)
        (staged / csv_name).replace(results / csv_name)
        (staged / manifest_name).replace(results / manifest_name)

    return manifest


if __name__ == '__main__':
    manifest = export_final_predictions(Path(__file__).resolve().parents[1])
    print(f"Refit on {manifest['training_players']:,} labeled players.")
    print(f"Validated {manifest['prediction_players']:,} predictions in {manifest['predictions_file']}.")
