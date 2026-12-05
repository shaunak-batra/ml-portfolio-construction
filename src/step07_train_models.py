"""STEP 07: Train and tune the four models
Run:      .venv/bin/python -m src.step07_train_models
Purpose:  Fit ridge and boosting, each with and without PCA. Tune on validation only. Refit every January with frozen settings. Save scores.
Inputs:   build/processed/panel.parquet; config.yaml (grids); src/lib/models.make_model
Outputs:  outputs/predictions/scores_{ridge,ridge_pca,boosting,boosting_pca}.parquet [date, permno, score]; outputs/tables/validation_results.csv; outputs/tables/frozen_settings.yaml (written at the freeze meeting).
Done when: G3: first ridge run works. G4: frozen settings tagged, test scores exist. Test years are run ONCE.

TODO checklist:
- [ ] Ridge alphas, validation rank correlation table
- [ ] Boosting grid (at most 8 combinations)
- [ ] PCA variance level 80 / 90 / 95 chosen on validation, plus explained-variance plot
- [ ] Rolling January refit, only rows whose label ended before the fit date
- [ ] Optional extras only if time allows: average of ridge and boosting scores"""
from src.common import load_config
from src.utils.logger import Logger, Color


class ModelTrainer():
    log:    Logger  = Logger().log
    cfg:    dict    = None      # config.yaml

    def __init__(self):
        self.cfg = load_config()

    def run(self):
        '''Tune ridge and boosting (with and without PCA) on validation, refit every January, save scores.'''
        raise NotImplementedError("step07_train_models is not written yet")


if __name__ == '__main__':
    ###################################################################
    '''
    Tune ridge and boosting (with and without PCA) on validation, refit every January, save scores.
    The checklist at the top of this file lists what each method must do.
    '''
    ###################################################################
    modeltrainer = ModelTrainer()
    modeltrainer.run()
