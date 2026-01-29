# Report: Predict Bike Sharing Demand with AutoGluon Solution
#### Christiana Adisa

## Initial Training
### What did you realize when you tried to submit your predictions? What changes were needed to the output of the predictor to submit your results?
Before I could submit, I had to create a submission.csv from the sample submission.csv and update the count column with the predictions from the test dataset. Then Kaggle will reject the submission if any of the values is less than zero (0), so I had to check and set every value to be greater than zero (>0)

### What was the top ranked model that performed?
For the initial training and prediction, 13 models trained and the top ranked model that performed is WeightedEnsemble_L3

## Exploratory data analysis and feature creation
### What did the exploratory analysis find and how did you add additional features?
The exploratory analysis help to visualize and find the count (hist) of each feature in the dataset. For example from the EDA, I realized there were only four seasons  and wprking day was either a 0 or 1.
To add additional features, I separated the datetime column into a new column called hour, which contains the hour value of the datetime and the code for this is
train["hour"] = pd.to_datetime(train['datetime']).dt.hour
test["hour"] = pd.to_datetime(test['datetime']).dt.hour

### How much better did your model preform after adding additional features and why do you think that is?
After adding additional features, the model preformed better than the previous one and I think so because the score_val for each model trained was smaller than the previous ones and the eval_metric used was root mean squared error.

## Hyper parameter tuning
ignored_columns = ['casual', 'registered']
hyperparameters = {
    'GBM': [
        {
            'extra_trees': True,
            'ag_args': {'name_suffix': 'XT'},
            'learning_rate': 0.01,
            'num_boost_round': 500,
            'max_depth': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.9,
        },
        {
            'ag_args': {'name_suffix': 'Default'},
            'learning_rate': 0.1,
            'num_boost_round': 300,
            'max_depth': 7,
        }
    ],
    # 'KNN': {
    #     'num_trees': 10,
    # },
    # 'RF':{
    #     'learning_rate':0.02
    # },
    'CAT': {
        'iterations': 500,
        'learning_rate': 0.03,
        'depth': 6,
    },
    'NN_TORCH': {
        'num_layers': 2,
        'hidden_size': 128,
        'dropout_prob': 0.3,
    }
}

# # Define hyperparameter tuning strategy
hpo_strategy = {
    'num_trials': 10,
    'scheduler': 'local',
    'searcher': 'random',
}
predictor_new_features = TabularPredictor(label="count", problem_type="regression", eval_metric='root_mean_squared_error',).fit(train_data=train.drop(columns=ignored_columns),
    time_limit=900,
    hyperparameters = hyperparameters,
    hyperparameter_tune_kwargs= hpo_strategy,
    presets='best_quality',
    )
### How much better did your model preform after trying different hyper parameters?
A little, I tried different hyperparameters. After trying the different parameters, the models did slightly well as compare to the previous models. Training the model after adding a new feature improved the performance of the model because the eval_metrics reduceds and the kaggle score also reduced. I think the reason is the added feature was an important feature needed in the dataset to give more relevant info for a better decision making. At this point the hyperparameter were also updated for each model as shown above.

# ignored_columns = ['casual', 'registered']

# predictor_new_features = TabularPredictor(label="count", eval_metric='root_mean_squared_error',).fit(train_data=train.drop(columns=ignored_columns),
#     time_limit=600,
#     presets="best_quality")

ignored_columns = ['casual', 'registered']
hyperparameters = {
    'GBM': [
        {
            'extra_trees': True,
            'ag_args': {'name_suffix': 'XT'},
            'learning_rate': 0.01,
            'num_boost_round': 3000,
            'max_depth': 10,
            'subsample': 0.8,
            'colsample_bytree': 0.9,
            'num_leaves': 64
        },
        {
            'ag_args': {'name_suffix': 'Default'},
            'learning_rate': 0.01,
            'num_boost_round': 3000,
            'max_depth': 7,
            'num_leaves': 64
        }
    ],
    # 'KNN': {
    #      'weights': 'distance',
    #     'n_neighbors': 5
    # },
    # 'RF':{
    #     'n_estimators': 500,
    #     'max_depth': 15,
    #     'min_samples_split': 5,
    #     'max_features': 'sqrt'
    # },
    'CAT': {
        'iterations': 3000,
        'learning_rate': 0.03,
        'depth': 6,
        'l2_leaf_reg': 3,
    'random_strength': 1,
    },
    'NN_TORCH': {
        'num_layers': 100,
        'hidden_size': 128,
        'dropout_prob': 0.3,
        'activation': 'relu',
        'learning_rate': 1e-3,
        'epochs': 100
    },
    'XT': {
    'n_estimators': 500,
    'max_depth': 15,
    'min_samples_split': 5,
    'max_features': 'sqrt'
}
}

# # Define hyperparameter tuning strategy
hpo_strategy = {
    'num_trials': 10,
    'scheduler': 'local',
    'searcher': 'random',
}
predictor_new_hpo = TabularPredictor(label="count", problem_type="regression", eval_metric='root_mean_squared_error',).fit(train_data=train.drop(columns=ignored_columns),
    time_limit=900,
    hyperparameters = hyperparameters,
    hyperparameter_tune_kwargs= hpo_strategy,
    presets='best_quality',
    )
Then after this, some hyperparameters were also tuned for each model as shown above, for example the num_boost_round under GBM was increase from 500 to 3000, allowing the model to build more trees which tries to correct the errors of the previous ones.

### If you were given more time with this dataset, where do you think you would spend more time?
I would spend it on tuning the hyperparameters in order to get the maximum performance from each model.

### Create a table with the models you ran, the hyperparameters modified, and the kaggle score.
For the NN models
|model|hpo1|hpo2|hpo3|score|
|--|--|--|--|--|
|initial|?|?|?|?|
|add_features|?|?|?|?|
|hpo|?|?|?|?|

### Create a line plot showing the top model score for the three (or more) training runs during the project.

nd009t-c1-intro-to-ml-project-starter/model_train_score.png


### Create a line plot showing the top kaggle score for the three (or more) prediction submissions during the project.

nd009t-c1-intro-to-ml-project-starter/model_test_score.png


## Summary
None
