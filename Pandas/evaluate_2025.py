import os
import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

def build_features(df, match_col, inning_col):
    # Aggregate ball-by-ball data 
    over_data = df.groupby([match_col, inning_col, 'over']).agg(
        runs=('total_runs', 'sum'),
        wickets=('is_wicket', 'sum'),
        dots=('is_dot', 'sum'),
        boundaries=('is_boundary', 'sum')
    ).reset_index()

    over_data = over_data.sort_values(by=[match_col, inning_col, 'over'])

    over_data['cumulative_runs'] = over_data.groupby([match_col, inning_col])['runs'].cumsum()
    over_data['cumulative_wickets'] = over_data.groupby([match_col, inning_col])['wickets'].cumsum()

    # Shift aggregated features
    shifted_features = over_data.groupby([match_col, inning_col])[['runs', 'wickets', 'dots', 'boundaries', 'cumulative_runs', 'cumulative_wickets']].shift(1)

    over_data['prev_over_runs'] = shifted_features['runs']
    over_data['prev_over_wickets'] = shifted_features['wickets']
    over_data['prev_over_dots'] = shifted_features['dots']
    over_data['prev_over_boundaries'] = shifted_features['boundaries']
    
    over_data['score_runs'] = shifted_features['cumulative_runs'].fillna(0)
    over_data['score_wickets'] = shifted_features['cumulative_wickets'].fillna(0)

    over_data['wicket_fell'] = (over_data['wickets'] > 0).astype(int)
    over_data['current_over_number'] = over_data['over'] + 1
    
    over_data['run_rate'] = over_data['score_runs'] / (over_data['current_over_number'] - 1)
    over_data['run_rate'] = over_data['run_rate'].fillna(0)

    over_data['is_powerplay'] = (over_data['current_over_number'] <= 6).astype(int)
    over_data['is_middle'] = ((over_data['current_over_number'] >= 7) & (over_data['current_over_number'] <= 15)).astype(int)
    over_data['is_death'] = (over_data['current_over_number'] >= 16).astype(int)

    final_data = over_data[over_data['current_over_number'] > 1].dropna().copy()
    return final_data

def preprocess_old_data(filepath):
    df = pd.read_csv(filepath)
    df['is_wicket'] = pd.to_numeric(df['is_wicket'], errors='coerce').fillna(0)
    df['is_dot'] = (df['total_runs'] == 0).astype(int)
    df['is_boundary'] = df['batsman_runs'].isin([4, 6]).astype(int)
    return build_features(df, 'match_id', 'inning')

def preprocess_2025_data(filepath):
    df = pd.read_csv(filepath)
    df['is_wicket'] = df['player_dismissed'].notna().astype(int)
    df['total_runs'] = df['runs_of_bat'] + df['extras']
    df['is_dot'] = (df['total_runs'] == 0).astype(int)
    df['is_boundary'] = df['runs_of_bat'].isin([4, 6]).astype(int)
    return build_features(df, 'match_no', 'innings')

def main():
    print("Loading and processing past seasons data for training...")
    train_df = preprocess_old_data('data/deliveries.csv')
    
    print("Loading and processing 2025 season data for testing...")
    test_df = preprocess_2025_data('data/deliveries_2025.csv')

    features = ['prev_over_dots', 'prev_over_boundaries', 'prev_over_wickets', 'prev_over_runs', 
                'is_powerplay', 'is_middle', 'is_death', 'score_runs', 'score_wickets', 'run_rate']
    
    X_train = train_df[features]
    y_train = train_df['wicket_fell']
    
    X_test = test_df[features]
    y_test = test_df['wicket_fell']

    # Train on the old dataset
    model = LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced')
    model.fit(X_train, y_train)

    # Test on the completely unseen 2025 dataset
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    print(f"\nModel Validation on Unseen 2025 Data")
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.3f}")

    # Save the final model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/final_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model successfully saved to {model_path}")

if __name__ == "__main__":
    main()
