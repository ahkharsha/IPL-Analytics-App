import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred) * 100
    roc = roc_auc_score(y_test, y_pred_proba)
    print(f"{name: <35} | Accuracy: {acc:.2f}% | ROC-AUC: {roc:.3f}")
    return model

def main():
    df = pd.read_csv('data/deliveries.csv')

    df['is_wicket'] = pd.to_numeric(df['is_wicket']).fillna(0)
    df['is_dot'] = (df['total_runs'] == 0).astype(int)
    df['is_boundary'] = df['batsman_runs'].isin([4, 6]).astype(int)

    # Aggregate ball-by-ball data 
    over_data = df.groupby(['match_id', 'inning', 'over']).agg(
        runs=('total_runs', 'sum'),
        wickets=('is_wicket', 'sum'),
        dots=('is_dot', 'sum'),
        boundaries=('is_boundary', 'sum')
    ).reset_index()

    over_data = over_data.sort_values(by=['match_id', 'inning', 'over'])

    over_data['cumulative_runs'] = over_data.groupby(['match_id', 'inning'])['runs'].cumsum()
    over_data['cumulative_wickets'] = over_data.groupby(['match_id', 'inning'])['wickets'].cumsum()

    # Shift aggregated features
    shifted_features = over_data.groupby(['match_id', 'inning'])[['runs', 'wickets', 'dots', 'boundaries', 'cumulative_runs', 'cumulative_wickets']].shift(1)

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

    # Encode current over 
    over_data['is_powerplay'] = (over_data['current_over_number'] <= 6).astype(int)
    over_data['is_middle'] = ((over_data['current_over_number'] >= 7) & (over_data['current_over_number'] <= 15)).astype(int)
    over_data['is_death'] = (over_data['current_over_number'] >= 16).astype(int)

    final_data = over_data[over_data['current_over_number'] > 1].dropna().copy()

    features = ['prev_over_dots', 'prev_over_boundaries', 'prev_over_wickets', 'prev_over_runs', 
                'is_powerplay', 'is_middle', 'is_death', 'score_runs', 'score_wickets', 'run_rate']
    
    y = final_data['wicket_fell']

    # 1. Multi-Model Comparison
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced'),
        "Random Forest": RandomForestClassifier(random_state=42, class_weight='balanced'),
        "XGBoost": XGBClassifier(random_state=42, scale_pos_weight=(y.value_counts()[0] / max(y.value_counts()[1], 1)), eval_metric='logloss')
    }

    print("Model Comparison (Baseline Features)")
    X = final_data[features]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    trained_models = {}
    for name, m in models.items():
        trained_models[name] = evaluate_model(name, m, X_train, X_test, y_train, y_test)
    
    # 2. Ablation Study
    print("\nAblation Study (Using Logistic Regression)")
    ablations = {
        "Baseline (All Features)": features,
        "No 'Previous Over' stats": [f for f in features if not f.startswith('prev_over')],
        "No 'Match Phase' tags": [f for f in features if f not in ['is_powerplay', 'is_middle', 'is_death']],
        "No 'Current Score' stats": [f for f in features if f not in ['score_runs', 'score_wickets', 'run_rate']]
    }
    
    for study_name, ablated_features in ablations.items():
        X_ab = final_data[ablated_features]
        X_train_ab, X_test_ab, y_train, y_test = train_test_split(X_ab, y, test_size=0.2, random_state=42)
        lr = LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced')
        evaluate_model(study_name, lr, X_train_ab, X_test_ab, y_train, y_test)

    print("\nScenarios (Using Best Logistic Regression Baseline)")
    model = trained_models["Logistic Regression"]

    scenarios = [
        {"name": "Scenario A: Low pressure, 80/2, Over 10", "data": [0, 3, 0, 15, 0, 1, 0, 80, 2, 8.88]},
        {"name": "Scenario B: Medium pressure, 70/3, Over 10", "data": [3, 0, 0, 4, 0, 1, 0, 70, 3, 7.77]},
        {"name": "Scenario C: High pressure, 60/4, Over 10", "data": [6, 0, 0, 0, 0, 1, 0, 60, 4, 6.66]},
        {"name": "Scenario D: Collapse, 55/5, Over 10", "data": [3, 0, 2, 2, 0, 1, 0, 55, 5, 6.11]},
        {"name": "Scenario E: Death overs, 150/6, Over 19", "data": [6, 0, 0, 0, 0, 0, 1, 150, 6, 8.33]},
    ]

    for s in scenarios:
        scenario_df = pd.DataFrame([s["data"]], columns=features)
        prob = model.predict_proba(scenario_df)[0][1]
        print(f"{s['name']}")
        print(f"Wicket prob: {prob * 100:.1f}%\n")

if __name__ == "__main__":
    main()
