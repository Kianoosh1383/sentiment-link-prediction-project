# src/model.py

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pandas as pd
from feature_engineering import create_features
def train_link_prediction_model(X, y):
    """
    This function splits data into training and testing sets,
    trains a Random Forest model, and evaluates its performance.
    """
    
    # 1. Split data into training (80%) and testing (20%) sets
    # random_state=42 ensures reproducibility of results
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"--- Training model with {len(X_train)} samples ---")
    
    # 2. Define Random Forest Classifier
    # n_estimators is the number of trees in the forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # 3. Train the model
    model.fit(X_train, y_train)
    
    # 4. Predict on the test set for evaluation
    y_pred = model.predict(X_test)
    
    # 5. Print evaluation metrics
    print("\n[Model Evaluation Results]")
    print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 6. Feature Importance analysis
    # This shows which features contributed most to the prediction
    features_names = ['Sentiment Diff', 'Common Neighbors', 'Jaccard']
    importances = model.feature_importances_
    
    print("\n[Feature Importances]")
    for name, importance in zip(features_names, importances):
        print(f"{name}: {importance:.4f}")
        
    return model, X_test, y_test


def predict_link(model, feature_vector):
    """
    this function is used to check whether two users can be paired or not
    """
    prediction = model.predict([feature_vector])
    probability = model.predict_proba([feature_vector])
    return prediction[0], probability[0]
# def predict_link_between_users(model, user_a, user_b, G, user_sentiment):
#     """
#     Predict whether a link can exist between two users.

#     Parameters:
#         model: Trained machine learning model
#         user_a (str): First user
#         user_b (str): Second user
#         G (networkx.Graph): User graph
#         user_sentiment (dict): Dictionary of user sentiment scores

#     Returns:
#         dict: Prediction result including features and probabilities
#     """

#     # Check whether both users exist in the graph
#     if user_a not in G.nodes or user_b not in G.nodes:
#         return {
#             "error": "One or both users are not present in the graph."
#         }

#     # Extract features for the user pair
#     features = create_features(user_a, user_b, G, user_sentiment)

#     # Make prediction
#     prediction = model.predict([features])[0]
#     probability = model.predict_proba([features])[0]

#     # Return structured result
#     return {
#         "user_a": user_a,
#         "user_b": user_b,
#         "sentiment_diff": features[0],
#         "common_neighbors": features[1],
#         "jaccard": features[2],
#         "prediction": int(prediction),
#         "probability_no_link": float(probability[0]),
#         "probability_link": float(probability[1])
#     }
