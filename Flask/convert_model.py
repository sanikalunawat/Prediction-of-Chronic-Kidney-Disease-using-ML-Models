import pickle
import xgboost as xgb
import numpy as np

try:
    # Load the pickled model
    with open('CKD.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Create a DMatrix with empty data just to save the model
    dtrain = xgb.DMatrix(np.zeros((1, 24)))  # Adjust feature count if needed
    
    # Get the booster from the model
    if hasattr(model, 'get_booster'):
        booster = model.get_booster()
        booster.save_model('CKD.model')
        print("Model converted successfully!")
    else:
        print("Error: Model doesn't have get_booster method")
except Exception as e:
    print(f"Error during conversion: {str(e)}")