import gradio as gr
import pandas as pd
import pickle
import numpy as np

# load the model
with open("stacking_model.pkl","rb") as file:
    model = pickle.load(file)

# main logic function
def predict_charges(age,sex,bmi,children,smoker,region):
    # Convert inputs to match model training format
    sex = sex.lower()
    smoker = smoker.lower()
    region = region.lower()
    
    input_df = pd.DataFrame([[age,sex,bmi,
                              children,smoker,region]],
                            columns=["age","sex","bmi",
                              "children","smoker","region"])
    # prediction
    prediction = model.predict(input_df)
    predicted_charge = float(prediction[0])
    return f"Predicted Medical Charges: { predicted_charge:,.2f}"

inputs = [
    gr.Number(label="Age"),
    gr.Dropdown(choices=['male','female'],label="Sex"),
    gr.Number(label="BMI"),
    gr.Number(label="Number of Children"),
    gr.Dropdown(choices=['yes','no'],label="Smoker"),
    gr.Dropdown(choices=['northeast','northwest','southeast','southwest'],label="Region")
    
]
# interface setup
app = gr.Interface(
    fn=predict_charges,
    inputs=inputs,
    outputs=gr.Textbox(label="Medical Charges Prediction"),
    title="Insurance Medical Charges Prediction",
    description="Enter your information to predict estimated medical charges"
)

# Launch the app
app.launch()