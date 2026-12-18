
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle

# Initialize API
app = FastAPI(
    title="Spam Message Detection System",
    description="Machine Learning Based Spam Message Prediction",
    version="2.0"
)

# Load Trained Model
with open("spam_model(1).pkl", "rb") as file:
    model = pickle.load(file)

# Load Vectorizer
with open("vectorizer(1).pkl", "rb") as file:
    vectorizer = pickle.load(file)


# Input Schema
class MessageDetails(BaseModel):

    message: str = Field(
        min_length=1,
        description="Enter a message for spam detection"
    )


# Home API
@app.get("/")
def home():

    return {
        "application": "Spam Message Detection System",
        "message": "Welcome to Spam Detection API",
        "version": "2.0",
        "status": "Running"
    }


# Health Check API
@app.get("/health")
def health_check():

    return {
        "system": "Spam Message Detection",
        "model": "Multinomial Naive Bayes",
        "vectorizer": "CountVectorizer",
        "status": "Active"
    }


# Model Information API
@app.get("/model-info")
def model_info():

    return {
        "algorithm": "Multinomial Naive Bayes",
        "input_type": "Text Message",
        "output_classes": [
            str(value) for value in model.classes_
        ],
        "status": "Ready"
    }


# Spam Prediction API
@app.post("/predict-spam")
def predict_spam(data: MessageDetails):

    try:

        # Get User Message
        message = data.message.strip()

        if not message:

            raise HTTPException(
                status_code=400,
                detail="Please enter a message."
            )

        # Text Vectorization
        input_data = vectorizer.transform([message])

        # Prediction
        prediction = model.predict(input_data)[0]

        # Probability
        probabilities = model.predict_proba(input_data)[0]

        probability_data = dict(
            zip(model.classes_, probabilities)
        )

        # Classification Result
        if str(prediction).strip().lower() == "spam":

            result = "Spam Message"
            security_status = "Warning"

        else:

            result = "Not Spam Message"
            security_status = "Safe"

        # API Response
        return {

            "message_details": {

                "input_message": message,

                "prediction": str(prediction),

                "result": result,

                "security_status": security_status

            },

            "probability": {

                "not_spam": round(
                    float(probability_data.get("ham", 0)) * 100, 2
                ),

                "spam": round(
                    float(probability_data.get("spam", 0)) * 100, 2
                )

            },

            "model": "Multinomial Naive Bayes",

            "status": "Success"

        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
