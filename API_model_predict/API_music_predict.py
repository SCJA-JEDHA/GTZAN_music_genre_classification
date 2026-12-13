# API model predict 
# fastapi dev API_music_predict.py --port 8000


import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi import HTTPException , Query   
from enum import Enum
import pandas as pd
from pydantic import BaseModel
from typing import Literal, List, Union
from typing import Any, Dict
from typing import List, Union
from pydantic import BaseModel, field_validator

import mlflow
from dotenv import load_dotenv
import numpy as np
import os
# Load environment variables from the .env file (if present)
load_dotenv()

# declare ENV variables outside in .env file or somewhere else :
# MLFLOW_TRACKING_URI=""
# MLFLOW_REGISTERED_MODEL_NAME=""
# AWS_ACCESS_KEY_ID=""
# AWS_SECRET_ACCESS_KEY="""
# BACKEND_STORE_URI="" # That one is optional if you didn't set it above
# ARTIFACT_ROOT="s3..." # That one is optional if you didn't set it above
# PORT=8000  


# import model : 
MLFLOW_TRACKING_URI = os.environ["MLFLOW_TRACKING_URI"]
REGISTERED_MODEL_NAME = "MGC_features_SVM_baseline"
MODEL_ALIAS = "production_classifier"
MODEL_STAGE = "challenger"
IMAGE_NX          = 432
IMAGE_NY          = 288 
IMAGE_N = IMAGE_NX * IMAGE_NY
tracking_uri = "https://cyrilbrg-mlflow-music.hf.space/"


description = """
API for Music type classification
This API sends feature vector 
and gets model prediction class for "genre" 
 
## Introduction Endpoints

Here are two endpoints you can try:
* `/`: **GET** request that display a simple default message.
* `/greetings`: **GET** request that display a "hello message"

## Blog Endpoints

Imagine this API deals with blog articles. With the following endpoints, you can retrieve and create blog posts 
* `/blog-articles/{blog_id}`: **GET** request that retrieve a blog article given a `blog_id` as `int`.
* `/create-blog-article`: POST request that creates a new article

## Machine Learning

This is a Machine Learning endpoint that predict salary given some years of experience. Here is the endpoint:

* `/predict` that accepts `floats`


Check out documentation below 👇 for more information on each endpoint. 
"""


### 
# Here you can define some configurations 
###
# class for model_dict:
class ItemModel(BaseModel):
    data: Dict[str, Any]


# class features 
class NumFeatures(BaseModel):
    # list of numeric features:
    filename : str
    length : int
    chroma_stft_mean : Union[int, float]
    chroma_stft_var : Union[int, float]
    rms_mean    : Union[int, float]
    rms_var : Union[int, float] 
    spectral_centroid_mean: Union[int, float]
    spectral_centroid_var :Union[int, float]
    spectral_bandwidth_mean : Union[int, float]
    spectral_bandwidth_var : Union[int, float] 
    rolloff_mean : Union[int, float]
    rolloff_var : Union[int, float] 
    zero_crossing_rate_mean : Union[int, float]
    zero_crossing_rate_var : Union[int, float]
    harmony_mean : Union[int, float]
    harmony_var : Union[int, float]
    perceptr_mean : Union[int, float]
    perceptr_var : Union[int, float]
    tempo : Union[int, float]
    mfcc1_mean : Union[int, float]
    mfcc1_var : Union[int, float]
    mfcc2_mean : Union[int, float]
    mfcc2_var : Union[int, float]
    mfcc3_mean : Union[int, float]
    mfcc3_var : Union[int, float]
    mfcc4_mean : Union[int, float]
    mfcc4_var : Union[int, float]
    mfcc5_mean : Union[int, float]
    mfcc5_var : Union[int, float]
    mfcc6_mean : Union[int, float]
    mfcc6_var : Union[int, float]
    mfcc7_mean : Union[int, float]
    mfcc7_var : Union[int, float]
    mfcc8_mean : Union[int, float]
    mfcc8_var : Union[int, float]
    mfcc9_mean : Union[int, float]
    mfcc9_var : Union[int, float]
    mfcc10_mean : Union[int, float]
    mfcc10_var : Union[int, float]
    mfcc11_mean : Union[int, float]
    mfcc11_var : Union[int, float]
    mfcc12_mean : Union[int, float]
    mfcc12_var : Union[int, float]
    mfcc13_mean : Union[int, float]
    mfcc13_var : Union[int, float]
    mfcc14_mean : Union[int, float]
    mfcc14_var : Union[int, float]
    mfcc15_mean : Union[int, float]
    mfcc15_var : Union[int, float]
    mfcc16_mean : Union[int, float]
    mfcc16_var : Union[int, float]
    mfcc17_mean : Union[int, float]
    mfcc17_var : Union[int, float]
    mfcc18_mean : Union[int, float]
    mfcc18_var : Union[int, float]
    mfcc19_mean : Union[int, float]
    mfcc19_var : Union[int, float]
    mfcc20_mean : Union[int, float]
    mfcc20_var : Union[int, float]
    label : str
    
# class image_coord 
    
class ImageCoord(BaseModel):
    # list of numeric features:
    
    #la liste est du type : 
    # [[],[],[]] : chaque liste a une taille de IMAGE_N elements float
    
    coord: List[Union[int, float]]

    @field_validator('coord')
    def check_length(cls, v):
        # if len(v) != IMAGE_N:
        #     raise ValueError(f'coord doit avoir une longueur de {IMAGE_N}, mais a {len(v)}')
        return v

    def __repr__(self):
        return f"ImageCoord(coord_len={len(self.coord)})"

class PredictionRequest_f(BaseModel):
    """ contient model_name & NumFeatures"""
    model_name: str
    num_features: NumFeatures

class PredictionRequest_i(BaseModel):
    """ contient model_name & ImageCoord"""
    model_name: str
    image_coords: ImageCoord

   
class BaseModelList(BaseModel):
    """
    Contient deux listes :
    - num_features : List[NumFeatures]
    - image_coords : List[ImageCoord]
    """

    num_features: List[NumFeatures]
    image_coords: List[ImageCoord]

    # Pydantic 2 utilise model_config au lieu de Config
    model_config = {
        "arbitrary_types_allowed": True  # si NumFeatures ou ImageCoord sont des types personnalisés
    }

# Modèle Pydantic pour la liste des features
class PredictionRequest(BaseModel):
    model_name: str
    list_features: BaseModelList

description = """
This is your app description, written in markdown code 

# This is a title 

* This is a bullet point 
"""

tags_metadata = [
    {
        "name": "Name_1",
        "description": "LOREM IPSUM NEC."
    },

    {
        "name": "Name_2",
        "description": "LOREM IPSUM NEC."
    }
]


# app.py 
# .transform(features)
# model.predict()
# MGC_features_SVM_baseline @challenger


# stocker un dico en var env : 
# my_dict = {"key1": "value1", "key2": "value2"}
#os.environ["MY_DICT"] = json.dumps(my_dict)
# model_dict = json.loads(os.environ["MODEL_DICT"])
# model_dict = {
#     "model1":{
#         "name":"MGC_features_SVM_baseline",
#         "type":"feature",
#         "model_uri":"models:/registered_model1@production"
#     },
#     "model2":{
#         "name":"toto",
#         "type":"image",
#         "model_uri":"models:/registered_model2@production"
        
#     }
# }
 

def list_mlflow_models(tracking_uri: str) -> list[str]:
    """Récupère la liste des modèles enregistrés dans MLflow."""
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.MlflowClient()
        models = [m.name for m in client.search_registered_models()]
        return models if models else ["(aucun modèle trouvé)"]
    except Exception as e:
        return [f"Erreur MLflow : {e}"]

def get_model_uri(model_name, stage="Production"):
    return f"models:/{model_name}@{stage}"

def get_model_uri_hard(model_name, stage="Production"):
    return "models:/MGC_features_SVM_baseline/2"

def detect_model_type(model_name: str) -> str:
    name = model_name.lower()
    if "cnn" in name:
        return "image"
    if "feature" in name:
        return "feature"
    return "unknown"



# PRODUCTION-MODEL SYNCHRONE #######
def s_production_model():
    # Création du client mlflow
    client = mlflow.MlflowClient()
    # Récupération du modèle standard pour le CNN
    models = client.search_registered_models()
    # Exception levée si non trouvé
    if not models:
        raise ValueError("Modèle non trouvé.")
    for m in models:
        if MODEL_ALIAS in m.aliases.keys():
            model = m
            version = m.aliases[MODEL_ALIAS]
            alias = MODEL_ALIAS
    
    if not model:
        raise HTTPException(status_code=400, detail="Aucun modèle en production trouvé.")
    # Récupéversion = model.versionrsions avec aliases
    return f"{model.name}/{version}"
#######
app = FastAPI(
    title="🪐 Music Classification model predict API",
    description=description,
    version="0.1",
    contact={
        "name": "Jedha",
        "url": "https://jedha.co",
    },
    openapi_tags=tags_metadata
)

"""

/unique-values - To be able to get unique values of a given column in the dataset

/groupby - To be able to group by a given column and chose an aggregation metric
           Front-End should be able to choose 
           which categorical column to use and which aggregation metric (sum, mean, max, min...)
           
/filter-by - To be able to filter by one or several, categories within your dataset
Front-End should be able to choose one column and one or several categories within that column

/quantile - To be able to retrieve the top x% or bottom x% values of a given column in the dataset

i.e the top 10% DailyRate or the lowest 5% DistanceFromHome
Front-End should be able to choose the percentage and to choose whether it's the top or low values"""

MODEL_ID = s_production_model()
FEATURE_MODEL = mlflow.pyfunc.load_model("models:/" + f"{MODEL_ID}")
model_dict: Dict[str, Any] = {}


@app.get("/")
async def root():
    return {"status": "ok", "model": MODEL_ID}


@app.get("/health")
async def health():
    """Léger, sans appel MLflow : sert au réveil du Space et au monitoring."""
    return {"status": "ok"}


@app.get("/model_list_mlflow")
async def index():
    """get the list of models of MLflow
    """
    liste_models = list_mlflow_models(MLFLOW_TRACKING_URI)
    
    return liste_models

@app.get("/get-model")
async def get_model():
    return {"current_model_dict": model_dict}


@app.post("/update-model")
async def update_model(payload: ItemModel):
    global model_dict
    
    # On met à jour la variable globale avec les données reçues
    model_dict = payload.data
    
    return {"message": "Dictionnaire mis à jour avec succès", "stored_data": model_dict}

    
@app.post("/predict_f")
async def predict_f(request: PredictionRequest_f):
    # Vérifier que le modèle demandé existe
    # if request.model_name not in model_dict:
    #     raise HTTPException(status_code=404, detail="Model not found")

    model_name = request.model_name
    num_features_0 = request.num_features
    
    num_features = pd.DataFrame(num_features_0)
    num_features = num_features.T
    num_features.columns = num_features.iloc[0]
    num_features = num_features.iloc[1:,:]
    print(num_features.columns)

    num_features.head()    
    
    #print(type(num_features))
    #model_type =  detect_model_type(model_name)
           
    # model_info = model_dict[request.model_key]
    # model_type = model_info["type"]
    # model_uri = model_info["model_uri"]

    # Charger le modèle MLflow
    # try:
    #     model_uri = get_model_uri_hard(model_name,stage=MODEL_STAGE)
    #     model = mlflow.pyfunc.load_model(model_uri)
    # except Exception as e:
    #     raise HTTPException(status_code=500, detail=f"Error loading model: {e}")

    # Sélectionner les features selon le type
    try:
    #     if model_type == "feature":
        #print('model type =features')
        features_df = num_features
        features_df.head()
        # Colonnes à supprimer si présentes
        cols_to_drop = ["filename", "length","label"]
        
        features_df = features_df.drop(columns=[col for col in cols_to_drop if col in features_df.columns])
        #print(features_df.head())
        # Faire la prédiction sur tout le DataFrame
        
        prediction = FEATURE_MODEL.predict(features_df)
        print(f"prediction: {prediction}")
        # Retourner la liste complète des prédictions
        response = {"predictions": prediction}

    # utiliser @app.post("/extract", tags=["features"]) pour fabriquer le json  
        
            
    #     else:
    #         raise HTTPException(status_code=400, detail="Unsupported model type")
    # except IndexError:
    #     raise HTTPException(status_code=400, detail="Insufficient features provided")
    except Exception as e:
         raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    return {"prediction": prediction.tolist() if hasattr(prediction, "tolist") else prediction}


@app.post("/predict_i")
async def predict_i(request: PredictionRequest_i):
    # Vérifier que le modèle demandé existe
    # if request.model_name not in model_dict:
    #     raise HTTPException(status_code=404, detail="Model not found")

    model_name = request.model_name
    image_coords= request.image_coords

    model_type =  detect_model_type(model_name)
           
    # model_info = model_dict[request.model_key]
    # model_type = model_info["type"]
    # model_uri = model_info["model_uri"]

    # Charger le modèle MLflow
    try:
        model_uri = get_model_uri(model_name,stage=MODEL_STAGE)
        model = mlflow.pyfunc.load_model(model_uri)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model: {e}")

    # Sélectionner les features selon le type
    try:
        if model_type == "image":
            # On prend la deuxième feature dans la liste
            #features_img = request.list_features[1]
            #features_img = request.list_features.image_coords
            prediction = model.predict(image_coords)
            
            response = {"prediction": prediction.tolist()}
        
            
        else:
            raise HTTPException(status_code=400, detail="Unsupported model type")
    except IndexError:
        raise HTTPException(status_code=400, detail="Insufficient features provided")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    return {"prediction": prediction.tolist() if hasattr(prediction, "tolist") else prediction}
