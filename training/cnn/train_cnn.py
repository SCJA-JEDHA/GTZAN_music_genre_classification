# Importation des bibliothèques #######
import torch
from torchinfo import summary
import matplotlib.pyplot as plt
import os
import json
import numpy as np
import torch.nn as nn
import torch.optim as optim
import boto3
import mlflow
import mlflow.pytorch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
import datetime
from torchviz import make_dot
import argparse
from torch.utils.data import DataLoader
import sys
from mlflow.models import infer_signature

# Fichiers de classe : l'architecture du modèle et la préparation d'images
from cnn_model import CNN_AudioSpectralV2, CNN_AudioSpectralV3, CNN_AudioSpectralV4
from image_dataset import ImageDataset
#######

####### VARIABLES ENVIRONNEMENT ET GENERALES #######
# Chargement des variables d'environnement, envoyées par launch_lightning.py
BUCKET = os.getenv("BUCKET")
MANIFEST_KEY = os.getenv("MANIFEST_KEY")
PRODUCTION_FEATURES = os.getenv("PRODUCTION_FEATURES")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI")
IMAGE = os.getenv("IMAGE")
PRESET_CNN = os.getenv("PRESET_CNN")
EPOCHS = int(os.getenv("EPOCHS", "200"))
CHALLENGER = os.getenv("CHALLENGER") == "true"
# Dataset GTZAN d'origine sur le S3
GTZAN_FEATURES = f"s3://{BUCKET}/music-database/gtzan-dataset-music-genre-classification/Data/features_30_sec.csv"
#

# Variables d'entraînement ###
NUM_CLASSES = 10
####### FIN VARIABLES #######
#
# Classe ModelCheckpoint : Vérification pour l'early stopping et la sauvegarde du modèle
class ModelCheckpoint:
    # filepath : chemin complet vers lequel le fichier sera sauvegardé
    # patience : délai d'époques à laquelle l'entrainement s'arrêtera
    # min_delta : delta de vérification de la condition surveillée (accuracy, loss, ou custom)
    # mode : min pour surveiller par exemple une meilleure loss (val loss qui baisse)
    # ou max pour surveiller par exemple une meilleure accuracy (val acc qui augmente)
    # ou une définition custom, par exemple surveiller une différence train_loss et val_loss qui reste en dessous de 0.2
    def __init__(self, filepath:str, patience:int=7, min_delta:float=0.001, mode:str="min"):
        self.filepath = filepath
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.count = 0
        self.best_score = None
        self.early_stop = False
    # model : à renseigner pour la sauvegarde
    # val_score : score à surveiller en min (meilleur min avec le delta) ou max
    def __call__(self, model, val_score):
        # Initialisation du val_score à l'appel de la classe
        if self.best_score is None:
            self.best_score = val_score
            torch.save(model.state_dict(), self.filepath)
            print("First save")
            return False
        # On reset le compteur de patience si on acquiet un meilleur val_score
        if (self.mode == "min" and val_score < (self.best_score - self.min_delta)) or \
            (self.mode == "max" and val_score > (self.best_score + self.min_delta)) or \
            (self.mode == "diff" and val_score <= 0.2) or \
            (self.mode == "none" and val_score == self.best_score):
            self.best_score = val_score
            self.count = 0
            torch.save(model.state_dict(), self.filepath)
            print("Save")
            return False
        # Si le score n'est pas meilleur aon augmente le count et s'il dépasse la patience on retoune True pour que l'entrainement déclenche l'early stopping
        else:
            print(f"{self.count}   ")
            self.count += 1
            if self.count >= self.patience:
                self.early_stop = True
            return self.early_stop 
###
#
# Fonction de train ###
def train_process(
    model:nn.Module, 
    train_loader:DataLoader, 
    val_loader:DataLoader, 
    criterion:nn.CrossEntropyLoss, 
    optimizer:optim.AdamW|optim.Adam, 
    epochs:int=200, 
    patience:int=7,
    scheduler=None) -> dict:

    d_early_stop = {

        "min": ModelCheckpoint(
            filepath = "best_model_gtzan.pth",
            patience = patience,
            min_delta = 0.001,
            mode = "min"
        ),

        "max" : ModelCheckpoint(
            filepath = "best_model_gtzan.pth",
            patience = patience,
            min_delta = 0.01,
            mode = "max"
        ),

        "diff" : ModelCheckpoint(
            filepath = "best_model_gtzan.pth",
            patience = patience,
            mode = "diff"
        ),

        "none" : ModelCheckpoint(
            filepath = "best_model_gtzan.pth",
            patience = patience,
            mode = "none"
        )
    }

    mycallback = d_early_stop[EARLY_STOP]

    # Dictionaire permettant de mémoriser la train_loss, val_loss, train_acc, val_acc
    d_history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': [], 'diff_loss' : []}
    # Sécurité pour ne pas descendre à un loss nulle
    min_loss_threshold = 1e-5 

    # On boucle sur les epochs pour l'entrainement
    for epoch in range(epochs):
        
        model.train()  # On passe le modèle en mode d'entrainement (modification des gradients)
        model = model.to(DEVICE) # On passe le modèle sur le GPU
        total_loss, correct = 0, 0  # Initialisation de la loss totale et des prédictions correctes

        # Training loop
        for inputs, labels in train_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()  # Reset des gradients avant chaque batch
            outputs = model(inputs).squeeze()  # Forward pass
            loss = criterion(outputs, labels)  # Calcul de la train_loss
            loss.backward()  # Rétropropagation (calcul des gradients)
            optimizer.step()  # Mise à jour des paramètres du modèle grace à l'optimizer

            total_loss += loss.item()  # Accumulation de la loss
            correct += (torch.argmax(outputs,dim=1) == labels).sum().item()  # On compte les prédictions correctes

        # Calcul de la loss moyenne pour TRAIN -> train_loss pour l'époque, idem pour l'accuracy
        train_loss = total_loss / len(train_loader)
        train_acc = correct / len(train_loader.dataset)

        # CONDITION DE SÉCURITÉ : Arrêt si la train_loss approche de zéro
        if train_loss < min_loss_threshold:
            torch.save(model.state_dict(), FILEPATH)
            best_epoch = epoch + 1
            print(f"\n--- Arrêt de sécurité : Train Loss quasi nulle ({train_loss:.6f}) à l'époque {epoch+1} ---")
            break

        # Phase de validation (on vérifie la qualité de l'entrainement sur des données non-vues, on ne calcule pas les gradients)
        model.eval()  # Passage en mode évaluation (sans calcul de gradient)
        val_loss, val_correct = 0, 0
        with torch.no_grad():  # Process d'inférence sans calcul de gradients
            for inputs, labels in val_loader:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(inputs)
                #outputs = model(inputs).squeeze()  # Inférence
                loss = criterion(outputs, labels)  # Calcul de la val_loss
                val_loss += loss.item()  # Accumulation del a val_loss
                val_correct += (torch.argmax(outputs,dim=1) == labels).sum().item()  # On compte les prédictions correctes

            # Calcul de la loss moyenne pour VALIDATION -> val_loss pour l'époque, idem pour l'accuracy
            val_loss /= len(val_loader)
            val_acc = val_correct / len(val_loader.dataset)

        diff_loss = val_loss - train_loss

        # Enregistrement des métriques d'entrainement dans MLFLOW
        mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss,
                            "val_acc": val_acc, "loss_diff": diff_loss}, step=epoch)

        # Enregistrement des métriques d'entrainement dans le dictionnaire
        d_history['loss'].append(train_loss)
        d_history['val_loss'].append(val_loss)
        d_history['accuracy'].append(train_acc)
        d_history['val_accuracy'].append(val_acc)
        d_history['diff_loss'].append(diff_loss)
                
        # Step du scheduler : si définit, le scheduler va executer une opération supplémentaire sur le LR en fonction de la surveillance d'entrainement
        if scheduler is not None:
            scheduler.step()
        
        if EARLY_STOP == "min":
            score_to_send = val_loss
        elif EARLY_STOP == "max":
            score_to_send = val_acc
        elif EARLY_STOP == "diff":
            score_to_send = diff_loss
        else:
            score_to_send = 1
        
        # Surveillance early stop sur la val_loss : si elle ne descend plus passé un délais de patience, on arrête l'entrainement
        stop = mycallback(model, score_to_send)
        # Le compteur est à 0 quand le modèle vient d'être sauvegardé : on retient l'époque
        if mycallback.count == 0:
            best_epoch = epoch + 1
        if stop:
            print(f"Early stopping à l'époque {epoch}")
            break

        # Affichage de l'amélioration
        print(f"\nEpoch [{epoch+1}/{epochs}], Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} Diff Loss {diff_loss:.4f}         ", end = "")

    # Enregistrement de l'époque du meilleur modèle dans MLFLOW
    mlflow.log_metric("best_epoch", best_epoch)

    return d_history
###
#
# Fonction de graphique loss val et diff_loss ###
def mlflowg_historic(d_history:dict):
    
    # Graphique LOSS
    fig_loss, ax1 = plt.subplots(figsize=(10, 4))
    # Ajout des courbes
    ax1.plot(d_history["loss"], label="Training loss", color="blue", linestyle="-")
    ax1.plot(d_history["val_loss"], label="Validation loss", color="green", linestyle="-")
    # Titre et axes
    ax1.set_title('Training Loss et Val Loss à travers les époques')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Cross Entropy')
    ax1.legend()
    # Log MLFLOW
    mlflow.log_figure(fig_loss, "history_loss.png")
    # Fermeture
    plt.close(fig_loss)

    # Graphique ACCURACY
    fig_acc, ax2 = plt.subplots(figsize=(10, 4))
    # 2. Ajout des courbes
    ax2.plot(d_history["accuracy"], label="Training Acc", color="red", linestyle="-")
    ax2.plot(d_history["val_accuracy"], label="Validation Acc", color="purple", linestyle="-")
    # Titre et axes
    ax2.set_title('Training Accuracy et Val Accuracy à travers les époques')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    # Log MLFLOW
    mlflow.log_figure(fig_acc, "history_acc.png")
    # Fermeture
    plt.close(fig_acc)

    # Graphique DIFF LOSS
    fig_diff, ax3 = plt.subplots(figsize=(10, 4))
    # Ajout de la courbe
    ax3.plot(d_history["diff_loss"], label="Loss Difference", color="red", linestyle="-")
    # Titre et axes
    ax3.set_title('Différence entre train_loss et val_loss à travers les époques')
    ax3.set_xlabel('Epochs')
    ax3.set_ylabel('Différence de loss')
    ax3.legend()
    # Log MLFLOW
    mlflow.log_figure(fig_diff, "diff_loss.png")
    # Fermeture
    plt.close(fig_diff)
###

####### MAIN PROCESS #######
#
if __name__ == "__main__":
    # Parser des arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--experiment_name", type=str, default="audio_classifier")
    parser.add_argument("--model_version", type=str, default="v2")
    parser.add_argument("--optimizer_name", type=str, default="AdamW")
    parser.add_argument("--n_epochs", type=int, default=EPOCHS)
    parser.add_argument("--filepath", type=str, default="best_model_gtzan.pth")
    parser.add_argument("--mlflow_model_name", type=str, default="baseline_cnn_audio_classifier")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--early_stop", type=str, default="min")
    parser.add_argument("--scheduler", type=str, default="none")
    args = parser.parse_args()

    # Récupération des arguments
    BATCH_SIZE = args.batch_size
    RANDOM_STATE = args.random_state
    LR = args.lr
    WEIGHT_DECAY = args.weight_decay
    EXPERIMENT_NAME = args.experiment_name
    MODEL_VERSION = args.model_version
    OPTIMIZER_NAME = args.optimizer_name
    N_EPOCHS = args.n_epochs
    FILEPATH = args.filepath
    PATIENCE = args.patience
    MLFLOW_MODEL_NAME = "MGC_images_CNN_challenger" if CHALLENGER else args.mlflow_model_name
    EARLY_STOP = args.early_stop
    SCHEDULER = args.scheduler

    # Arrêt immédiat s'il manque une variable
    for varname in ["BUCKET", "MANIFEST_KEY", "PRODUCTION_FEATURES", "MLFLOW_TRACKING_URI", "IMAGE", "PRESET_CNN"]:
        if not os.getenv(varname):
            sys.exit(f"Variable absente : {varname}")

    # Initialisation CPU/GPU et vérification pour continuer
    DEVICE = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    if DEVICE == "cpu":
        sys.exit("Le device cuda n'est pas disponible pour l'entraînement, veuillez passer en GPU.")

    # Graine fixée avant la création du modèle, pour pouvoir reproduire l'entraînement
    torch.manual_seed(RANDOM_STATE)

    # Dictionnaire des modèles
    # Si on souhaite en ajouter un, on écrit la classe dans cnn_model.py puis on l'ajoute ici
    d_model_version = {
        "v2" : CNN_AudioSpectralV2(num_classes=NUM_CLASSES),
        "v3" : CNN_AudioSpectralV3(num_classes=NUM_CLASSES),
        "v4" : CNN_AudioSpectralV4(num_classes=NUM_CLASSES)
    }

    # Lecture du manifeste : la liste des morceaux avec leur partition
    s3 = boto3.client("s3")
    manifeste = json.loads(s3.get_object(Bucket=BUCKET, Key=MANIFEST_KEY)["Body"].read())
    rows_train = [row for row in manifeste["rows"] if row["split"] == "train"]
    rows_val = [row for row in manifeste["rows"] if row["split"] == "validation"]
    rows_test = [row for row in manifeste["rows"] if row["split"] == "test"]

    # Création d'un mapping pour encoder les classes, dans l'ordre alphabétique
    unique_labels = sorted({row["label"] for row in rows_train})
    mapping_LI = {l : unique_labels.index(l) for l in unique_labels}
    print("Mapping definition as : {}".format(mapping_LI))

    # Affichage des tailles
    print("Taille du train : ", len(rows_train))
    print("Taille du val : ", len(rows_val))
    print("Taille du test : ", len(rows_test))

    # Création des ImageDataset avec les transformations
    ids_train = ImageDataset(rows_train, mapping_LI, augment = True)
    ids_val = ImageDataset(rows_val, mapping_LI)
    ids_test = ImageDataset(rows_test, mapping_LI)

    # Création des DataLoader que nous utiliserons pour l'entrainement et le test
    train_loader = DataLoader(ids_train, batch_size = BATCH_SIZE, shuffle = True, drop_last = True)
    val_loader = DataLoader(ids_val, batch_size = BATCH_SIZE, shuffle = False)
    test_loader = DataLoader(ids_test, batch_size = BATCH_SIZE)

    # Tracking avec MLFLOW
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.pytorch.autolog(log_models=False)

    # Instanciation du modèle, du criterion et de l'optimizer
    model_cnn = d_model_version[MODEL_VERSION]
    criterion = nn.CrossEntropyLoss()

    d_optimizer = {
        "Adam" : optim.Adam(model_cnn.parameters(), lr=LR, weight_decay=WEIGHT_DECAY),
        "AdamW" : optim.AdamW(model_cnn.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    }
    optimizer = d_optimizer[OPTIMIZER_NAME]
    d_scheduler = { "none" : None,
                   "cosine" : optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)}
    scheduler = d_scheduler[SCHEDULER]

    full_dt = datetime.datetime.now()
    soft_dt = full_dt.strftime("%Y%m%d_%H%M%S")

    # Loggin MLFLOW et process
    with mlflow.start_run(run_name="CNN_audio_classifier_" + soft_dt):

        # Nom de l'image Docker pour pouvoir réentraîner avec la même
        mlflow.set_tag("image", IMAGE)
        mlflow.set_tag("preset_cnn", PRESET_CNN)

        mlflow.log_params({
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "epochs": N_EPOCHS,
            "patience": PATIENCE,
            "num_classes": NUM_CLASSES,
            "device": str(DEVICE),
            "model_version": MODEL_VERSION,
            "random_state": RANDOM_STATE,
            "early_stop": EARLY_STOP,
            "scheduler": SCHEDULER,
            "gtzan_input": GTZAN_FEATURES,
            "production_input": PRODUCTION_FEATURES
        })

        # Le manifeste et le mapping, nécessaires à la validation du challenger
        mlflow.log_dict(manifeste, "training_data_manifest.json")
        mlflow.log_dict(mapping_LI, "label_mapping.json")

        # Entrainement : PROCESS QUI S'AFFICHERA PRINCIPALEMENT
        d_history = train_process(
            model=model_cnn,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            epochs=N_EPOCHS,
            patience=PATIENCE,
            scheduler=scheduler
        )

        # PREDICTIONS ET LOGS MLFLOW
        # Instanciation du meilleur modèle sauvegaré
        best_model = d_model_version[MODEL_VERSION]
        best_model.load_state_dict(torch.load(FILEPATH))
            
        # Envoi en GPU pour prédiction du test_loader
        best_model.to(DEVICE)
        best_model.eval()
            
        Y_true, Y_pred = [], []
            
        with torch.no_grad():

            for batch_X, batch_Y in test_loader:

                batch_X, batch_Y = batch_X.to(DEVICE), batch_Y.to(DEVICE)
                output = best_model(batch_X)

                _, predicted = torch.max(output, 1)
                Y_true.extend(batch_Y.cpu().numpy())
                Y_pred.extend(predicted.cpu().numpy())

        Y_true = np.array(Y_true)
        Y_pred = np.array(Y_pred)
        #####

        # Création des scores #####
        test_acc = accuracy_score(Y_true, Y_pred)
        test_f1 = f1_score(Y_true, Y_pred, average="macro")
        # MLFLOW LOG des scores
        # LOG MLFLOW Divers #####
        mlflow.log_metric("TEST_accuracy", test_acc)
        mlflow.log_metric("TEST_model_f1", test_f1)
        #####
            
        # MLFLOW LOG du meilleur modèle
        input_dummy = torch.randn(1, 2, 128, 256).to(DEVICE)
        with torch.no_grad():
            output_dummy = best_model(input_dummy)
        # Signature pour enregisterer le modèle
        signature = infer_signature(input_dummy, output_dummy)
        # MLGLOW Modèle
        model_info = mlflow.pytorch.log_model(
            pytorch_model=best_model,
            name=MLFLOW_MODEL_NAME,
            registered_model_name=MLFLOW_MODEL_NAME,
            code_paths=["cnn_model.py"], # Enregistre l'architecture avec le modèle, pour pouvoir le recharger ailleurs
            signature=signature, # Enregistre le format d'entrée/sortie
            input_example=input_dummy[:1].cpu().numpy() # Enregistre une image spectrale pour l'interface visuelle [History]
        )
        #####

        # Création de CMD #####
        class_names = list(mapping_LI.keys())
        fig, ax = plt.subplots(figsize=(10, 8))
        disp = ConfusionMatrixDisplay.from_predictions(
            Y_true, 
            Y_pred, 
            display_labels=class_names,
            normalize="true",
            colorbar = "false",
            cmap='Blues', 
            xticks_rotation=45,
            values_format=".0%",
            ax=ax
        )
        plt.title("Matrice de confusion de test du CNN")
        # LOG MLFLOW CMD
        mlflow.log_figure(fig, "confusion_matrix_audio_classifier_cnn.png")
        #####

        # Création du graphe #####
        try:
            y = model_cnn(torch.randn(1, 2, 128, 256).to(DEVICE))
            dot = make_dot(y, params = dict(model_cnn.named_parameters()))
            img = dot.render("logged_model_graph", format="png")
            # MLFLOW LOG du graphe
            mlflow.log_artifact(img)
        except Exception as e:
            print(f"Graphe du modèle non créé : {e}")
        #####

        # Création du summary #####
        model_summary = summary(model_cnn, input_size = (1, 2, 128, 256))
        with open("model_summary.txt", "w") as file:
            file.write(str(model_summary))
        # MLFLOW LOG du summary
        mlflow.log_artifact("model_summary.txt")
        #####

        # MLFLOW LOG LOSS ACC
        mlflowg_historic(d_history)
        #####

        # Log en challenger si challenger spécifié
        if CHALLENGER:
            mlflow.MlflowClient().set_registered_model_alias(MLFLOW_MODEL_NAME, "challenger", model_info.registered_model_version)
        print(f"Modèle enregistré : {MLFLOW_MODEL_NAME} v{model_info.registered_model_version} | test accuracy {test_acc:.3f}")
        ###