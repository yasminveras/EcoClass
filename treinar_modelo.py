import os
from pathlib import Path

import joblib
import numpy as np
import torch
import matplotlib.pyplot as plt

from transformers import AutoImageProcessor, AutoModel
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. CAMINHOS DO PROJETO
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CAMINHO_DATASET = BASE_DIR / "dataset" / "imagens"
PASTA_MODELO = BASE_DIR / "modelo_final"

PASTA_MODELO.mkdir(parents=True, exist_ok=True)

MODELO_NOME = "facebook/dinov2-base"

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"

print("====================================")
print("       ECOCLASS - TREINAMENTO")
print("====================================")

print("Dispositivo utilizado:", DISPOSITIVO)


# ==========================================
# 2. CARREGAMENTO DO DATASET
# ==========================================

if not CAMINHO_DATASET.exists():
    raise FileNotFoundError(
        f"Dataset não encontrado: {CAMINHO_DATASET}"
    )

dados = ImageFolder(CAMINHO_DATASET)

classes = dados.classes

print("\nClasses encontradas:", classes)

for classe in classes:
    quantidade = len([
        arquivo for arquivo in (CAMINHO_DATASET / classe).iterdir()
        if arquivo.suffix.lower() in
        (".jpg", ".jpeg", ".png", ".webp")
    ])

    print(f"{classe}: {quantidade} imagens")


# ==========================================
# 3. DIVISÃO TREINO E TESTE
# ==========================================

indices = np.arange(len(dados))
rotulos = np.array(dados.targets)

indices_treino, indices_teste = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=rotulos
)

dados_treino = Subset(dados, indices_treino)
dados_teste = Subset(dados, indices_teste)

print("\nDivisão concluída!")
print("Treinamento:", len(dados_treino))
print("Teste:", len(dados_teste))


# ==========================================
# 4. CARREGAMENTO DO DINOv2
# ==========================================

print("\nCarregando DINOv2...")

processador = AutoImageProcessor.from_pretrained(
    MODELO_NOME
)

modelo = AutoModel.from_pretrained(
    MODELO_NOME
)

modelo = modelo.to(DISPOSITIVO)
modelo.eval()

print("DINOv2 carregado com sucesso!")


# ==========================================
# 5. PREPARAÇÃO DOS DADOS
# ==========================================

def organizar_lote(lote):

    imagens, rotulos = zip(*lote)

    return list(imagens), torch.tensor(rotulos)


carregador_treino = DataLoader(
    dados_treino,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    collate_fn=organizar_lote
)

carregador_teste = DataLoader(
    dados_teste,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    collate_fn=organizar_lote
)

print("\nPreparação concluída!")
print("Classes:", classes)


# ==========================================
# 6. EXTRAÇÃO DE CARACTERÍSTICAS
# ==========================================

def extrair_embeddings(carregador):

    embeddings = []
    rotulos_extraidos = []

    with torch.inference_mode():

        for numero, (imagens, labels) in enumerate(carregador):

            entradas = processador(
                images=imagens,
                return_tensors="pt"
            )

            entradas = {
                chave: valor.to(DISPOSITIVO)
                for chave, valor in entradas.items()
            }

            saidas = modelo(**entradas)

            caracteristicas = saidas.last_hidden_state[:, 0, :]

            embeddings.append(
                caracteristicas.cpu().numpy()
            )

            rotulos_extraidos.append(
                labels.numpy()
            )

            if (numero + 1) % 50 == 0:
                print(
                    f"Lotes processados: {numero + 1}"
                )

    return (
        np.concatenate(embeddings),
        np.concatenate(rotulos_extraidos)
    )


print("\nExtraindo características do treinamento...")

X_treino, y_treino = extrair_embeddings(
    carregador_treino
)

print("\nExtraindo características do teste...")

X_teste, y_teste = extrair_embeddings(
    carregador_teste
)

print("\nEmbeddings de treinamento:", X_treino.shape)
print("Embeddings de teste:", X_teste.shape)


# ==========================================
# 7. TREINAMENTO DO SVM
# ==========================================

print("\nIniciando treinamento do SVM...")

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(class_weight="balanced"))
])

parametros = [
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1, 10]
    },
    {
        "svm__kernel": ["rbf"],
        "svm__C": [1, 10, 100],
        "svm__gamma": ["scale"]
    }
]

validacao = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

busca = GridSearchCV(
    pipeline,
    parametros,
    cv=validacao,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

busca.fit(X_treino, y_treino)

svm = busca.best_estimator_

print("\nMelhores parâmetros:", busca.best_params_)
print("Melhor resultado:", busca.best_score_)


# ==========================================
# 8. AVALIAÇÃO DO MODELO
# ==========================================

print("\nAvaliando o modelo...")

previsoes = svm.predict(X_teste)

acuracia = accuracy_score(
    y_teste,
    previsoes
)

print("\nAcurácia:", acuracia)

print("\nRelatório de classificação:")

print(
    classification_report(
        y_teste,
        previsoes,
        target_names=classes
    )
)

matriz = confusion_matrix(
    y_teste,
    previsoes
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=classes
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Matriz de Confusão - EcoClass")
plt.tight_layout()
plt.show()


# ==========================================
# 9. SALVAMENTO DOS MODELOS
# ==========================================

print("\nSalvando modelos...")

joblib.dump(
    svm,
    PASTA_MODELO / "svm_modelo.pkl"
)

joblib.dump(
    classes,
    PASTA_MODELO / "classes.pkl"
)

modelo.save_pretrained(
    PASTA_MODELO / "dinov2"
)

processador.save_pretrained(
    PASTA_MODELO / "dinov2"
)

print("\n====================================")
print("     ECOCLASS SALVO COM SUCESSO!")
print("====================================")

print("Arquivos salvos em:", PASTA_MODELO)

print("- svm_modelo.pkl")
print("- classes.pkl")
print("- dinov2/")