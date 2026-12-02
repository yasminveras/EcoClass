import streamlit as st
import torch
import joblib
import os
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


# ==========================================
# 1. CONFIGURAÇÃO DA PÁGINA
# ==========================================

st.set_page_config(
    page_title="EcoClass - Classificador de Resíduos",
    page_icon="♻️",
    layout="centered"
)


# ==========================================
# 2. CAMINHOS DOS MODELOS
# ==========================================

PASTA = Path(__file__).parent / "modelo_final"

CAMINHO_SVM = PASTA / "svm_modelo.pkl"
CAMINHO_CLASSES = PASTA / "classes.pkl"
CAMINHO_DINO = PASTA / "dinov2"


# ==========================================
# 3. CARREGAMENTO DOS MODELOS TREINADOS
# ==========================================

@st.cache_resource
def carregar_modelos():

    svm = joblib.load(CAMINHO_SVM)

    classes = joblib.load(CAMINHO_CLASSES)

    processador = AutoImageProcessor.from_pretrained(
        str(CAMINHO_DINO),
        local_files_only=True
    )

    modelo = AutoModel.from_pretrained(
        str(CAMINHO_DINO),
        local_files_only=True
    )

    modelo.to("cpu")
    modelo.eval()

    return svm, classes, processador, modelo


try:

    arquivos_necessarios = [
        CAMINHO_SVM,
        CAMINHO_CLASSES,
        CAMINHO_DINO / "config.json",
        CAMINHO_DINO / "model.safetensors"
    ]

    for arquivo in arquivos_necessarios:
        if not arquivo.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {arquivo}"
            )

    svm, classes, processador, modelo = carregar_modelos()

except Exception as erro:

    st.error("Não foi possível carregar os modelos.")

    st.exception(erro)

    st.stop()


# ==========================================
# 4. INFORMAÇÕES DOS MATERIAIS
# ==========================================

nomes = {
    "glass": "Vidro",
    "metal": "Metal",
    "paper": "Papel",
    "plastic": "Plástico"
}

informacoes = {

    "glass": (
        "Vidro",
        "O material identificado foi vidro. "
        "Separe garrafas e embalagens de vidro "
        "para a coleta seletiva."
    ),

    "metal": (
        "Metal",
        "O material identificado foi metal. "
        "Latas e embalagens metálicas podem "
        "ser encaminhadas à reciclagem."
    ),

    "paper": (
        "Papel",
        "O material identificado foi papel. "
        "Papéis limpos e secos podem ser "
        "separados para reciclagem."
    ),

    "plastic": (
        "Plástico",
        "O material identificado foi plástico. "
        "Separe embalagens plásticas para "
        "a coleta seletiva."
    )
}


# ==========================================
# 5. FUNÇÃO DE CLASSIFICAÇÃO
# ==========================================

def classificar(imagem):

    imagem = imagem.convert("RGB")

    entradas = processador(
        images=imagem,
        return_tensors="pt"
    )

    with torch.inference_mode():

        saidas = modelo(**entradas)

    caracteristicas = (
        saidas.last_hidden_state[:, 0, :].numpy()
    )

    previsao = svm.predict(caracteristicas)[0]

    resultado = classes[int(previsao)]

    return resultado


# ==========================================
# 6. TÍTULO DO PROJETO
# ==========================================

st.title("EcoClass")

st.subheader(
    "Classificação inteligente de resíduos por imagens"
)

st.write(
    "Utilize inteligência artificial para identificar "
    "materiais recicláveis a partir de fotografias."
)

st.caption("Modelo de classificação: DINOv2 + SVM")

st.divider()


# ==========================================
# 7. ENTRADA DA IMAGEM
# ==========================================

st.subheader("Enviar imagem")

arquivo = st.file_uploader(
    "Selecione uma imagem do computador",
    type=["jpg", "jpeg", "png", "webp"]
)


# ==========================================
# 8. PRÉ-VISUALIZAÇÃO E CLASSIFICAÇÃO
# ==========================================

if arquivo is not None:

    imagem = Image.open(arquivo).convert("RGB")

    st.image(
        imagem,
        caption="Imagem selecionada",
        use_container_width=True
    )

    if st.button(
        "Identificar material",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Analisando imagem..."):

                resultado = classificar(imagem)

            st.session_state["resultado"] = resultado
            st.session_state["imagem_nome"] = arquivo.name

        except Exception as erro:

            st.error("Erro durante a classificação.")

            st.exception(erro)


# ==========================================
# 9. EXIBIÇÃO DO RESULTADO
# ==========================================

if "resultado" in st.session_state:

    resultado = st.session_state["resultado"]

    if resultado in informacoes:

        nome, descricao = informacoes[resultado]

        st.divider()

        st.subheader("Resultado da classificação")

        st.success(f"Material identificado: {nome}")

        st.write(descricao)

        st.caption(
            f"Imagem analisada: {st.session_state['imagem_nome']}"
        )

    else:

        st.error("A classe retornada não foi reconhecida.")


# ==========================================
# 10. MATERIAIS RECONHECIDOS
# ==========================================

st.divider()

st.subheader("Materiais reconhecidos")

col1, col2, col3, col4 = st.columns(4)

col1.write("**Vidro**")
col2.write("**Metal**")
col3.write("**Papel**")
col4.write("**Plástico**")


# ==========================================
# 11. RODAPÉ
# ==========================================

st.divider()

st.caption(
    "EcoClass | Projeto de Inteligência Artificial"
)