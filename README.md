EcoClass ♻️

Sistema de classificação inteligente de resíduos por imagens

1. Sobre o projeto

O EcoClass é um sistema de classificação de resíduos desenvolvido utilizando Inteligência Artificial e visão computacional. Seu objetivo é identificar materiais recicláveis por meio de imagens, auxiliando na separação adequada dos resíduos e na conscientização sobre a coleta seletiva.

O sistema recebe uma imagem enviada pelo usuário, realiza sua análise e apresenta a categoria correspondente ao material identificado.

2. Classes reconhecidas

O modelo foi desenvolvido para identificar quatro categorias de materiais:

* Vidro (Glass)
* Metal
* Papel (Paper)
* Plástico (Plastic)

Além da identificação, a interface apresenta informações sobre o material e orientações de descarte e reciclagem.

3. Tecnologias utilizadas

* Python
* Streamlit
* PyTorch
* DINOv2 (Facebook)
* SVM (Support Vector Machine)
* Scikit-learn
* Hugging Face Transformers
* Google Colab
* Visual Studio Code

4. Desenvolvimento do modelo

O projeto utiliza o DINOv2 para extrair características visuais das imagens. Essas características são utilizadas como entrada para um classificador SVM, responsável por identificar a categoria do resíduo.

O conjunto de dados possui 6.316 imagens, distribuídas entre quatro classes:

Categoria	Quantidade
Glass	1.736
Metal	1.647
Paper	1.336
Plastic	1.597
Total	6.316

Os dados foram divididos em 80% para treinamento e 20% para teste, utilizando divisão estratificada e random_state=42.

A seleção dos parâmetros do SVM foi realizada utilizando GridSearchCV e validação cruzada StratifiedKFold.

Acesso ao dataset

Devido ao tamanho do conjunto de dados, as imagens não estão armazenadas diretamente neste repositório GitHub. O dataset está disponibilizado no Google Drive.

Link para acessar o dataset: https://drive.google.com/drive/folders/1xu8DeNMn_UQt-prJdCB5pmqmTi9I2WtM?usp=drive_link

O conjunto está organizado em quatro pastas, correspondentes às classes reconhecidas pelo modelo: glass, metal, paper e plastic.

5. Resultados

Na avaliação realizada com o conjunto de teste, o modelo apresentou:

* Acurácia: 98,58%.
* Precisão média (macro): aproximadamente 99%.
* Revocação média (macro): aproximadamente 99%.
* F1-score médio (macro): aproximadamente 99%.

Os resultados foram obtidos durante a avaliação do modelo no conjunto de teste.

6. Estrutura do projeto

Ecoclass/
│
├── modelo_final/
│   ├── svm_modelo.pkl
│   ├── classes.pkl
│   └── dinov2/
│
├── app.py
├── treinar_modelo.py
├── requirements.txt
├── README.md
├── .gitignore
└── .gitattributes

O dataset está armazenado separadamente no Google Drive e não faz parte dos arquivos enviados ao GitHub.

7. Como executar

Pré-requisitos

* Python instalado.
* Bibliotecas descritas no arquivo requirements.txt.
* Arquivos do modelo treinado disponíveis na pasta modelo_final.

Instalação das dependências

No terminal, execute:

pip install -r requirements.txt

Inicialização da aplicação

Execute o comando:

streamlit run app.py

A interface será aberta no navegador, permitindo o envio de imagens e a identificação dos materiais.

8. Arquivos principais

* app.py: aplicação e interface desenvolvida em Streamlit.
* treinar_modelo.py: código utilizado para treinamento e avaliação do modelo.
* modelo_final/: arquivos do modelo treinado.
* requirements.txt: dependências do projeto.
* .gitignore: arquivos e pastas ignorados pelo Git.
* .gitattributes: configurações de rastreamento de arquivos pelo Git LFS.
* README.md: documentação do projeto.

9. Finalidade

O EcoClass foi desenvolvido como projeto acadêmico na área de Inteligência Artificial, com foco na classificação de resíduos recicláveis e no incentivo à separação adequada dos materiais.