# RadioScan — Classificador de Raio-X de Tórax (Flask + DenseNet121)

App web simples para usar o modelo treinado no notebook
`ML_-_TF_-_treino_chestxray.ipynb`. O usuário sobe uma imagem de raio-x,
o modelo prevê a classe (patologia), mostra a probabilidade de cada
classe e gera um mapa de calor **Grad-CAM** indicando a região da
imagem que mais influenciou a predição.

---

## 1. Estrutura do projeto

```
chestxray_app/
├── app.py                  # Backend Flask
├── requirements.txt
├── README.md
├── models/
│   ├── densenet121_chestxray.keras   ← copiar do Drive
│   ├── classes.json                  ← copiar do Drive
│   └── metricas.json                 ← copiar do Drive (opcional)
├── templates/
│   ├── index.html          # Página principal (upload + resultado)
│   └── sobre.html           # Página com métricas do modelo
└── static/
    ├── style.css
    └── app.js
```

## 2. Pré-requisitos

- Python 3.10 ou 3.11 (TensorFlow 2.16 não suporta 3.12 ainda em
  todas as plataformas)
- pip

## 3. Instalação

```bash
# 1. Crie e ative um ambiente virtual (recomendado)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Instale as dependências
pip install -r requirements.txt
```

## 4. Copiar os arquivos do modelo

No final do notebook de treino, três arquivos são salvos em:

```
/content/drive/MyDrive/chestxray_modelo/
├── densenet121_chestxray.keras
├── classes.json
└── metricas.json
```

Baixe os três do Google Drive e coloque dentro da pasta `models/` do
app, exatamente com esses nomes:

```
chestxray_app/models/densenet121_chestxray.keras
chestxray_app/models/classes.json
chestxray_app/models/metricas.json
```

> Sem o `.keras` e o `classes.json` o app **não inicia** — ele carrega
> o modelo na inicialização. O `metricas.json` é opcional e só é usado
> para exibir os números na página "Sobre o modelo".

## 5. Rodar o app

```bash
python app.py
```

Acesse no navegador:

```
http://localhost:5000
```

## 6. Como usar

1. Na página inicial, arraste ou selecione uma imagem de raio-x
   (PNG, JPG, JPEG ou BMP).
2. Clique em **"Analisar imagem"**.
3. O app mostra:
   - A imagem redimensionada (224×224) usada na predição
   - O mapa **Grad-CAM** sobreposto, indicando a região de maior
     atenção do modelo
   - A **classe predita** e a confiança (%)
   - A lista de **todas as classes** com suas probabilidades, em
     ordem decrescente
4. A página **"Sobre o modelo"** mostra as métricas de avaliação
   (acurácia top-1/top-3, AUC por classe, AUC macro, IoU médio do
   Grad-CAM, tamanhos dos splits) lidas de `metricas.json`.

## 7. Detalhes técnicos

- **Pré-processamento**: a imagem é convertida para RGB, redimensionada
  para 224×224 e normalizada com `tf.keras.applications.densenet.
  preprocess_input` — exatamente igual ao pipeline usado no treino.
- **Modelo**: DenseNet121 (ImageNet) + GlobalAveragePooling + Dropout
  + Dense(256, relu) + Dropout + Dense(N_classes, softmax). Treinado em
  duas fases (cabeça congelada → fine-tuning das últimas 50 camadas).
- **Grad-CAM**: calculado sobre a última camada convolucional da base
  DenseNet, usando a classe predita como alvo do gradiente.
- **Classes**: carregadas dinamicamente de `classes.json`, então o app
  se adapta automaticamente ao conjunto de classes do treino.

## 8. Aviso importante

Esta aplicação é uma ferramenta **educacional/demonstrativa**. As
predições **não substituem** diagnóstico médico profissional. Sempre
consulte um radiologista ou médico qualificado.

## 9. Solução de problemas

| Problema | Causa provável | Solução |
|---|---|---|
| `FileNotFoundError: models/densenet121_chestxray.keras` | Arquivo do modelo não copiado | Copie o `.keras` do Drive para `models/` |
| App demora para iniciar | TensorFlow carregando o modelo (~50–100 MB) | Normal, aguarde alguns segundos |
| Erro de memória / GPU | TF tentando usar GPU sem driver | Rode em CPU normalmente; o app funciona sem GPU |
| Imagem não suportada | Formato diferente de PNG/JPG/JPEG/BMP | Converta a imagem para um desses formatos |
