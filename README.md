# WIP

[![Python](https://img.shields.io/badge/Python-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics_YOLO-111F68)](https://www.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)](https://matplotlib.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)

## Sumário
- [Link do Youtube](#link-do-youtube)
- [Demo](#demo)
- [Arquitetura](#arquitetura)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Dataset](#dataset)
- [Modelos](#modelos)
- [Como Executar](#como-executar)
- [Referências](#referências)

## Link do Youtube
[![Assista no YouTube](https://img.youtube.com/vi/b3KJ7y-mbQc/maxresdefault.jpg)](https://youtu.be/b3KJ7y-mbQc)

## Demo

https://github.com/user-attachments/assets/a063bc74-9f66-4686-abb4-e586d82c540e

## Arquitetura
Entrada vídeo -> modelo de detecção (yolo) -> crops -> modelo de cnn -> soft voting -> saída top 2 espécies

TO DO: Fazer Data Augmentation nas classes que não tem performance tão alta (ex: Broad-tailed_Hummingbird, principalmente nas fêmeas, Allen e Rufous, já que erram bastante).

## Estrutura do Projeto
```text
deteccao-beija-flor-yolo-cnn/
├── configs/
├── data/
│   └── videos/
├── docs/
├── notebooks/
├── runs/
├── src/
│   ├── classification/
│   ├── common/
│   ├── detection/
│   ├── explainability/
│   └── inference/
├── weights/
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

### cub200
Base com 11.788 imagens de 200 espécies de aves, com caixa delimitadora anotada em cada imagem. Foram usadas 240 imagens de 4 espécies de beija-flor (Anna's, Ruby-throated, Rufous e Green Violetear), 60 de cada.

### NABirds
Base com mais de 48 mil imagens de aves norte-americanas, em 555 categorias visuais, com caixas delimitadoras anotadas. Algumas espécies têm categorias separadas para macho e fêmea/imaturo, o que gera o campo de estágio (M e F). Foram usadas 1.572 imagens de beija-flores (Annas, Ruby-throated, Rufous, Black-chinned, Calliope, Allens, Broad-tailed, Broad-billed, Costas).

<img width="890" height="490" alt="Image" src="https://github.com/user-attachments/assets/ea1db56e-d3b9-4a2b-b493-1510634494d3" />

O conjunto final reúne 1.812 imagens de 10 espécies, com uma caixa por imagem, divididas em:

| Divisão | Imagens |
|---|---|
| Treino | 1.274 |
| Validação | 269 |
| Teste | 269 |

### VB100
Base com 1.416 vídeos de 100 espécies de aves norte-americanas. Ela foi usada para testar o pipeline em vídeo (detecção, rastreamento e identificação da espécie). Os testes usaram 80 vídeos de beija-flores das espécies: Rufous, Black-chinned, Calliope, Allens, Costas.


## Modelos

### Detector: YOLO11s fine-tuned

Pesos: `hummingbird_detector_yolo11s_v1.pt`. Avaliação no conjunto de teste (269 imagens, 269 instâncias):

| Métrica | Valor |
|---|---|
| Precisão | 0.981 |
| Recall | 0.970 |
| mAP50 | 0.988 |
| mAP50-95 | 0.766 |

### Classificador: EfficientNet-B0

Identifica 10 espécies. Avaliação no conjunto de teste (269 imagens), com o modelo da época 27:

| Métrica | Valor |
|---|---|
| Acurácia | 0.710 |
| F1 macro | 0.728 |

Desempenho por espécie:

| Espécie | Precisão | Recall | F1 | Amostras |
|---|---|---|---|---|
| Allen's Hummingbird | 0.857 | 0.692 | 0.766 | 26 |
| Anna's Hummingbird | 0.800 | 0.762 | 0.780 | 42 |
| Black-chinned Hummingbird | 0.679 | 0.576 | 0.623 | 33 |
| Broad-billed Hummingbird | 0.800 | 0.842 | 0.821 | 19 |
| Broad-tailed Hummingbird | 0.560 | 0.700 | 0.622 | 20 |
| Calliope Hummingbird | 0.667 | 0.643 | 0.655 | 28 |
| Costa's Hummingbird | 0.667 | 0.706 | 0.686 | 17 |
| Green Violetear | 1.000 | 0.889 | 0.941 | 9 |
| Ruby-throated Hummingbird | 0.630 | 0.690 | 0.659 | 42 |
| Rufous Hummingbird | 0.694 | 0.758 | 0.725 | 33 |

Confusões mais frequentes (real → previsto):

- Allen's → Rufous: 8
- Calliope → Broad-tailed: 5
- Anna's → Ruby-throated: 5
- Ruby-throated → Black-chinned: 4
- Black-chinned → Ruby-throated: 4
- Ruby-throated → Broad-tailed: 3
- Costa's → Anna's: 3
- Calliope → Ruby-throated: 3

Acurácia por estágio (M: macho adulto, F: fêmea ou imaturo):

| Estágio | Acurácia | Amostras |
|---|---|---|
| M | 0.808 | 125 |
| F | 0.593 | 108 |
| Sem estágio | 0.722 | 36 |

Confiança média da previsão: 0.903 nos acertos e 0.702 nos erros. Aceitando apenas previsões acima de uma confiança mínima:

| Confiança mínima | Imagens aceitas | Acurácia |
|---|---|---|
| ≥ 0.5 | 93.3% | 0.741 |
| ≥ 0.7 | 74.7% | 0.816 |
| ≥ 0.9 | 57.2% | 0.890 |

## Como Executar
1. Instale as dependências:
```bash
pip install -r requirements.txt
```

2. Organize os dados em `data/videos/`

3. Organize os modelos em `weights/`

4. Rode o sistema:
```bash
# Parâmetros opcionais:
#   --name NOME         nome da pasta de saída em runs/pipeline/ (padrão: run_name do configs/inference.yaml)
#   --max-frames N      processa só os primeiros N quadros
#   --no-show           não abre a janela do vídeo
# Exemplo: python -m src.inference.video data/videos/nome_do_arquivo.mp4 --name hummingbird_pipeline_v1 --max-frames 150
python -m src.inference.video data/videos/nome_do_arquivo.mp4
```

## Referências
- GE, ZongYuan et al. Exploiting temporal information for DCNN-based fine-grained object classification. In: INTERNATIONAL CONFERENCE ON DIGITAL IMAGE COMPUTING: TECHNIQUES AND APPLICATIONS (DICTA), 2016. Proceedings [...]. 2016. DOI: https://doi.org/10.1109/DICTA.2016.7797039

- VAN HORN, Grant et al. Building a bird recognition app and large scale dataset with citizen scientists: the fine print in fine-grained dataset collection. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2015. Proceedings [...]. 2015. p. 595–604. 
cv-foundation.org

- WAH, Catherine; BRANSON, Steve; WELINDER, Peter; PERONA, Pietro; BELONGIE, Serge. The Caltech-UCSD Birds-200-2011 Dataset. Pasadena: California Institute of Technology, 2011. Technical Report CNS-TR-2011-001.