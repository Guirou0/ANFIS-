# ANFIS para Predição de Energia em Usina de Ciclo Combinado

Projeto clássico e didático de ANFIS (Adaptive Neuro-Fuzzy Inference System), modernizado para execução mais robusta e com pipeline reproduzível no dataset real **Combined Cycle Power Plant** (`Folds5x2_pp.xlsx`).

Este protótipo foi desenvolvido durante uma **iniciação científica** na área de **lógica fuzzy**, com foco em estudar e combinar duas ideias poderosas:

- a capacidade de aprendizado de **redes neurais**
- a interpretabilidade e modelagem linguística da **lógica fuzzy**

## Contexto acadêmico

O projeto nasceu como um estudo aplicado para investigar como sistemas inteligentes podem aprender padrões de dados reais mantendo, ao mesmo tempo, uma estrutura de regras compreensível. A ANFIS foi escolhida exatamente por unir:

- aprendizado orientado a dados (neural)
- representação por regras fuzzy (sistemas especialistas)

## O que é lógica fuzzy?

Na lógica clássica, uma afirmação é tipicamente binária: verdadeiro ou falso (0 ou 1). Na **lógica fuzzy**, um elemento pode pertencer parcialmente a um conjunto, com grau entre 0 e 1.

Exemplo intuitivo:

- Na lógica clássica: temperatura de 29°C é "quente" ou "não quente".
- Na lógica fuzzy: 29°C pode ser "quente" com grau 0.7 e "morno" com grau 0.3.

Isso é útil para modelar problemas do mundo real, onde as fronteiras entre categorias não são rígidas.

## O que é ANFIS?

**ANFIS (Adaptive Neuro-Fuzzy Inference System)** é um modelo híbrido que combina:

- **Sistema fuzzy**: usa funções de pertinência e regras do tipo "SE ... ENTÃO ..."
- **Rede neural**: ajusta automaticamente os parâmetros dessas funções/regras via treinamento

Neste projeto, a ANFIS é organizada em 5 camadas:

1. Fuzzificação
2. Produto das regras
3. Normalização
4. Consequentes (Takagi-Sugeno)
5. Defuzzificação

Em resumo, a ANFIS aprende com os dados como uma rede neural, mas preserva uma estrutura de raciocínio baseada em regras fuzzy, o que torna o modelo especialmente interessante para aplicações técnicas e educacionais.

## O que tem neste repositório

- Implementação encapsulada da ANFIS em Python.
- Notebooks históricos e versão de produção para estudo.
- Script standalone para teste real (sem depender de notebook).
- Exportação/importação de modelos treinados.
- Artefatos de prova da execução real (modelo + métricas + predições).

## Estrutura

```text
github/
  README.md
  requirements.txt
  .gitignore
  src/
    anfis_core.py
  scripts/
    test_powerplant_real.py
  notebooks/
    ANFIS_melhorado.ipynb
    ANFIS_producao.ipynb
  data/
    Folds5x2_pp.xlsx
  artifacts/
    anfis_real_test/
      anfis_model_state.pkl
      anfis_model_state.json
      run_metadata.json
      test_predictions.csv
```

## Requisitos

- Python 3.10+
- Pacotes em `requirements.txt`

Instalação sugerida:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Como rodar o teste real (script)

A partir da pasta `github/`:

```bash
python scripts/test_powerplant_real.py \
  --dataset data/Folds5x2_pp.xlsx \
  --output-dir artifacts/anfis_real_test \
  --seed 42
```

## Resultado de referência (execução já incluída)

Com seed 42:

- RMSE: 4.1501
- MAE: 3.3229
- MAPE: 0.73%
- R2: 0.9398

## Exportação e importação de rede treinada

No núcleo `src/anfis_core.py`, a classe `ANFIS` oferece:

- `export_model(path)` para salvar em `.pkl` ou `.json`
- `ANFIS.import_model(path)` para restaurar a rede

Exemplo rápido:

```python
from src.anfis_core import ANFIS

model = ANFIS.import_model("artifacts/anfis_real_test/anfis_model_state.pkl")
y_pred = model.predict([[0.0, 0.0, 0.0, 0.0]])
print(y_pred)
```

## Observações

- Este é um projeto antigo com valor histórico e educacional.
- A versão encapsulada foca reprodutibilidade e uso prático.
- Os notebooks permanecem para documentação e exploração visual.
