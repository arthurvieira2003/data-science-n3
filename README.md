# Projeto de Predição de Desempenho em Matemática

## Visão Geral

Este projeto tem como objetivo consolidar o aprendizado aplicando o ciclo completo de um projeto de dados, desde a concepção do problema até a entrega de um modelo funcional. O foco está na construção de um modelo preditivo de regressão para prever o desempenho de alunos em matemática com base em características pessoais, familiares e educacionais.

---

## Estrutura do Projeto

```
data-science-n3/
│
├── README.md                          # Este arquivo - documentação completa do projeto
├── requirements.txt                   # Dependências do projeto
├── modelo_final.pkl                   # Modelo treinado salvo
│
├── data/
│   └── dataset_alunos_matematica.csv  # Dataset utilizado
│
├── notebooks/
│   ├── 01_analise_exploratoria.ipynb  # Análise exploratória de dados (EDA)
│   └── 02_modelagem.ipynb             # Treinamento e avaliação de modelos
│
└── scripts/
    ├── deploy.py                      # Script para carregar e usar o modelo
    ├── scaler.pkl                     # Scaler salvo (gerado após treinamento)
    └── feature_names.pkl              # Nomes das features (gerado após treinamento)
```

---

## Como Executar o Projeto

### Pré-requisitos

- Python 3.8 ou superior
- pip (gerenciador de pacotes Python)

### Instalação

1. Clone o repositório ou navegue até a pasta do projeto:
```bash
cd data-science-n3
```

2. Instale as dependências:
```bash
pip3 install -r requirements.txt
```

3. Execute os notebooks na ordem:
   - Primeiro: `notebooks/01_analise_exploratoria.ipynb`
   - Depois: `notebooks/02_modelagem.ipynb`

4. Para testar o deploy do modelo:
```bash
python3 scripts/deploy.py
```

---

## Parte 1: A Fundação do Projeto - O Problema de Negócio

### 1.1. Domínio do Problema

Nosso projeto se insere no contexto educacional, especificamente no ensino de matemática. A educação é uma área fundamental para o desenvolvimento social e econômico, e o desempenho dos alunos em disciplinas como matemática tem impacto direto em suas oportunidades futuras.

O problema de predizer o desempenho de alunos em matemática é relevante por várias razões:

- **Identificação de alunos em risco**: Permite identificar precocemente alunos que podem ter dificuldades, possibilitando intervenções direcionadas.
- **Otimização de recursos educacionais**: Ajuda escolas e educadores a alocar recursos de forma mais eficiente, direcionando apoio onde é mais necessário.
- **Personalização do ensino**: Facilita a criação de estratégias de ensino personalizadas baseadas nas características dos alunos.
- **Políticas públicas**: Fornece insights para a formulação de políticas educacionais baseadas em evidências.

### 1.2. Pergunta de Negócio

A pergunta central que buscamos responder foi:

**"Quais características de um aluno (horas de estudo, nível educacional dos pais, gênero, idade, frequência às aulas, apoio familiar e recursos educacionais) têm o maior impacto em sua pontuação em matemática, e como podemos prever essa pontuação com base nessas características?"**

Esta pergunta guiou toda a nossa análise, desde a exploração dos dados até a construção e avaliação dos modelos preditivos.

### 1.3. Objetivo do Modelo

O objetivo foi construir um modelo de regressão capaz de estimar a pontuação em matemática de um aluno com base em suas características pessoais, familiares e educacionais. O modelo fornece uma ferramenta de apoio para:

- **Educadores**: Identificar alunos que podem precisar de apoio adicional
- **Gestores escolares**: Planejar intervenções e alocar recursos
- **Pesquisadores**: Entender melhor os fatores que influenciam o desempenho acadêmico

---

## Parte 2: A Jornada dos Dados - Pipeline e Arquitetura

### 2.1. Origem e Repositório de Dados

#### Fonte Original dos Dados

O dataset utilizado neste projeto foi obtido de uma fonte educacional e contém informações sobre alunos e suas características relacionadas ao desempenho em matemática. O dataset inclui variáveis como:

- **Variáveis numéricas**: horas de estudo, idade, frequência às aulas, pontuação em matemática
- **Variáveis categóricas**: nível educacional dos pais, gênero, apoio familiar, recursos educacionais

#### Arquitetura de Armazenamento

Para este projeto, adotamos uma arquitetura simplificada mas eficiente:

- **Data Lake (Dados Brutos)**: O dataset original (`dataset_alunos_matematica.csv`) é armazenado na pasta `/data`, representando os dados brutos sem processamento.
- **Data Warehouse (Dados Processados)**: Os dados processados e transformados são gerados durante a execução dos notebooks e mantidos em memória durante o processo de modelagem.

**Justificativa da Arquitetura**: 

Para um projeto acadêmico de médio porte, esta arquitetura é adequada porque:
- É simples e direta, facilitando a manutenção e compreensão
- Permite rastreabilidade: os dados originais permanecem intactos
- É escalável: pode ser facilmente expandida para um ambiente de produção com Data Lakehouse (combinando características de Data Lake e Data Warehouse)

### 2.2. Pipeline de Dados

O pipeline de dados segue as seguintes etapas:

#### 2.2.1. Ingestão

Os dados foram coletados e armazenados inicialmente no formato CSV na pasta `/data`. A ingestão é realizada diretamente nos notebooks usando a biblioteca pandas:

```python
df = pd.read_csv('../data/dataset_alunos_matematica.csv')
```

#### 2.2.2. Limpeza e Transformação (ETL/ELT)

As principais etapas de limpeza e preparação realizadas foram:

1. **Verificação de valores ausentes**: Verificamos se existem valores nulos no dataset
2. **Verificação de duplicatas**: Identificamos e removemos registros duplicados, se houver
3. **Análise de tipos de dados**: Verificamos se os tipos de dados estão corretos
4. **Tratamento de variáveis categóricas**: Aplicamos One-Hot Encoding para converter variáveis categóricas em numéricas

**Justificativa**: Essas etapas são essenciais para garantir a qualidade dos dados e prepará-los adequadamente para os algoritmos de machine learning, que requerem dados numéricos.

#### 2.2.3. Análise Exploratória (EDA)

A EDA foi realizada no notebook `01_analise_exploratoria.ipynb` e incluiu:

- **Estatísticas descritivas**: Média, mediana, desvio padrão, quartis
- **Visualizações**: Histogramas, gráficos de dispersão, boxplots, matriz de correlação
- **Análise de distribuições**: Verificação da distribuição da variável target
- **Análise de correlações**: Identificação de relações entre variáveis

**Como a EDA ajudou**:
- Identificamos que `horas_estudo` e `frequencia_aulas` têm correlação positiva com a pontuação
- Observamos que o nível educacional dos pais influencia o desempenho
- Confirmamos que todas as variáveis são relevantes para o modelo

#### 2.2.4. Preparação para Modelagem

A etapa final de preparação incluiu:

1. **Separação de features e target**:
   - Features (X): todas as variáveis exceto `pontuacao_matematica`
   - Target (y): `pontuacao_matematica`

2. **One-Hot Encoding**: Transformação de variáveis categóricas em variáveis binárias usando `pd.get_dummies()`:
   - `nivel_educacao_pais`: Fundamental, Médio, Superior
   - `genero`: F, M
   - `apoio_familiar`: Alto, Médio, Baixo
   - `recursos_educacionais`: Alto, Médio, Baixo

3. **Normalização**: Aplicação de `StandardScaler` para normalizar as features (importante para modelos como Ridge Regression)

4. **Divisão treino/teste**: Separação dos dados em 80% para treino e 20% para teste, usando `train_test_split` com `random_state=42` para reprodutibilidade

---

## Parte 3: O Coração do Projeto - Modelagem e Avaliação Comparativa

### 3.1. Treinamento de Três Modelos

Foram treinados três algoritmos diferentes de regressão:

1. **Regressão Linear**: Modelo linear simples que assume uma relação linear entre as features e a variável target. É um modelo interpretável e serve como baseline.

2. **Ridge Regression**: Regressão linear com regularização L2. A regularização ajuda a prevenir overfitting, especialmente quando há muitas features ou correlação entre elas.

3. **Árvore de Decisão para Regressão**: Modelo não-linear baseado em árvores de decisão. Pode capturar relações não-lineares e interações complexas entre features. Utilizamos `max_depth=10` para controlar a complexidade.

**Justificativa da escolha**: Esses três modelos representam diferentes abordagens (linear simples, linear regularizado e não-linear), permitindo uma comparação abrangente.

### 3.2. Avaliação com Três Métricas

Foram utilizadas três métricas de desempenho para avaliar os modelos:

#### RMSE (Root Mean Squared Error)
- **O que mede**: Raiz quadrada da média dos erros ao quadrado
- **Por que é relevante**: Penaliza mais erros grandes, o que é importante quando queremos evitar previsões muito distantes da realidade. Está na mesma unidade da variável target (pontos), facilitando a interpretação.
- **Interpretação**: Quanto menor, melhor. Representa o erro médio em pontos.

#### MAE (Mean Absolute Error)
- **O que mede**: Média dos erros absolutos
- **Por que é relevante**: É mais robusto a outliers que o RMSE e mais interpretável. Representa o erro médio esperado em pontos.
- **Interpretação**: Quanto menor, melhor. É mais fácil de entender: "em média, o modelo erra X pontos".

#### R² (R-squared / Coeficiente de Determinação)
- **O que mede**: Proporção da variância da variável dependente que é explicada pelo modelo
- **Por que é relevante**: Fornece uma medida geral da qualidade do modelo, independente da escala dos dados. Um R² de 0.8 significa que o modelo explica 80% da variância.
- **Interpretação**: Varia de 0 a 1 (ou pode ser negativo para modelos muito ruins). Quanto maior, melhor. R² = 1 significa que o modelo explica 100% da variância.

### 3.3. Análise Comparativa dos Resultados

Os resultados dos três modelos são apresentados na tabela abaixo (valores serão preenchidos após execução do notebook):

| Modelo | RMSE | MAE | R² |
|--------|------|-----|-----|
| Regressão Linear | - | - | - |
| Ridge Regression | - | - | - |
| Árvore de Decisão | - | - | - |

**Análise dos Resultados**:

Após a execução do notebook `02_modelagem.ipynb`, os resultados mostrarão:

- **Melhor RMSE**: Indica qual modelo tem menor erro quadrático médio
- **Melhor MAE**: Indica qual modelo tem menor erro absoluto médio
- **Melhor R²**: Indica qual modelo explica melhor a variância dos dados

**Modelo Escolhido**: O modelo com melhor R² será escolhido como modelo final, pois o R² é uma métrica abrangente que avalia a capacidade geral do modelo de explicar a variância dos dados.

**Justificativa da Escolha**: O R² foi escolhido como critério principal porque:
- É uma métrica normalizada (não depende da escala)
- Fornece uma visão geral da qualidade do modelo
- É amplamente aceito na comunidade científica

---

## Parte 4: Tornando o Modelo Útil - Deploy

### 4.1. Salvando o Modelo Treinado

Após escolher o melhor modelo na Parte 3, o modelo é salvo usando a biblioteca `joblib`:

```python
import joblib

# Salvar o modelo
joblib.dump(modelo_final, '../modelo_final.pkl')

# Salvar o scaler (necessário para normalizar novos dados)
joblib.dump(scaler, '../scripts/scaler.pkl')

# Salvar os nomes das features (necessário para garantir ordem correta)
joblib.dump(X_train.columns.tolist(), '../scripts/feature_names.pkl')
```

O modelo salvo está disponível no arquivo `modelo_final.pkl` na raiz do projeto.

### 4.2. Carregando e Utilizando o Modelo

O script `scripts/deploy.py` demonstra como carregar e utilizar o modelo salvo. Ele inclui:

1. **Carregamento do modelo e pré-processadores**:
```python
modelo = joblib.load('modelo_final.pkl')
scaler = joblib.load('scripts/scaler.pkl')
feature_names = joblib.load('scripts/feature_names.pkl')
```

2. **Exemplo de uso com novos dados**:
```python
novo_aluno = {
    'horas_estudo': 5.5,
    'nivel_educacao_pais': 'Superior',
    'genero': 'F',
    'idade': 17,
    'frequencia_aulas': 96,
    'apoio_familiar': 'Alto',
    'recursos_educacionais': 'Alto'
}

predicao = fazer_predicao(modelo, scaler, novo_aluno, feature_names)
print(f"Pontuação prevista: {predicao:.2f} pontos")
```

3. **Interpretação do resultado**: O script apresenta a predição e explica o que ela significa no contexto do problema.

**Para executar o deploy**:
```bash
python3 scripts/deploy.py
```

O script demonstrará o uso do modelo com exemplos de novos alunos, mostrando como o modelo pode ser utilizado na prática para fazer previsões sobre alunos que nunca foram vistos durante o treinamento.

---

## Conclusão

Este projeto demonstra o ciclo completo de um projeto de ciência de dados, desde a definição do problema até a entrega de um modelo funcional. O modelo desenvolvido pode ser utilizado por educadores e gestores escolares para identificar alunos que podem precisar de apoio adicional e para entender melhor os fatores que influenciam o desempenho em matemática.

---

## Autores

- Arthur Henrique Tscha Vieira
- Rafael Rodrigues Ferreira de Andrade

---

## Referências

- Scikit-learn Documentation: https://scikit-learn.org/
- Pandas Documentation: https://pandas.pydata.org/
- NumPy Documentation: https://numpy.org/
