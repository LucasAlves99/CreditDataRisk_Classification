# Classificação de Risco de Crédito - Inadimplência

[![NPM](https://img.shields.io/npm/l/react)](https://github.com/LucasAlves99/CreditDataRisk_Classification/blob/main/LICENSE) 

# Sobre o problema
Projeto de previsão de inadimplência , que tem como objetivo, reduzir o número de clientes que não pagam os empréstimos.

Essa Classificação se dá da seguinte forma. Baseado nos dados de clientes inadimplentes e adimplentes passados, o alogritmo consegue efetuar 
uma previsão de um próximo cliente, dizendo se ele pode ser um possível cliente inadimplente ou não.

## Detalhes do Projeto
O projeto está dividido em 7 partes:
### Parte 1: Entendimento dos dados

* Comecei renomeando as colunas para ter uma melhor interpretação ao decorrer do projeto.

* Bucando valores nulos, uniques de cada coluna e quais features eram categóricas e númericas , além da descrição dos dados.

### Parte 2: EDA

* Plot de gráficos de frequência das features categóricas e numéricas,correlação e a utilização do scatter plot para as features com maiores correlação.

* Plot com focos no target (identificando que a classe está desbalanceada, além de observar alguns comportamentos que são mais ocorrentes em clientes inadimplentes, como idade entre 20 e 25 anos e taxa de juro de 15% por exemplo)

### Parte 3: Pre-Processamento
* Tratamento dos nulos.
* Indentificação de outliers com o modelo já treinado do Pyod https://pyod.readthedocs.io/en/latest/
    * Análise univariada e bivariada para observar se ainda restavam outliers e excluí-los 
* Encoding 
    * One Hot Encoding para atributos categóricos ordinais (representam grandeza)   
    * Label Encoding para os atributos qualitativos nominais restantes
* Split estratificado dos dados (80% treino, 20% teste), feito **antes** de qualquer balanceamento
* Utilização do Smote para o balanceamento de classe, **somente no treino**
* Utilização do StandardScaler, ajustado no treino e apenas aplicado no teste
### Parte 4: Modelagem
* Majority Learning , modelo base 78%
* Feature Selection 
* Tunning dos parâmetros com , GridSearch/Cross Validation
* Testes de Hipótese
    * Shapiro Wilk Test para analisar se os resultados estão normalizados 
    * Teste Anova e Tukey para observar se os modelos são parecidos, nesse caso não são, então faz diferença a escolha do algoritmo
* Treinando os modelos com seus melhores parâmetros e Modelos com parâmetros default
* Avaliação corrigida (dezembro de 2026): pipeline com SMOTE dentro da validação cruzada e teste com a proporção real de inadimplentes (veja [Resultados](#resultados))

### Parte 5: Serialização
* Salvei dois modelos: uma Rede Neural com parâmetros default (a usada no app) e um XGBoost com tunning nos parâmetros. As métricas de cada um estão em [Resultados](#resultados)
* Salvando o DataFrame, encoders e scalers para ser utilizado posteriormente na interface gráfica streamlit

### Parte 6: Streamlit
* O web aplicativo streamlit possui 3 páginas
   * *Homepage* : Página de entrada 
   * *EDA* : Análise Rápida com vários tipos de plots
   * *Predict* : Previsão
### Parte 7: Deploy
* Deploy no render: https://la99creditriskclassification.onrender.com/

# Primeiros passos

## Pre-requisitos

- Instalar as bibliotecas

```
pip install -r requirements.txt
```

## Executar o Projeto

- Entrar na pasta do projeto pelo cmd

```
cd caminho_do_projeto
```

- Executar o programa

```
streamlit run Homepage.py
```
![image](https://user-images.githubusercontent.com/50807648/226122129-964dee2b-095c-4221-9c22-f25a47461839.png)

- Ou acesse : https://la99creditriskclassification.onrender.com/
# Construído com
* [Pandas](https://pandas.pydata.org/) - Manipulação de Dados
* [Scikit-learn](https://scikit-learn.org/stable/) - Modelagem
* [Seaborn](https://seaborn.pydata.org/index.html) - Visualização de Dados
* [Matplotlib](https://matplotlib.org/) - Visualização 
* [Plotlty](https://plotly.com/) - Visualização
* [Pickle](https://docs.python.org/3/library/pickle.html) - Serialização de Objetos (Salvar objetos para utiliza-los posteriormente)
* [Streamlit](https://streamlit.io/) - Interface Gráfica
* [Render](https://render.com/) - Deploy

# Telas do Projeto
* Homepage
![image](https://github.com/LucasAlves99/CreditDataRisk_Classification/assets/50807648/9bacc05b-730c-4e6c-830e-6b6fdc602fc3)
* EDA
![image](https://user-images.githubusercontent.com/50807648/230182936-02d59e74-f6e6-418e-994b-1e3a6570224f.png)
* Predict
![image](https://user-images.githubusercontent.com/50807648/230183185-f830b570-2603-4476-8781-2ad89d780dfa.png)

# Resultados

## Correção da avaliação (dezembro de 2026)
A primeira versão do projeto aplicava o SMOTE na base inteira **antes** de separar treino e teste. Com isso, registros sintéticos parecidos com os do treino caíam no teste, que ainda ficava com 50% de inadimplentes em vez dos 22% reais. As métricas daquela versão (até 95% de acurácia e F1) estavam **infladas**.

O notebook foi corrigido: a separação agora vem antes do SMOTE, o scaler é ajustado só no treino, e a seção **"Avaliação corrigida"** refaz a comparação com um `Pipeline` do imbalanced-learn (SMOTE aplicado só nos dados de treino de cada ajuste) e métricas adequadas para classes desbalanceadas.

## Desempenho no teste (6.515 clientes, 21,8% inadimplentes)

| Modelo | ROC-AUC | PR-AUC | Recall inadimplentes | Precisão inadimplentes | F1 | Acurácia |
|---|---|---|---|---|---|---|
| **XGBoost** | **0,936** | **0,880** | 72,7% | 89,1% | 0,800 | 92,1% |
| LightGBM | 0,934 | 0,879 | 71,6% | 91,3% | 0,802 | 92,3% |
| Random Forest | 0,924 | 0,864 | 73,1% | 84,3% | 0,783 | 91,2% |
| Rede Neural (modelo do app) | 0,909 | 0,845 | 76,4% | 70,4% | 0,733 | 87,8% |
| Regressão Logística | 0,839 | 0,647 | 76,0% | 51,5% | 0,614 | 79,1% |
| Baseline (sempre "adimplente") | 0,500 | 0,218 | 0% | – | 0 | 78,2% |

Na validação cruzada (5 dobras, só no treino), o XGBoost também ficou em primeiro, com ROC-AUC de 0,938 ± 0,004.

**Como ler:** o baseline já acerta 78% sem encontrar nenhum inadimplente, então acurácia sozinha não serve aqui. O recall mostra quantos maus pagadores o modelo encontra; a precisão, quantos dos recusados eram de fato maus pagadores. No teste, o XGBoost identificou 1.033 dos 1.421 inadimplentes e recusou por engano 127 de 5.094 bons pagadores.

# Modelo Aplicado
Na versão original, o classificador XGB overfittou. Após alguns testes com dados fictícios de pessoas que possuem uma idade acima de pessoas inadimplentes(inadimplentes , segundo a base, em sua maioria, possuem de 20 a 25 anos),uma renda anual de 500.000 por ano, 5 anos de trabalho e ainda assim pedindo 2000 de empréstimo e tendo-o negado.  Acabei por utilizar redes neurais sem parâmetros, que acertaram a previsão de pessoas com o perfil parecido com o descrito acima. Na avaliação corrigida, essa rede neural tem ROC-AUC de 0,91 e encontra 76% dos inadimplentes, com 70% de precisão. O XGBoost fica à frente em ROC-AUC (0,94) e precisão (89%), então é o candidato natural para uma próxima versão do app, desde que passe pelos mesmos testes com perfis fictícios.

# Conclusão
O foco desse projeto era implementar um projeto completo , end-to-end do início ao deploy, utilizando todo conhecimento já adquirido mas com um foco maior na parte de modelagem. 

# O que eu aprendi com esse Projeto
* Interface Streamlit
   * Multipages  
* Deploy
* O que fazer em casos de Overfitting (Diminuir o Bias)
* Vazamento de dados: balanceamento (SMOTE) e escalonamento precisam ser ajustados só no treino. Aplicados antes do split, eles contaminam o teste e inflam as métricas
* Em classes desbalanceadas, acurácia engana: ROC-AUC, PR-AUC, recall e precisão da classe minoritária contam a história real







