# Transformer do zero para o abM

**Nome:** Enzo Araujo de Rezende

**Matrícula:** A2025.1A.0244

**Variante:** gap 6, quatro letras (`a`, `b`, `c`, `d`), semente dos dados 509638.

A resposta do abM é o símbolo que está `gap` posições antes do `M`.
O projeto implementa codificação posicional senoidal, atenção com múltiplas
cabeças, encoder com pré-normalização, regra da maioria e teste de troca.
A atenção usa projeções Q/K/V, produtos de matrizes e softmax.

## Instalação e testes

Python 3.11 e CPU:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest testes -q
```

O comando de avaliação é `python -m pytest testes -q`.
Os testes originais e `abm.py` foram preservados. As alterações em `modelo.py`
e `analise.py` ficam nos cinco trechos TODO. Os dois testes adicionais verificam
os pares distintos de atenção e a exclusão de sequências repetidas.

## Executar os experimentos

Abra `ponderada.ipynb` e execute todas as células em ordem. Também é possível
executá-lo pelo terminal, salvando as saídas após cada célula:

```powershell
python executar_notebook.py
```

O script usa uma thread de CPU para reduzir a sincronização dos tensores pequenos.
Dados, épocas, taxa de aprendizado, tamanho dos lotes, arquiteturas e seeds do
starter são mantidos. A execução completa inclui experimentos adicionais e leva
mais tempo que o notebook original. `resultados.json` é gravado pela última célula,
na mesma execução do notebook.

## Diferença entre os protocolos de atenção

O ZIP fornecido classifica no **M** e faz uma rodada por condição; o caderno
HTML fornecido pede **token final de leitura**, três seeds, teste sem repetição
e entrada escalar. A seção 9 do notebook complementa o starter usando
`experimentos_caderno.py`. As chaves originais do JSON mantêm o protocolo do ZIP;
a chave `caderno` conserva os experimentos complementares. O PDF atual, enviado
pelo aluno, segue as chaves indicadas nos próprios quadros do documento.
Os números pré-impressos e as contas à mão do HTML são exemplos da aula;
os quadros “No seu notebook” registram esta variante. O ambiente usado está
descrito em `ambiente-execucao.json`.

No complemento:

- As seeds de inicialização e treinamento são literalmente **0, 1 e 2**.
- A sequência mantém seus 16 ou 40 símbolos e recebe um token final `R`, id `k + 1`.
- O Transformer classifica o vetor final de `R`; a RNN recebe a mesma entrada e lê o último passo.
- Os conjuntos vêm de `abm.conjuntos(matricula)`. O teste sem repetição exclui somente sequências idênticas ao treino.
- Os hiperparâmetros continuam sendo os do dicionário `HP` original.
- Mapas e trocas usam os exemplos do teste sem repetição e o modelo da seed 0.
- A entrada escalar transforma o ID em `ID + 1`: `a=1`, `b=2`, `c=3`, `d=4`, `M=5`, `R=6`.

No **protocolo complementar com token final**, a atenção leitura → alvo usa,
para cada cabeça:

```python
# seed 0; camada 2 (índice 1); consulta no token final; chave na letra-alvo
mapas[1][indices_dos_exemplos, :, -1, posicao_m - gap].mean(dim=0)
```

**M → letra-alvo na camada 1** é outra medida:

```python
mapas[0][indices_dos_exemplos, :, posicao_m, posicao_m - gap].mean(dim=0)
```

No complemento, a condição curta tem 17 posições com `R`, e o peso uniforme é
`1/17`. No starter, são 16 posições, o peso uniforme é `1/16`, e a chave original
`atencao_no_alvo` registra M → alvo nas duas camadas.
No JSON, essas matrizes ficam em `caderno.atencao_seed0.leitura_para_alvo`
e `caderno.atencao_seed0.m_para_alvo`, respectivamente. As matrizes usam índices
de camada a partir de zero. As legendas dos gráficos complementares usam camadas 1 e 2.

`muda_alvo` mede a fração de previsões que mudam; `segue_troca` mede a fração
que responde exatamente o novo símbolo-alvo. São métricas diferentes.
Na comparação longa, as metades perto/longe têm mil exemplos cada, ordenados
pela distância do alvo ao fim; empates são resolvidos pelo índice do exemplo.

Os checkpoints locais em `.cache-experimentos/` permitem retomar o complemento.
Sua assinatura inclui código, variante, hiperparâmetros e versão do PyTorch.
Eles não fazem parte da entrega nem substituem as saídas salvas no notebook.

## Caderno

`caderno.pdf` é a versão preenchida e enviada por Enzo, recebida como
`Transformer no abM - Enzo Araujo de Rezende.pdf`. Ela substitui o PDF assistido
anterior e foi copiada integralmente, preservando o conteúdo e a diagramação.

`caderno.html`, `caderno-respostas.json` e `preencher_caderno.py` pertencem à
versão assistida anterior, mantida como referência; não são a origem do PDF
atual. O HTML original permanece em `referencias/caderno-original.html`, e uma
cópia vazia está em `caderno-em-branco.html`.

## Arquivos da entrega

- `modelo.py` e `analise.py`: implementação.
- `ponderada.ipynb`: experimentos com saídas, tabelas e gráficos.
- `resultados.json`: números da execução completa.
- `caderno.pdf`: versão preenchida e enviada pelo aluno.
- `testes/`, `abm.py` e `requirements.txt`: execução e verificação.

Resultados podem variar em outra máquina ou versão do PyTorch. O notebook e o
JSON entregues correspondem à mesma execução; os números do caderno são extraídos
desse JSON. As comparações se limitam à variante e às configurações avaliadas.
