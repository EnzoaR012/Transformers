"""Complementos exigidos pelo HTML, sem alterar o modelo e o treino do starter.

O ZIP original classifica no M. Aqui acrescentamos um token de leitura ao fim
e classificamos nesse token, nas seeds literais 0, 1 e 2.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

import abm
from analise import posicao_de_controle, regra_da_maioria
from modelo import TransformerAbM


def adicionar_leitura(X, k):
    X = np.asarray(X)
    return np.concatenate([X, np.full((len(X), 1), k + 1, dtype=X.dtype)], axis=1)


class TransformerLeitura(TransformerAbM):
    """Mesmos blocos do starter, com leitura final e entrada opcional escalar."""

    def __init__(self, k, hp, escala=1.0, escalar=False):
        super().__init__(k + 2, k, k, d_modelo=hp['d_modelo'],
                         n_cabecas=hp['n_cabecas'], n_camadas=hp['n_camadas'],
                         d_ff=hp['d_ff'], escala_posicao=escala)
        self.escalar = escalar
        if escalar:
            self.embedding = nn.Linear(1, hp['d_modelo'])

    def forward(self, x, devolver_atencao=False):
        entrada = (x.float() + 1).unsqueeze(-1) if self.escalar else x
        h = self.embedding(entrada) + self.escala_posicao * self.pe[:x.shape[1]]
        mapas = []
        for bloco in self.blocos:
            h, pesos = bloco(h)
            mapas.append(pesos)
        logits = self.saida(self.norm(h)[:, -1])
        return (logits, mapas) if devolver_atencao else logits


def mascara_sem_repeticao(X_treino, X_teste):
    vistas = {tuple(linha) for linha in np.asarray(X_treino)}
    return np.array([tuple(linha) not in vistas for linha in np.asarray(X_teste)])


@torch.no_grad()
def medir_atencao(modelo, X, p, gap):
    """Médias separadas por camada/cabeça; consulta final nunca é a linha do M."""
    somas = None
    for inicio in range(0, len(X), 256):
        lote = torch.as_tensor(X[inicio:inicio + 256], dtype=torch.long)
        pos_m = torch.as_tensor(p[inicio:inicio + 256], dtype=torch.long)
        linhas = torch.arange(len(lote))
        _, mapas = modelo(lote, devolver_atencao=True)
        valores = torch.stack([
            torch.stack([
                a[linhas, :, -1, pos_m - gap].sum(0),
                a[linhas, :, pos_m, pos_m - gap].sum(0),
                a[linhas, :, -1, pos_m].sum(0),
            ]) for a in mapas
        ]).numpy()
        somas = valores if somas is None else somas + valores
    medias = somas / len(X)
    nomes = ('leitura_para_alvo', 'm_para_alvo', 'leitura_para_m')
    return {nome: medias[:, i, :].round(6).tolist() for i, nome in enumerate(nomes)}


def executar(D, hp, cache_dir='.cache-experimentos'):
    k, gap = D['variante']['k'], D['variante']['gap']
    X, y, _ = D['treino']
    Xt, yt, pt = D['teste']
    Xl, yl, _ = D['treino_longo']
    Xlt, ylt, plt = D['teste_longo']
    sel = mascara_sem_repeticao(X, Xt)
    if not sel.any():
        raise ValueError('Não há exemplos inéditos para o teste sem repetição.')
    cache = Path(cache_dir)
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for arquivo in ('abm.py', 'modelo.py', 'analise.py', 'experimentos_caderno.py'):
        digest.update(Path(arquivo).read_bytes())
    digest.update(repr((D['variante'], hp, torch.__version__)).encode())
    assinatura = digest.hexdigest()[:16]

    def treina(nome, seed, Xtr, ytr):
        torch.manual_seed(seed)
        if nome.startswith('rnn'):
            modelo = abm.RNNAbM(k + 2, k, d_embedding=hp['d_modelo'],
                                d_oculto=hp['rnn_d_oculto'], tipo='rnn')
        else:
            escala = 0.0 if nome == 'sem_posicao' else 0.1 if nome == 'escala_01' else 1.0
            modelo = TransformerLeitura(k, hp, escala, escalar=nome == 'escalar')
        arquivo = cache / f'{assinatura}_{nome}_s{seed}.pt'
        if arquivo.exists():
            modelo.load_state_dict(torch.load(arquivo, weights_only=True))
            print(f'{nome}, seed {seed}: checkpoint recuperado', flush=True)
        else:
            print(f'{nome}, seed {seed}: treinando...', flush=True)
            abm.treinar(modelo, adicionar_leitura(Xtr, k), ytr, epocas=hp['epocas'],
                        lr=hp['lr'], tamanho_lote=hp['tamanho_lote'], semente=seed)
            torch.save(modelo.state_dict(), arquivo)
        return modelo.eval()

    def avaliar(modelo, Xte, yte, selecao=None):
        pred = abm.prever(modelo, adicionar_leitura(Xte, k))
        r = {'acc': abm.acuracia(pred, yte)}
        if selecao is not None:
            r['acc_sem_repeticao'] = abm.acuracia(pred[selecao], yte[selecao])
        return r, pred

    r = {
        'protocolo': {
            'leitura': 'token adicional no final; id = k + 1', 'seeds': [0, 1, 2],
            'comprimento_sem_leitura': X.shape[1], 'posicoes_com_leitura': X.shape[1] + 1,
            'n_teste': len(Xt), 'n_sem_repeticao': int(sel.sum()),
            'fracao_no_treino': float(1 - sel.mean()),
            'atencao': 'seed literal 0; média no teste sem repetição; camadas/cabeças numeradas a partir de 1',
            'hiperparametros': hp, 'assinatura': assinatura,
        },
        'maioria_acc': abm.acuracia(regra_da_maioria(Xt, k), yt),
        'transformer': [], 'rnn': [], 'sem_posicao': [], 'escala_01': [],
        'escalar': [], 'transformer_longo': [], 'rnn_longo': [],
    }
    for seed in (0, 1, 2):
        for nome in ('transformer', 'rnn', 'sem_posicao', 'escala_01', 'escalar',
                     'transformer_longo', 'rnn_longo'):
            longo = nome.endswith('_longo')
            modelo = treina(nome, seed, Xl if longo else X, yl if longo else y)
            metricas, pred = avaliar(modelo, Xlt if longo else Xt, ylt if longo else yt,
                                     None if longo else sel)
            metricas.update(seed=seed, params=abm.contar_parametros(modelo))
            if nome == 'sem_posicao':
                metricas['concordancia_maioria'] = float(np.mean(pred == regra_da_maioria(Xt, k)))
            r[nome].append(metricas)
            print(f'{nome}, seed {seed}: {metricas}', flush=True)
            if nome == 'transformer' and seed == 0:
                Xnovo, pnovo = Xt[sel], pt[sel]
                r['atencao_seed0'] = medir_atencao(modelo, adicionar_leitura(Xnovo, k), pnovo, gap)
                linhas = np.arange(len(Xnovo))
                alvo, controle = pnovo - gap, posicao_de_controle(pnovo, gap)
                Xa, Xc = Xnovo.copy(), Xnovo.copy()
                Xa[linhas, alvo] = (Xa[linhas, alvo] + 1) % k
                Xc[linhas, controle] = (Xc[linhas, controle] + 1) % k
                pa = abm.prever(modelo, adicionar_leitura(Xa, k))
                pc = abm.prever(modelo, adicionar_leitura(Xc, k))
                r['troca_seed0'] = {
                    'muda_alvo': float(np.mean(pa != pred[sel])),
                    'segue_troca': float(np.mean(pa == Xa[linhas, alvo])),
                    'muda_controle': float(np.mean(pc != pred[sel])),
                }
                exemplo = adicionar_leitura(Xnovo[:1], k)
                with torch.no_grad():
                    _, mapas = modelo(torch.as_tensor(exemplo, dtype=torch.long), True)
                r['mapa_exemplo_seed0'] = {
                    'sequencia': abm.para_texto(Xnovo[0], k) + 'R',
                    'posicao_m': int(pnovo[0]), 'posicao_alvo': int(pnovo[0] - gap),
                    'mapas': [m[0].tolist() for m in mapas],
                }
            if nome == 'rnn_longo' and seed == 0:
                distancia = abm.distancia_ao_fim(plt, gap, Xlt.shape[1])
                ordem = np.argsort(distancia, kind='stable')
                perto, longe = np.array_split(ordem, 2)
                r['distancia_rnn_seed0'] = {
                    'criterio': 'duas metades de 1000 exemplos ordenados pela distância do alvo ao fim; empates por índice',
                    'perto_acc': abm.acuracia(pred[perto], ylt[perto]),
                    'longe_acc': abm.acuracia(pred[longe], ylt[longe]),
                    'limite_perto': int(distancia[perto].max()),
                    'limite_longe': int(distancia[longe].min()),
                }
    Xv, yv, _ = D['treino_vistas']
    modelo = treina('posicoes_vistas', 0, Xv, yv)
    r['posicoes'] = {
        nome: avaliar(modelo, D[chave][0], D[chave][1])[0]['acc']
        for nome, chave in [('vistas', 'teste_vistas'), ('novas', 'teste_nao_vistas')]
    }
    r['sem_posicao_media'] = float(np.mean([m['acc'] for m in r['sem_posicao']]))
    return r
