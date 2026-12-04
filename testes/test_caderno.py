"""Verifica a distinção entre consulta final e M pedida no caderno."""
import numpy as np
import torch
from torch import nn

from experimentos_caderno import medir_atencao, mascara_sem_repeticao


class MapasConhecidos(nn.Module):
    def forward(self, x, devolver_atencao=False):
        # O M está na posição 3, o alvo na 1 e o token final na 4.
        a = torch.zeros(len(x), 2, 5, 5)
        variacao = 0.1 * torch.arange(len(x))
        a[:, 0, -1, 1], a[:, 1, -1, 1] = 0.6 + variacao, 0.7 + variacao
        a[:, 0, 3, 1], a[:, 1, 3, 1] = 0.1 + variacao, 0.2 + variacao
        return torch.zeros(len(x), 2), [a, a * 0.5]


def test_atencao_final_e_m_sao_pares_distintos():
    r = medir_atencao(MapasConhecidos(), np.zeros((3, 5), dtype=int), np.full(3, 3), 2)
    np.testing.assert_allclose(r['leitura_para_alvo'][1], [0.35, 0.4])
    np.testing.assert_allclose(r['m_para_alvo'][0], [0.2, 0.3])


def test_exclui_sequencias_identicas_nao_so_posicoes():
    treino = np.array([[0, 2, 1], [1, 2, 0]])
    teste = np.array([[1, 2, 0], [0, 1, 2], [0, 2, 1]])
    assert mascara_sem_repeticao(treino, teste).tolist() == [False, True, False]
