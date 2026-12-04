"""Executa todas as células no Python atual e salva as saídas após cada célula."""
from pathlib import Path
import os
import sys
import time

# Uma thread evita que tensores pequenos gastem mais tempo sincronizando núcleos.
# Não altera dados, arquitetura, épocas, lotes, taxa de aprendizado ou seeds.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def main():
    raiz = Path(__file__).resolve().parent
    caminho = raiz / 'ponderada.ipynb'
    nb = nbformat.read(caminho, as_version=4)
    for celula in nb.cells:
        if celula.cell_type == 'code':
            celula.outputs = []
            celula.execution_count = None
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    cliente = NotebookClient(nb, km=km, timeout=7200, resources={'metadata': {'path': str(raiz)}})
    with cliente.setup_kernel():
        for i, celula in enumerate(nb.cells):
            inicio = time.monotonic()
            print(f'Célula {i + 1}/{len(nb.cells)}: {celula.source.splitlines()[0][:90]}', flush=True)
            try:
                cliente.execute_cell(celula, i)
            finally:
                nbformat.write(nb, caminho)
            print(f'Concluída em {time.monotonic() - inicio:.1f}s', flush=True)
    print('Notebook executado e salvo com as saídas.', flush=True)


if __name__ == '__main__':
    main()
