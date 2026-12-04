"""Preenche uma cópia editável do HTML com os resultados e exporta o PDF.

O preenchimento automático é identificado. Não simulamos digitação nem
preenchemos a declaração original de ausência de IA como se fosse verdadeira.
"""
from pathlib import Path
import json
import os

from playwright.sync_api import sync_playwright
from pypdf import PdfReader

RAIZ = Path(__file__).resolve().parent
NOME = 'Enzo Araujo de Rezende'


def fmt(x, casas=4):
    return f'{x:.{casas}f}'.replace('.', ',')


def respostas(r):
    c = r['caderno']
    v = r['variante']
    a = c['atencao_seed0']
    ids = {
        'nb-gap': str(v['gap']), 'nb-L': str(c['protocolo']['comprimento_sem_leitura']),
        'nb-sempos': fmt(c['sem_posicao_media']), 'nb-maioria': fmt(c['maioria_acc']),
        'nb-no-treino': fmt(c['protocolo']['fracao_no_treino']),
        'nb-acc-teste': fmt(c['transformer'][0]['acc']),
        'nb-acc-semrep': fmt(c['transformer'][0]['acc_sem_repeticao']),
        'nb-M-visto': fmt(c['posicoes']['vistas']), 'nb-M-novo': fmt(c['posicoes']['novas']),
        'nb-leit-1': fmt(a['leitura_para_alvo'][1][0]),
        'nb-leit-2': fmt(a['leitura_para_alvo'][1][1]),
        'nb-uniforme': fmt(1 / c['protocolo']['posicoes_com_leitura']),
        'nb-troca-alvo': fmt(c['troca_seed0']['muda_alvo']),
        'nb-troca-outra': fmt(c['troca_seed0']['muda_controle']),
        'nb-par-rnn': str(c['rnn'][0]['params']),
        'nb-par-tf': str(c['transformer'][0]['params']),
        'nb-d-perto': fmt(c['distancia_rnn_seed0']['perto_acc']),
        'nb-d-longe': fmt(c['distancia_rnn_seed0']['longe_acc']),
    }
    for i in range(3):
        for prefixo, condicao, metrica in [
            ('nb-esc', 'escala_01', 'acc'), ('nb-rnn', 'rnn', 'acc_sem_repeticao'),
            ('nb-tf', 'transformer', 'acc_sem_repeticao'),
            ('nb-d-rnn', 'rnn_longo', 'acc'), ('nb-d-tf', 'transformer_longo', 'acc'),
            ('nb-escalar', 'escalar', 'acc'),
        ]:
            ids[f'{prefixo}-{i}'] = fmt(c[condicao][i][metrica])
    curtos = {
        'p1': ['6', 'a', '3', '4', '6', 'b', '3', '4', 'indistinguíveis', '1',
               'b', '3', '4', 'b', 'sim', 'a', '5', '2', 'a', 'sim',
               'a', '3', '4', 'b', 'não', 'a', 'a', 'a', 'b', '3'],
        'p2': ['sim', 'não', 'sim', 'não', 'sim', 'não',
               'b', 'b', 'a', 'a', 'a', 'b', '3', '1 e 2', '3', 'nunca'],
        'p3': ['1', '20,1', '1', '2,7', '1', '1', '27,8',
               '+1', '+1', '+1', '0', '−1', '0',
               '+1', '+20,1', '+1', '0', '−1', '0', '22,1',
               fmt(20.1 / 27.8), fmt(22.1 / 27.8), 'b',
               '−18,1', fmt(-18.1 / 27.8), 'a', '20,1', fmt(20.1 / 27.8), 'b'],
        'p4': ['0,27', 'não', '0,24', 'não', 'letras → M', 'leitura → letra pedida'],
        'p5': ['64,13%', '46%', '99,8%', '1 de 6', '93,33%', '80%', '100%', '2 de 3',
               '8', '64', '8', '9', '89', '134', 'não'],
        'p6': ['(3, 3)', '(4, 5)', '3', '4', '1', '0', '−1', '−3', '−3', '−3',
               'entre ou igual', '−1', '1', '0', 'b'],
    }
    valores = lambda nome, chave='acc': ', '.join(fmt(m[chave]) for m in c[nome])
    escala_media = sum(m['acc'] for m in c['escala_01']) / 3
    escala_texto = (
        'O ganho sobre a maioria foi pequeno e o desempenho continuou longe do Transformer completo; '
        'a posição nessa escala não bastou para resolver a tarefa nas três rodadas.'
        if escala_media < sum(m['acc'] for m in c['transformer']) / 3 - 0.1
        else 'A comparação com as três rodadas completas mede quanto essa escala preservou o desempenho.'
    )
    textos = {
        'p1': [
            f"Sem posição, a média foi {fmt(c['sem_posicao_media'])}, contra {fmt(c['maioria_acc'])} da maioria; "
            f"a concordância nas seeds foi {valores('sem_posicao', 'concordancia_maioria')}. "
            'O modelo usa informação de contagem, pois sem posição não distingue permutações das mesmas letras. '
            f"Com escala 0,1, as acurácias foram {valores('escala_01')}. " + escala_texto
        ],
        'p2': [
            'Treinaria com M apenas nas posições 2 e 3 e testaria separadamente com M na 4, '
            'usando sequências ausentes do treino. O alvo estaria numa posição em que nunca foi pedido; '
            'isso testa a transferência da regra para novas posições.',
            f"A fração repetida foi {fmt(c['protocolo']['fracao_no_treino'])}; a seed 0 acertou "
            f"{fmt(c['transformer'][0]['acc'])} no teste e {fmt(c['transformer'][0]['acc_sem_repeticao'])} sem repetição. "
            f"No experimento de posições, obteve {fmt(c['posicoes']['vistas'])} nas vistas e {fmt(c['posicoes']['novas'])} nas novas. "
            f"O acaso é {fmt(1 / v['k'])}. Acertar sequências inéditas afasta a explicação por memorização exata, "
            'mas a queda para perto do acaso nas posições novas não sustenta generalização da regra a essas posições.'
        ],
        'p3': [
            'Com as notas fixas deste exemplo, a resposta acompanha a letra da posição 3, que recebe o maior peso, '
            'e não a maioria da sequência. Trocar essa letra muda o sinal da saída; trocar a posição 1 não muda a resposta.'
        ],
        'p4': [
            'A troca mede a dependência da previsão em relação à letra alterada; o mapa mostra apenas os pesos da atenção. '
            'Na camada 2, a maior atenção leitura → alvo aparece na cabeça 2 da seed 0 (0,665) e na cabeça 1 da seed 1 (0,839). '
            'Logo, não há uma cabeça de maior peso fixa nas duas seeds, e o mapa não comprova uma operação interna de cópia.',
            f"Na seed 0, camada 1, M → alvo recebe {fmt(a['m_para_alvo'][0][0])} e {fmt(a['m_para_alvo'][0][1])}; "
            f"na camada 2, leitura → M recebe {fmt(a['leitura_para_m'][1][0])} e {fmt(a['leitura_para_m'][1][1])}, "
            f"enquanto leitura → alvo recebe {fmt(a['leitura_para_alvo'][1][0])} e {fmt(a['leitura_para_alvo'][1][1])}. "
            'O padrão é compatível com informação do alvo passando pelo M, e a troca confirma dependência do alvo '
            f"(mudança {fmt(c['troca_seed0']['muda_alvo'])}; controle {fmt(c['troca_seed0']['muda_controle'])}), "
            'mas não prova uma cópia literal.'
        ],
        'p5': [
            'A RNN da aula chegou a 99,8% em uma seed, e a RNN do starter chegou a 100% em duas. '
            'Portanto, os dados não sustentam dizer que a RNN não resolve o problema; mostram também variação entre seeds.',
            'Controlaria dados e separação treino/teste, representação da entrada, orçamento de parâmetros e treinamento. '
            'Compararia várias seeds, dispersão, sequências inéditas, posições novas e comprimentos diferentes, '
            'com o mesmo critério de avaliação para os dois modelos.',
            f"Nas três seeds do teste sem repetição, a média do Transformer foi "
            f"{fmt(sum(m['acc_sem_repeticao'] for m in c['transformer']) / 3)}, contra "
            f"{fmt(sum(m['acc_sem_repeticao'] for m in c['rnn']) / 3)} da RNN. Com 40 símbolos, as médias foram "
            f"{fmt(sum(m['acc'] for m in c['transformer_longo']) / 3)} e {fmt(sum(m['acc'] for m in c['rnn_longo']) / 3)}, "
            f"mas a seed 1 do Transformer ficou em {fmt(c['transformer_longo'][1]['acc'])}; "
            'o resultado favorece esta configuração, sem demonstrar superioridade universal ou estabilidade entre seeds.'
        ],
        'p6': [
            'A transformação afim impõe uma ordem numérica e espaçamentos iguais: b é o ponto médio de a e M, '
            'e sua nota também é a média das duas para qualquer consulta linear. No abM os símbolos são categorias, '
            'sem essa relação ordinal; vetores aprendidos separadamente permitem representá-los sem impor esse vínculo.'
        ],
    }
    return {'nome': NOME, 'matricula': 'A2025.1A.0244', 'ids': ids, 'curtos': curtos, 'textos': textos}


def gerar_html(payload):
    html = (RAIZ / 'referencias/caderno-original.html').read_text(encoding='utf-8')
    html = html.replace('Preenchi este caderno sem IA generativa, e os números dos quadros',
                        'Este caderno foi preenchido com apoio de IA generativa; os números dos quadros')
    # A instrução original continua visível; a nota identifica esta versão e sua procedência.
    nota = ('<p class="nota"><b>Versão preparada com apoio de IA.</b> '
            'Matrícula A2025.1A.0244; gap 6; 16 símbolos por sequência; alfabeto a, b, c, d. '
            'Quadros experimentais: seção 9 do notebook, com token final R (17 posições), seeds literais 0, 1 e 2; '
            'mapas e trocas no teste sem repetição. O preenchimento inicial é automatizado; '
            'o registro ao final mede somente edições posteriores no navegador.</p>')
    html = html.replace('  <h2><span class="n">1</span>', nota + '\n  <h2><span class="n">1</span>', 1)
    html = html.replace('Seed 0, camada 2, peso médio do token de leitura na letra pedida.',
                        'Seed 0, camada 2, linha do token final de leitura → coluna da letra pedida (média no teste sem repetição).')
    html = html.replace('<p>Entrada como número, 3 seeds:',
                        '<p class="nota">Na variante executada: a=1, b=2, c=3, d=4, M=5, leitura R=6.</p><p>Entrada como número, 3 seeds:')
    inicializacao = '\nconst PREFILL = ' + json.dumps(payload, ensure_ascii=False) + ''';
if (!guardado) {
  grupo.value = PREFILL.nome;
  for (const [pagina, valores] of Object.entries(PREFILL.curtos)) {
    const cs = [...document.querySelectorAll(`#${pagina} input.campo`)].filter(c=>c!==grupo&&!c.dataset.id);
    if (cs.length !== valores.length) throw new Error(`Campos de ${pagina}: ${cs.length} != ${valores.length}`);
    cs.forEach((c,i)=>c.value=valores[i]);
  }
  for (const [pagina, valores] of Object.entries(PREFILL.textos)) {
    const cs = [...document.querySelectorAll(`#${pagina} textarea.campo`)];
    if (cs.length !== valores.length) throw new Error(`Textos de ${pagina}`);
    cs.forEach((c,i)=>c.value=valores[i]);
  }
  for (const [id,valor] of Object.entries(PREFILL.ids)) {
    const c = document.querySelector(`input[data-id="${id}"]`);
    if (!c) throw new Error(`Campo ausente: ${id}`);
    c.value=valor;
  }
  salva();
}
'''
    html = html.replace('const antes=new Map', inicializacao + '\nconst antes=new Map', 1)
    # Evita datas inválidas quando só houve preenchimento automatizado.
    html = html.replace('const ts=reg.filter(r=>r.i);',
                        'const ts=reg.filter(r=>r.i); const inicioEdicao=ts.length?hora(Math.min(...ts.map(r=>r.i))):"nenhuma edição manual"; const fimEdicao=ts.length?hora(Math.max(...ts.map(r=>r.f))):"nenhuma edição manual";')
    html = html.replace('${hora(Math.min(...ts.map(r=>r.i)))}', '${inicioEdicao}')
    html = html.replace('${hora(Math.max(...ts.map(r=>r.f)))}', '${fimEdicao}')
    html = html.replace('Registro de preenchimento', 'Registro de edições após preenchimento automático')
    # Texto estático no papel evita a altura de textarea medida com a fonte da tela.
    html = html.replace('  if(REGISTRO)paginaRegistro();', '''  document.querySelectorAll("textarea.campo").forEach(c=>{
    let s=c.nextElementSibling;
    if(!s||!s.classList.contains("texto")){s=h("div",{class:"impresso texto"});c.after(s);}
    s.textContent=c.value;
  });
  if(REGISTRO)paginaRegistro();''')
    html = html.replace('</head>', '''<style>
@media print {
  body {font-size:13px;line-height:1.3}
  .page {gap:2mm}
  .cab {display:grid;grid-template-columns:minmax(0,1fr) 52mm;align-items:end}
  .cab > div:first-child {min-width:0}
  .cab .grupo {display:block;width:52mm;white-space:normal;text-align:right}
  .cab .grupo span {display:block;min-width:0!important;height:auto}
  textarea.campo {display:none!important}
  .impresso.texto {display:block;font-size:12.5px;font-weight:400;line-height:1.3;white-space:pre-wrap}
  .linhas {gap:0}
  h1 {font-size:22px}
  #registro h1 {font-size:19px}
}
</style></head>''')
    # Previne mistura com respostas eventualmente guardadas do caderno original.
    html = html.replace('STORE="ec08-atividade-"', 'STORE="ec08-atividade-ia-"')
    return html


def main():
    r = json.loads((RAIZ / 'resultados.json').read_text(encoding='utf-8'))
    payload = respostas(r)
    (RAIZ / 'caderno-respostas.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (RAIZ / 'caderno.html').write_text(gerar_html(payload), encoding='utf-8')
    navegador = next((p for p in [
        Path(os.environ.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)')) / 'Microsoft/Edge/Application/msedge.exe',
        Path(os.environ.get('PROGRAMFILES', r'C:\Program Files')) / 'Google/Chrome/Application/chrome.exe',
    ] if p.exists()), None)
    erros = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=str(navegador) if navegador else None, headless=True)
        context = browser.new_context(timezone_id='America/Sao_Paulo')
        page = context.new_page()
        page.on('pageerror', lambda e: erros.append(str(e)))
        page.goto((RAIZ / 'caderno.html').as_uri())
        assert not erros, erros
        vazios = page.locator('.page .campo').evaluate_all('(cs)=>cs.filter(c=>!c.value.trim()).length')
        assert vazios == 0, f'{vazios} campos vazios'
        for id, valor in payload['ids'].items():
            assert page.locator(f'input[data-id="{id}"]').input_value() == valor
        page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
        page.emulate_media(media='print')
        page.evaluate('document.fonts.ready')
        limites = page.evaluate('''() => [...document.querySelectorAll('.cab')].map(c=>{
          const nome=c.querySelector('.grupo').getBoundingClientRect();
          const pagina=c.closest('.page').getBoundingClientRect();
          return nome.right <= pagina.right && nome.left >= pagina.left;
        })''')
        assert all(limites), 'Nome fora da página'
        page.pdf(path=str(RAIZ / 'caderno.pdf'), format='A4', print_background=True,
                 prefer_css_page_size=True, display_header_footer=False)
        browser.close()
    pdf = PdfReader(RAIZ / 'caderno.pdf')
    texto = '\n'.join(p.extract_text() for p in pdf.pages)
    assert 'sem IA generativa, e os números' not in texto
    assert 'apoio de IA generativa' in texto
    assert all(valor in texto for valor in (payload['ids']['nb-leit-1'], payload['ids']['nb-leit-2']))
    print(f'HTML e PDF gerados: {len(pdf.pages)} páginas; todos os campos preenchidos; atenção conferida.')


if __name__ == '__main__':
    main()
