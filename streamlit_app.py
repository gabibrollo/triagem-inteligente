"""App público da triagem: o usuário traz as solicitações, a IA classifica e o código roteia."""
import os
import threading
from collections import Counter
from datetime import date

import altair as alt
import anthropic
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import triagem as t

MAX_ITENS = 40
MAX_CARACTERES = 300
MAX_CATEGORIAS = 12
EXECUCOES_POR_SESSAO = 10
EXECUCOES_POR_DIA = 200   # soma de todos os visitantes, por instância do app

st.set_page_config(page_title="Triagem inteligente de demandas", page_icon="🗂️", layout="wide")


def ler_chave():
    try:
        chave = st.secrets.get("ANTHROPIC_API_KEY")
    except FileNotFoundError:   # sem secrets.toml: execução local
        chave = None
    if not chave:
        load_dotenv(t.BASE / ".env")
        chave = os.getenv("ANTHROPIC_API_KEY")
    return chave


@st.cache_resource
def contador_diario():
    return {"dia": None, "total": 0, "trava": threading.Lock()}


def reservar_execucao():
    """Conta a execução nos dois limites. Devolve uma mensagem se algum foi atingido."""
    if st.session_state.get("execucoes", 0) >= EXECUCOES_POR_SESSAO:
        return f"Você atingiu o limite de {EXECUCOES_POR_SESSAO} execuções desta sessão."
    c = contador_diario()
    with c["trava"]:
        if c["dia"] != date.today():
            c.update(dia=date.today(), total=0)
        if c["total"] >= EXECUCOES_POR_DIA:
            return "O limite diário desta demonstração foi atingido. Tente amanhã."
        c["total"] += 1
    st.session_state["execucoes"] = st.session_state.get("execucoes", 0) + 1
    return None


def ler_entradas(texto, tabela):
    """Valida os inputs. Devolve (itens, categorias, erros)."""
    linhas = [" ".join(linha.split()) for linha in texto.splitlines() if linha.strip()]
    erros = []
    if not linhas:
        erros.append("Escreva ao menos uma solicitação ou carregue o exemplo.")
    if len(linhas) > MAX_ITENS:
        erros.append(f"São {len(linhas)} solicitações; o máximo é {MAX_ITENS} por execução.")
    longas = [str(i) for i, linha in enumerate(linhas, 1) if len(linha) > MAX_CARACTERES]
    if longas:
        erros.append(f"Passam de {MAX_CARACTERES} caracteres as solicitações: {', '.join(longas)}.")

    pares = [(str(c or "").strip(), str(a or "").strip())
             for c, a in tabela.astype(object).where(tabela.notna(), "").itertuples(index=False)]
    pares = [p for p in pares if any(p)]
    nomes = [c for c, _ in pares]
    if not all(c and a for c, a in pares):
        erros.append("Cada categoria precisa de um nome e de uma área responsável.")
    if len(set(nomes)) != len(nomes):
        erros.append("Há categorias repetidas.")
    if not 2 <= len(pares) <= MAX_CATEGORIAS:
        erros.append(f"Informe de 2 a {MAX_CATEGORIAS} categorias.")
    if any(len(v) > 60 for p in pares for v in p):
        erros.append("Nomes de categoria e de área podem ter até 60 caracteres.")
    return dict(enumerate(linhas, 1)), dict(pares), erros


def executar(chave, itens, categorias, limiar, com_estabilidade):
    """Roda a lógica de triagem.py com os dados do usuário."""
    cliente, usos = anthropic.Anthropic(api_key=chave, timeout=60.0), []
    resultado = t.triar(cliente, usos, itens, categorias)
    estabilidade = {}
    if com_estabilidade and resultado:
        duvidosos = sorted(resultado, key=lambda i: resultado[i]["confianca"])[:5]
        estabilidade = t.checar_estabilidade(cliente, usos, resultado, duvidosos, itens, categorias)
    roteados, revisao = t.rotear(resultado, itens, categorias, limiar)
    return {"roteados": roteados, "revisao": revisao, "estabilidade": estabilidade, "itens": itens,
            "categorias": list(categorias), "limiar": limiar, "custo": t.calcular_custo(usos)}


def grafico(nomes, valores, titulo, cores=None):
    dados = pd.DataFrame({"nome": nomes, "itens": valores})
    base = alt.Chart(dados, title=titulo).encode(
        y=alt.Y("nome:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, ticks=False)),
        x=alt.X("itens:Q", title=None, axis=None),
        tooltip=[alt.Tooltip("nome:N", title="Grupo"), alt.Tooltip("itens:Q", title="Itens")])
    cor = alt.Color("nome:N", scale=alt.Scale(domain=nomes, range=cores), legend=None) if cores else alt.value(t.AZUL)
    marcas = base.mark_bar(size=16, cornerRadiusEnd=4).encode(color=cor)
    rotulos = base.mark_text(align="left", dx=5, fontSize=13, color="#808080").encode(text="itens:Q")
    st.altair_chart((marcas + rotulos).properties(height=60 + 30 * len(nomes)), width="stretch")


def tabela(linhas, colunas):
    st.dataframe(pd.DataFrame([{rotulo: x.get(campo) for campo, rotulo in colunas.items()} for x in linhas]),
                 hide_index=True, width="stretch",
                 column_config={"Confiança": st.column_config.NumberColumn(format="%.2f"),
                                "Solicitação": st.column_config.TextColumn(width="large")})


def mostrar(r):
    roteados, revisao, custo = r["roteados"], r["revisao"], r["custo"]
    st.header("Resultado")
    for coluna, (rotulo, valor) in zip(st.columns(4), [
            ("Solicitações", len(r["itens"])), ("Encaminhadas pelo código", len(roteados)),
            ("Para revisão humana", len(revisao)), ("Custo estimado", f"US$ {t.num(custo['total'], 4)}")]):
        coluna.metric(rotulo, valor)
    st.info("**Confiança não é verdade.** A nota é uma autoavaliação do modelo, não uma probabilidade calibrada: serve "
            "para ordenar o trabalho. A fila de revisão é a rede de segurança, mas um erro com confiança alta ainda passa.")

    st.subheader(f"Fila de revisão humana: {len(revisao)} de {len(r['itens'])}")
    if revisao:
        st.warning("Estes itens não foram encaminhados. A categoria é só um palpite da IA.", icon="⚠️")
        tabela(revisao, {"id": "Nº", "texto": "Solicitação", "categoria": "Palpite da IA (não aplicado)",
                         "confianca": "Confiança", "motivo": "Motivo da revisão"})
    else:
        st.write(f"Nenhum item ficou abaixo do limiar de {t.num(r['limiar'], 2)}.")

    if roteados:
        esquerda, direita = st.columns(2)
        por_categoria = Counter(x["categoria"] for x in roteados)
        ordem = sorted(r["categorias"], key=lambda c: -por_categoria[c])
        por_prioridade = Counter(x["prioridade"] for x in roteados)
        with esquerda:
            grafico(ordem, [por_categoria[c] for c in ordem], "Itens encaminhados por categoria")
        with direita:
            grafico([p.capitalize() for p in t.PRIORIDADES], [por_prioridade[p] for p in t.PRIORIDADES],
                    "Itens encaminhados por prioridade", [t.CORES_PRIORIDADE[p] for p in t.PRIORIDADES])
        st.subheader("Tabela triada")
        tabela(roteados, {"id": "Nº", "texto": "Solicitação", "categoria": "Categoria", "area": "Área responsável",
                          "prioridade": "Prioridade", "criterio": "Critério da prioridade",
                          "complexidade": "Complexidade", "confianca": "Confiança"})

    if r["estabilidade"]:
        mantidos = sum(len(set(c)) == 1 for c in r["estabilidade"].values())
        st.subheader(f"Estabilidade: {mantidos} de {len(r['estabilidade'])} mantiveram a categoria")
        st.caption(f"Os itens de menor confiança foram classificados mais {t.REPETICOES} vezes. "
                   "Repetir a resposta mostra consistência, não acerto.")
        st.dataframe(pd.DataFrame([{"Nº": i, "Solicitação": r["itens"][i], "Triagem": c[0], "Repetições": " / ".join(c[1:]),
                                    "Resultado": "manteve" if len(set(c)) == 1 else "mudou"}
                                   for i, c in r["estabilidade"].items()]), hide_index=True, width="stretch")

    st.caption(f"{custo['chamadas']} chamadas ao {t.MODELO} · {t.milhar(custo['entrada'])} tokens de entrada · "
               f"{t.milhar(custo['saida'])} de saída")


def carregar_exemplo():
    st.session_state["texto"] = "\n".join(t.SOLICITACOES)


# ------------------------------------ PÁGINA ---------------------------------------
st.title("Triagem inteligente de demandas")
st.write("Cole solicitações em texto livre. A IA sugere categoria, prioridade e complexidade; o código encaminha "
         "à área responsável ou manda para revisão humana o que ficou incerto.")

with st.expander("Como funciona"):
    st.markdown(f"""
**Método**
1. As solicitações vão em lotes de {t.ITENS_POR_CHAMADA} por chamada ao Claude Haiku, para economizar.
2. A IA devolve, por item, categoria, área, prioridade, complexidade e confiança de 0 a 1.
3. O código aplica o limiar. Vão para revisão humana os itens com confiança abaixo dele, com área que não
   corresponde à categoria ou sem resposta válida.

**Limites**
- A confiança é autoavaliação do modelo. Ela não mede a chance real de acerto.
- O mesmo texto pode receber categorias diferentes em execuções diferentes.
- Até {MAX_ITENS} solicitações de {MAX_CARACTERES} caracteres e {EXECUCOES_POR_SESSAO} execuções por sessão.

**Dados**
- O exemplo é fictício.
- O que você digitar é enviado à API da Anthropic para classificação. O app não grava os textos em arquivo nem em banco.
""")

st.button("Carregar exemplo", on_click=carregar_exemplo, help="Preenche 40 solicitações fictícias")
st.warning("App público: não cole dados pessoais, confidenciais ou de clientes.", icon="🔒")

with st.form("entrada"):
    texto = st.text_area(f"Solicitações, uma por linha (até {MAX_ITENS})", key="texto", height=260,
                         placeholder="Meu notebook não liga e tenho apresentação às 14h.\nRevisar minuta de contrato até quinta.")
    st.write("Categorias e áreas responsáveis")
    categorias_editadas = st.data_editor(
        pd.DataFrame(list(t.CATEGORIAS.items()), columns=["Categoria", "Área responsável"]),
        num_rows="dynamic", hide_index=True, width="stretch", key="categorias")
    limiar = st.slider("Limiar de confiança", 0.0, 1.0, t.LIMIAR_CONFIANCA, 0.05,
                       help="Abaixo deste valor, o item vai para revisão humana.")
    com_estabilidade = st.checkbox("Testar a estabilidade da classificação",
                                   help=f"Reclassifica até 5 itens mais {t.REPETICOES} vezes. Demora e custa um pouco mais.")
    enviado = st.form_submit_button("Triar solicitações", type="primary")

if enviado:
    st.session_state.pop("resultado", None)
    itens, categorias, erros = ler_entradas(texto, categorias_editadas)
    chave = ler_chave()
    if not erros and not chave:
        erros = ["O app está sem a chave da API. Quem o publicou precisa configurar ANTHROPIC_API_KEY nos secrets."]
    if not erros:
        bloqueio = reservar_execucao()
        erros = [bloqueio] if bloqueio else []
    for erro in erros:
        st.error(erro)
    if not erros:
        try:
            with st.spinner("Classificando..."):
                st.session_state["resultado"] = executar(chave, itens, categorias, limiar, com_estabilidade)
        except anthropic.AuthenticationError:
            st.error("A API recusou a chave configurada neste app.")
        except anthropic.RateLimitError:
            st.error("Muitas pessoas usando agora. Espere um minuto e tente de novo.")
        except anthropic.APIStatusError as e:
            st.error(f"A API devolveu o erro {e.status_code}. Tente de novo em instantes.")
        except anthropic.APIConnectionError:
            st.error("Não consegui conectar à API. Tente de novo em instantes.")

if "resultado" in st.session_state:
    mostrar(st.session_state["resultado"])
