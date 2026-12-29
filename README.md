# Triagem inteligente de demandas

App em que você cola solicitações em texto livre e a IA (Claude Haiku) sugere categoria, área, prioridade,
complexidade e confiança. O código aplica um limiar: o que está claro é encaminhado e o que é incerto vai para uma
fila de **revisão humana**.

## Como testar com os seus dados

1. Escreva uma solicitação por linha ou clique em **Carregar exemplo**.
2. Se quiser, edite as categorias, as áreas responsáveis e o limiar de confiança.
3. Clique em **Triar solicitações**.

O app é público: não cole dados pessoais, confidenciais ou de clientes. Os textos são enviados à API da Anthropic
para classificação. O app não os grava em arquivo nem em banco.

## Rodar localmente

```powershell
python -m venv C:\venvs\triagem
C:\venvs\triagem\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
C:\venvs\triagem\Scripts\python.exe -m streamlit run streamlit_app.py
```

Preencha `ANTHROPIC_API_KEY` no `.env` antes do último comando. O venv fica em caminho curto por causa do limite de
260 caracteres do Windows.

`triagem.py` também roda sozinho com o exemplo fictício e gera um painel em `evidencias/triagem.png`.

## Publicar no Streamlit Community Cloud

Aponte o app para `streamlit_app.py` e cadastre a chave em **Settings > Secrets**, nunca no repositório:

```toml
ANTHROPIC_API_KEY = "..."
```

Como o app não tem senha, defina também um limite de gasto para a chave no Console da Anthropic.

## Limites

- A confiança é autoavaliação do modelo, não probabilidade calibrada. Um erro com confiança alta passa pelo limiar.
- O mesmo texto pode receber categorias diferentes em execuções diferentes.
- O acerto das categorias não foi medido contra uma classificação humana.
- Até 40 solicitações de 300 caracteres por execução, 10 execuções por sessão e 200 por dia. Os contadores ficam na
  memória do app e zeram quando ele reinicia.

Todos os dados do exemplo são fictícios.
