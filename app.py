# ---------------------------------------------------------------------------
# CHATBOT MEI - VERSÃO FINAL
#
# Este código foi desenvolvido a partir do chatbot feito em aula, criado para
# ajudar alunos da FMU a tirar dúvidas sobre o edital do programa
# "Trabalho Garantido".
#
# Nesta adaptação, em vez de atender alunos de uma faculdade, o chatbot ajuda
# microempreendedores individuais (MEI) em geral, respondendo com base em
# documentos oficiais sobre MEI, Imposto de Renda Pessoa Física (IRPF) e Dirf.
# Desenvolvido para o nosso estágio da FMU em nosso último semestre
# ---------------------------------------------------------------------------

import os # Biblioteca para acessar variáveis de ambiente
import shutil # usar para apagar o banco caso a criação dele falhar, pq mds
from pathlib import Path # usei essa para listar os PDFs da pasta e verificar se o banco já existe
import streamlit as st # Framework para criar a interface web do chatbot
from dotenv import load_dotenv # Função que carrega as variáveis do arquivo .env
from langchain_community.document_loaders import PyPDFLoader # Carrega documentos em formato PDF
from langchain_text_splitters import RecursiveCharacterTextSplitter # Divide textos longos em trechos menores (chunks)
from langchain_chroma import Chroma # Banco de dados vetorial utilizado no projeto
from langchain_groq import ChatGroq # Integra o Python à API da Groq para utilizar o LLM
from langchain_huggingface import HuggingFaceEmbeddings # Gera embeddings utilizando modelos do Hugging Face
from langchain_core.runnables import RunnableLambda # essa eu usei pra criar a busca por documento (etapa 3.6)
from langchain_core.embeddings import Embeddings # essa eu usei pra criar a classe do modelo de embeddings novo (E5)



# Título exibido na página
TITULO = "Chatbot MEI"

# Pasta onde ficam os PDFs que servem de base de conhecimento

PASTA_DOCUMENTOS = Path("documentos")

# Pasta onde o Chroma salva o banco vetorial
PASTA_BANCO = "chroma_db"

# Modelo de embeddings
# troquei pro E5 multilíngue, que foi feito pra achar o trecho que responde uma pergunta
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-small"

# Nome amigável de cada PDF, usado para citar a fonte nas respostas
# Arquivos que não estiverem nesta lista usam o próprio nome do arquivo
NOMES_DOCUMENTOS = {
    "mei_simei.pdf": "Perguntas e Respostas MEI e Simei (Simples Nacional, abr/2025)",
    "mei_portal_empreendedor.pdf": "Perguntas e Respostas MEI (Portal do Empreendedor)",
    "irpf_2024.pdf": "Perguntas e Respostas IRPF 2024",
    "dirf_2025.pdf": "Perguntas e Respostas Dirf 2025",
}


# o E5 precisa que o texto comece com "passage: " (trechos dos PDFs) ou "query: " (pergunta do usuário)
# pra funcionar direito, então criei essa classe que só coloca esses prefixos antes de mandar pro modelo
class EmbeddingsE5(Embeddings):

    def __init__(self, model_name):

        # Carrega o modelo do Hugging Face
        # o normalize_embeddings deixa os vetores todos do mesmo tamanho, pra comparação ficar certinha
        self.modelo = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": True}
        )

    # usado pelo Chroma pra transformar os trechos dos PDFs em vetores
    def embed_documents(self, textos):
        return self.modelo.embed_documents([f"passage: {texto}" for texto in textos])

    # usado pelo Chroma pra transformar a pergunta do usuário em vetor
    def embed_query(self, texto):
        return self.modelo.embed_query(f"query: {texto}")


#1. CONFIGURAÇÃO DA API GROQ

# esta parte eu não mudei, a chave da Groq continua sendo lida do arquivo .env

# Carrega as variáveis armazenadas no arquivo .env
load_dotenv()

# Verifica se a chave GROQ_API_KEY está disponível
if not os.getenv("GROQ_API_KEY"):

    # Exibe uma mensagem de erro na interface Streamlit
    st.error("Configure a chave GROQ_API_KEY no arquivo .env")

    # Interrompe a execução da aplicação
    st.stop()


#2. INTERFACE INICIAL

# Exibe o título principal da aplicação
st.title(TITULO)

# Exibe uma mensagem de orientação ao usuário
st.write("Faça perguntas sobre MEI, Imposto de Renda Pessoa Física (IRPF) e Dirf.")

#Para testar: python -m streamlit run app.py
#ctrl c para parar a execução do streamlit


#3. PREPARAÇÃO DO RAG

# Armazena em cache os recursos criados pela função
# Evita reconstruir o banco vetorial a cada interação
@st.cache_resource
def iniciar_rag():

    #3.1. MODELO DE EMBEDDINGS

    # Carrega o modelo de embeddings do Hugging Face. O modelo transforma textos em vetores numéricos
    # ele vem primeiro pq é usado tanto pra criar o banco pela primeira vez quanto pra reabrir um que já foi salvo
    # troquei o modelo pelo E5 (pela classe EmbeddingsE5): o anterior achava frases parecidas, mas não
    # os trechos que respondem a pergunta, e por isso o IRPF não achava quem é obrigado a declarar
    embeddings = EmbeddingsE5(MODELO_EMBEDDINGS)


    #3.2. VERIFICAÇÃO DO BANCO VETORIAL CHROMA

    # esta etapa é nova, ela verifica se o banco já foi criado em uma execução anterior, achei legal e queria testar
    banco_existe = Path(PASTA_BANCO).exists() and any(Path(PASTA_BANCO).iterdir())

    if banco_existe:

        # aqui em vez de ler os PDFs e criar tudo de novo, ele apenas reabre o banco salvo em disco
        banco = Chroma(
            persist_directory=PASTA_BANCO,
            embedding_function=embeddings
        )

    else:

        #3.3. CARREGAMENTO DOS DOCUMENTOS PDF

        # Lista todos os arquivos PDF da pasta de documentos
        # em vez de carregar apenas o "EDITAL_Trabalho_Garantido.pdf", ele carrega todos os PDFs da pasta
        arquivos = sorted(PASTA_DOCUMENTOS.glob("*.pdf"))

        # Interrompe se não houver nenhum PDF
        if not arquivos:
            raise FileNotFoundError(
                "Nenhum PDF encontrado na pasta 'documentos'."
            )

        # Cria uma lista vazia para guardar as páginas de todos os PDFs
        documentos = []

        # como são vários PDFs, o carregamento acontece dentro de um laço (for), um arquivo por vez
        for arquivo in arquivos:

            # Cria o carregador do arquivo PDF
            carregador = PyPDFLoader(str(arquivo))

            # Lê o PDF e transforma seu conteúdo em objetos Document
            paginas = carregador.load()

            # guarda o nome amigável do documento nos metadados de cada página,
            # para o chatbot conseguir informar de qual documento veio cada trecho
            nome = NOMES_DOCUMENTOS.get(arquivo.name, arquivo.stem)
            for pagina in paginas:
                pagina.metadata["fonte"] = nome

            # Junta as páginas deste PDF às páginas dos outros
            documentos.extend(paginas)

        # Exibe a quantidade de páginas carregadas
        #st.write("Quantidade de páginas carregadas:", len(documentos))

        # Exibe o texto extraído da primeira página
        #st.subheader("Texto da primeira página")

        #st.write(documentos[0].page_content)


        #3.4. DIVISÃO DOS DOCUMENTOS EM CHUNKS

        # Configura a divisão dos textos em trechos menores
        # chunks de 800 caracteres (overlap de 150): o E5 lê até 512 tokens, então o trecho cabe inteiro,
        # e com 800 a resposta fica menos picotada do que ficava com chunks pequenos
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,    # Tamanho máximo de cada chunk em caracteres
            chunk_overlap=150  # Sobreposição entre os chunks
        )

        # Divide os documentos em chunks
        chunks = splitter.split_documents(documentos)


        #3.5. BANCO VETORIAL CHROMA

        # Cria o banco vetorial a partir dos chunks
        # O Chroma utiliza o modelo configurado para gerar os embeddings e armazenar textos, vetores e metadados
        # além de criar o banco, ele o salva na pasta "chroma_db" (persist_directory).
        # Na primeira execução esta etapa pode demorar alguns minutos
        # se algo der errado durante a criação, a pasta incompleta é apagada,
        # para não ser reaproveitada por engano na próxima execução e ter perigo de dar caca
        try:
            banco = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=PASTA_BANCO
            )
        except Exception:
            shutil.rmtree(PASTA_BANCO, ignore_errors=True)
            raise


    #3.6. CONFIGURAÇÃO DO RETRIEVER

    # Configura o recuperador de informações do Chroma
    # Ele será responsável por buscar os chunks mais
    # relevantes para cada pergunta do usuário
    # antes era uma busca só no banco inteiro, mas o IRPF tem 301 páginas e ocupava quase
    # todos os resultados, aí os documentos de MEI nem apareciam (dor de cabeça)
    # então agora a busca é feita em cada PDF separado
    def buscar_trechos(pergunta):

        # guarda os trechos achados em cada documento, junto com a distância até a pergunta
        candidatos = []

        # passa por cada PDF e pega os 5 trechos mais parecidos com a pergunta só daquele documento
        for arquivo in sorted(PASTA_DOCUMENTOS.glob("*.pdf")):
            nome = NOMES_DOCUMENTOS.get(arquivo.name, arquivo.stem)
            candidatos.extend(
                banco.similarity_search_with_score(pergunta, k=5, filter={"fonte": nome})
            )

        # ordena do mais parecido (menor distância) pro menos parecido
        candidatos.sort(key=lambda item: item[1])

        # fica só com os 8 melhores entre todos os documentos
        return [doc for doc, distancia in candidatos[:8]]

    # transforma a função em retriever pra continuar usando retriever.invoke(pergunta) no resto do código
    retriever = RunnableLambda(buscar_trechos)


    #3.7. CONFIGURAÇÃO DO LLM

    # Configura o modelo de linguagem acessado pela Groq
    # O LLM será responsável por gerar as respostas
    # com base nos trechos recuperados dos documentos
    # Configura a temperatura do modelo, que influencia a variabilidade das respostas.
    # Valores menores tendem a produzir respostas mais consistentes e menos variadas.
    # mantive o modelo (GPT-OSS-120B via Groq) e a temperatura do original
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0
    )

    # Retorna os componentes que serão utilizados no chatbot
    return retriever, llm


#4. INICIALIZAÇÃO DO CHATBOT

# a inicialização do chatbot e o tratamento de erros não foram alterados

try:

    # Exibe uma mensagem enquanto o RAG é preparado
    # agora a mensagem avisa que a primeira execução pode demorar, pois o banco está sendo criado
    with st.spinner("Preparando o chatbot (na primeira vez pode demorar alguns minutos)..."):

        # Executa a função e recebe o retriever e o LLM
        retriever, llm = iniciar_rag()

except Exception as erro:

    # Exibe a mensagem caso ocorra algum erro
    st.error(f"Erro ao iniciar: {erro}")

    # Interrompe a aplicação
    st.stop()


#5. HISTÓRICO DE MENSAGENS

# o histórico funciona como no original; a diferença é que agora guarda
# a conversa com o empreendedor, e não mais com o aluno

# Verifica se a lista de mensagens já existe na sessão
if "mensagens" not in st.session_state:

    # Cria uma lista vazia para armazenar o histórico
    st.session_state.mensagens = []


# Percorre as mensagens armazenadas no histórico
for mensagem in st.session_state.mensagens:

    # Cria um balão de conversa para cada mensagem
    # "user" representa o usuário
    # "assistant" representa o chatbot
    with st.chat_message(mensagem["role"]):

        # Exibe o conteúdo da mensagem na interface
        st.markdown(mensagem["content"])


#6. RECEBER A PERGUNTA DO USUÁRIO

# Exibe o campo para o usuário digitar sua pergunta
# quem digita a pergunta deixa de ser um aluno e passa a ser um MEI
if pergunta := st.chat_input("Digite sua pergunta..."):

    # Exibe a pergunta na interface do chatbot
    with st.chat_message("user"):
        st.write(pergunta)

    # Armazena a pergunta no histórico de mensagens
    st.session_state.mensagens.append({
        "role": "user",
        "content": pergunta
    })


    #7. RECUPERAR INFORMAÇÕES E GERAR RESPOSTA

    # Cria o espaço para a resposta do chatbot
    with st.chat_message("assistant"):

        # Exibe uma mensagem durante o processamento
        # em vez de "Consultando o edital...", a mensagem é "Consultando os documentos..."
        with st.spinner("Consultando os documentos..."):

            try:
                # Recupera os chunks relevantes para a pergunta
                documentos = retriever.invoke(pergunta)

                # Reúne os textos recuperados em um único contexto
                # em vez de juntar apenas o texto de cada chunk, cada trecho vem identificado
                # com o nome do documento e a página de origem
                contexto = "\n\n".join(
                    f"[Fonte: {doc.metadata.get('fonte', 'documento')}, "
                    f"p. {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
                    for doc in documentos
                )

                # Monta as instruções enviadas ao modelo de linguagem
                # em vez de "assistente do Programa Trabalho Garantido", o assistente é sobre MEI, IRPF e Dirf;
                # ele também deve informar o ano do documento quando valores, limites ou prazos dependerem dele
                prompt = f"""
                Você é um assistente que responde dúvidas sobre MEI (Microempreendedor
                Individual), Imposto de Renda Pessoa Física (IRPF) e Dirf, com base
                em documentos oficiais de Perguntas e Respostas.

                Responda em português, de forma clara e objetiva, utilizando apenas
                as informações dos trechos fornecidos abaixo.

                Se a resposta depender do ano ou da versão do documento (valores,
                limites, prazos), informe a qual documento e ano a informação se refere.

                Se não encontrar a resposta nos trechos, informe que a informação
                não foi localizada nos documentos consultados.

                Contexto:
                {contexto}

                Pergunta:
                {pergunta}
                """

                # Envia o prompt ao LLM e recebe a resposta
                resposta = llm.invoke(prompt).content

                # esta etapa é nova. Monta a lista de fontes consultadas (documento e página, sem repetições)
                fontes = sorted({
                    (doc.metadata.get("fonte", "documento"), doc.metadata.get("page", 0) + 1)
                    for doc in documentos
                })
                texto_fontes = "\n".join(f"- {nome}, p. {pagina}" for nome, pagina in fontes)

                # em vez de exibir apenas a resposta, ele exibe a resposta seguida das fontes consultadas
                resposta_final = f"{resposta}\n\n**Fontes consultadas:**\n{texto_fontes}"

                # Exibe a resposta na interface
                st.markdown(resposta_final)

                # Armazena a resposta no histórico
                st.session_state.mensagens.append({
                    "role": "assistant",
                    "content": resposta_final
                })

            except Exception as erro:
                # Exibe uma mensagem caso ocorra algum erro, pq tem que ter ne 
                # o tratamento de erros foi mantido igual ao original
                st.error(f"Erro ao responder: {erro}")