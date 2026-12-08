# Chatbot MEI

Chatbot que responde dúvidas de microempreendedores individuais (MEI) sobre **MEI e Simei**, **Imposto de Renda Pessoa Física (IRPF)** e **Dirf**, com base em documentos oficiais de Perguntas e Respostas.

O projeto é uma adaptação de um chatbot desenvolvido em aula, que respondia dúvidas de alunos da FMU sobre o edital do programa "Trabalho Garantido". A técnica é a mesma (RAG); o que mudou foi o assunto e os documentos usados como base de conhecimento.

## Como funciona

1. Os PDFs da pasta `documentos` são lidos e divididos em trechos menores (chunks).
2. Cada trecho é transformado em um vetor numérico por um modelo de embeddings do Hugging Face, executado localmente.
3. Os vetores são guardados em um banco vetorial (Chroma).
4. Quando o usuário faz uma pergunta, o sistema busca os trechos mais parecidos com ela em cada documento separadamente (para que um documento grande, como o de IRPF, não ofusque os menores) e fica com os 8 melhores.
5. Somente esses trechos são enviados ao modelo de linguagem (GPT-OSS-120B via Groq), que escreve a resposta e informa as fontes consultadas.

## Tecnologias

Python, Streamlit, LangChain, Chroma, Hugging Face (intfloat/multilingual-e5-small) e Groq (openai/gpt-oss-120b).

## Documentos utilizados

| Arquivo | Conteúdo |
|---|---|
| `mei_simei.pdf` | Perguntas e Respostas MEI e Simei (Comitê Gestor do Simples Nacional, atualizado em abril de 2025) |
| `mei_portal_empreendedor.pdf` | Perguntas e Respostas MEI (Portal do Empreendedor) |
| `irpf_2024.pdf` | Perguntas e Respostas IRPF 2024 (Receita Federal) |
| `dirf_2025.pdf` | Perguntas e Respostas Dirf 2025 (Receita Federal) |

Os documentos são materiais públicos de órgãos oficiais e refletem a legislação da época em que foram publicados. Valores, limites e prazos podem ter mudado. As respostas do chatbot não substituem a consulta à legislação vigente nem a orientação de um contador.

## Como executar

Requisitos: Python 3.12 e uma chave da API da Groq (gratuita em https://console.groq.com/keys).

```bash
# 1. Criar e ativar o ambiente virtual (Windows)
py -3.12 -m venv venv
venv\Scripts\activate.bat

# 2. Instalar as bibliotecas
python -m pip install -r requirements.txt

# 3. Configurar a chave: copie .env.example para .env e coloque a sua chave
#    GROQ_API_KEY=gsk_sua_chave_aqui

# 4. Executar
python -m streamlit run app.py
```

Na primeira execução, o modelo de embeddings é baixado e o banco vetorial é criado, o que pode levar alguns minutos. Nas execuções seguintes, o banco salvo na pasta `chroma_db` é reaproveitado. Se você trocar ou alterar algum PDF, apague a pasta `chroma_db` para que o banco seja recriado.

## Estrutura do projeto

```
chatbot_mei/
├── app.py               # código principal do chatbot
├── requirements.txt     # bibliotecas necessárias
├── .env.example         # modelo do arquivo de chave (o .env real não vai para o GitHub)
├── .gitignore
├── README.md
└── documentos/          # PDFs usados como base de conhecimento
```

## Exemplos de perguntas

- Quem pode ser MEI?
- Qual o prazo para entregar a DASN-Simei?
- O MEI pode ter funcionário?
- O MEI é obrigado a emitir nota fiscal?
- Qual o prazo de entrega da Dirf 2025?

- ## Recado Específico para Rita - Agradeço por todo o acompanhamento professora, tentei juntar o básico que aprendemos com o que pude pesquisar como ajuda e reforço, espero que tenha uma ótima jornada ainda pela vida! SZ
  
