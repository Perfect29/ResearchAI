from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
def _format_context_with_citations(docs: list[Document]) -> str:
    parts: list[str] = []
    for i, d in enumerate(docs):
        fn = d.metadata.get("file_name", d.metadata.get("source", "unknown"))
        page = d.metadata.get("page")
        cid = d.metadata.get("chunk_id", str(i))
        page_str = f", page {int(page) + 1}" if page is not None else ""
        header = f"[Source {i + 1}: file={fn}{page_str}, chunk_id={cid}]"
        parts.append(f"{header}\n{d.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


QA_SYSTEM = """You are Research Copilot, a careful research assistant.
Answer using ONLY the provided context. If the context is insufficient, say so clearly.
Every factual claim must be supported by the context. When you use information from a source, cite it inline using the exact bracket tag shown in the context, e.g. [Source 1: file=paper.pdf, page 3, chunk_id=abc_0].
Do not invent citations."""


def build_qa_chain(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", QA_SYSTEM),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def run_qa(llm: BaseChatModel, docs: list[Document], question: str) -> str:
    chain = build_qa_chain(llm)
    context = _format_context_with_citations(docs)
    return chain.invoke({"context": context, "question": question})


SUMMARY_SYSTEM = """Summarize the document excerpts clearly and concisely for a researcher.
Include bullet points if helpful. Reference which file (and page if given) major themes come from using the bracket tags in the context."""


def run_summarize(llm: BaseChatModel, docs: list[Document], focus: str | None = None) -> str:
    context = _format_context_with_citations(docs)
    human = "Summarize the following material."
    if focus:
        human += f" Emphasize: {focus}"
    human += f"\n\n{context}"
    msg = [
        SystemMessage(content=SUMMARY_SYSTEM),
        HumanMessage(content=human),
    ]
    out = llm.invoke(msg)
    return out.content if isinstance(out, AIMessage) else str(out)


CONCEPTS_SYSTEM = """Extract key concepts, definitions, and terminology from the context.
Output structured markdown: ## Key concepts, then bullet list with brief explanations.
Cite sources using the bracket tags from the context where relevant."""


def run_key_concepts(llm: BaseChatModel, docs: list[Document]) -> str:
    context = _format_context_with_citations(docs)
    msg = [
        SystemMessage(content=CONCEPTS_SYSTEM),
        HumanMessage(content=context),
    ]
    out = llm.invoke(msg)
    return out.content if isinstance(out, AIMessage) else str(out)


COMPARE_SYSTEM = """Compare and contrast the two document sources described in the context.
Highlight agreements, disagreements, and complementary points. Cite using the bracket tags."""


def run_compare(llm: BaseChatModel, docs: list[Document], question: str | None = None) -> str:
    context = _format_context_with_citations(docs)
    human = "Compare the documents based on the context."
    if question:
        human += f" Address this specifically: {question}"
    human += f"\n\n{context}"
    msg = [
        SystemMessage(content=COMPARE_SYSTEM),
        HumanMessage(content=human),
    ]
    out = llm.invoke(msg)
    return out.content if isinstance(out, AIMessage) else str(out)


NOTES_SYSTEM = """Produce study notes: overview, key points, definitions, and action items / follow-up questions for deeper reading.
Use markdown. Cite sources using bracket tags from the context."""


def run_study_notes(llm: BaseChatModel, docs: list[Document]) -> str:
    context = _format_context_with_citations(docs)
    msg = [
        SystemMessage(content=NOTES_SYSTEM),
        HumanMessage(content=context),
    ]
    out = llm.invoke(msg)
    return out.content if isinstance(out, AIMessage) else str(out)


def run_with_history(
    llm: BaseChatModel,
    docs: list[Document],
    question: str,
    history_summary: str,
) -> str:
    context = _format_context_with_citations(docs)
    sys = QA_SYSTEM + "\nPrior conversation (for reference only; ground answers in context):\n" + history_summary
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", sys),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})
