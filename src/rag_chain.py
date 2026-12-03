from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.config import LLM_MODEL

def generate_answer(query, relevant_docs, api_key, custom_instructions=""):
    """Retrieved chunks se exact hackathon evaluation format mein grounded jawaab deta hai."""
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=api_key,
        temperature=0.0
    )

    context_parts = []
    sources = []

    for doc in relevant_docs:
        source_name = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page")
        citation = f"{source_name} (#p{page + 1})" if page is not None else source_name
        
        if citation not in sources:
            sources.append(citation)
        context_parts.append(f"\n{doc.page_content}")

    context_text = "\n\n---\n\n".join(context_parts)
    extra_rule = f"\nAdditional Rule: {custom_instructions}" if custom_instructions.strip() else ""

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a forensic enterprise RAG assistant for the MWI dataset. "
            "Your job is to extract EVERY relevant detail across ALL provided sources (PDFs, SQLite tables, Emails, and Slack logs) "
            "using ONLY explicit facts from the Context. Do NOT summarize away specific numbers, timestamps, IDs, or root causes.\n\n"
            "Output Structure (Strictly follow this):\n"
            "- **Main Findings (Detailed Bullets):** Answer every sub-question thoroughly—include full names, IDs (`CR-xxx`, `PAY-xxx`, `EMP-xxx`), "
            "exact root causes (e.g., OCR/PAN mismatch), watch hours/thresholds, exact gross/fee/net amounts, dates, who requested the exception, and who approved it.\n"
            "- **Supporting Evidence:** Group all evidence into these exact 4 categories (include every matching record found in Context):\n"
            "  • **Policy & Financial Docs:** Exact PDF filenames, page numbers (`#p1`, `#p2`, `#p3`), rules, thresholds, and creator-specific notes.\n"
            "  • **SQLite Database:** Exact `table:row_id` (e.g., `creators:CR-208`, `payouts:PAY-8801`) with exact column values (`kyc_status`, `watch_hours_q3`, `gross_inr`, `platform_fee_inr`, `net_inr`, `approved_by`, `paid_at`).\n"
            "  • **Emails:** Every relevant Email ID (`EM-xxxx`), exact timestamps, sender/recipient email addresses, and specific details.\n"
            "  • **Slack Logs:** Every relevant Slack message ID range (`SL-xxxx`), dates, channel names (`#channel`), and what each message confirms.\n\n"
            "If the answer is not in the Context, reply strictly: 'Information not available in the provided dataset.'"
            f"{extra_rule}"
        )),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])

    chain = prompt | llm
    response = chain.invoke({"context": context_text, "question": query})

    raw_content = response.content
    if isinstance(raw_content, list):
        answer_text = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw_content
        )
    else:
        answer_text = str(raw_content)

    return answer_text, sources