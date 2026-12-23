#!/usr/bin/env python3
"""Local-first EvidencePilot Legal matter dashboard."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Legal processing must use locally cached Hugging Face models only.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / '.env', override=False)
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evidencepilot.document_registry import DocumentRegistry, PDFValidationError
from evidencepilot.legal_matter_registry import MatterRegistry
from evidencepilot.legal_document_processing import LegalDocumentProcessingService
from evidencepilot.legal_chunk_quality import LegalChunkQualityService
from evidencepilot.legal_indexing import LegalDocumentIndexingService
from evidencepilot.legal_indexing_ui import render_legal_indexing
from evidencepilot.legal_quality_ui import render_quality_assessment
from evidencepilot.legal_retrieval import LegalRetrievalServiceManager
from evidencepilot.legal_retrieval_ui import render_legal_search
from evidencepilot.legal_answer_generation import LocalLegalAnswerGenerator
from evidencepilot.gemini_answer_generation import GeminiLegalAnswerGenerator

LEGAL_PARSER_BACKEND = os.environ.get("EVIDENCEPILOT_LEGAL_PARSER", "docling").strip().casefold()

MATTER_TYPES = [
    "civil",
    "property",
    "criminal",
    "family",
    "commercial",
    "consumer",
    "employment",
    "other",
]


@st.cache_resource(show_spinner=False)
def get_matter_registry() -> MatterRegistry:
    return MatterRegistry(PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_document_registry(workspace_id: str) -> DocumentRegistry:
    return DocumentRegistry(
        project_root=PROJECT_ROOT,
        workspace_id=workspace_id,
        max_file_size_mb=50,
    )


@st.cache_resource(show_spinner=False)
def get_processing_service(workspace_id: str) -> LegalDocumentProcessingService:
    return LegalDocumentProcessingService(
        PROJECT_ROOT, workspace_id, parser_backend=LEGAL_PARSER_BACKEND
    )


@st.cache_resource(show_spinner=False)
def get_quality_service(workspace_id: str) -> LegalChunkQualityService:
    return LegalChunkQualityService(PROJECT_ROOT, workspace_id)


@st.cache_resource(show_spinner=False)
def get_legal_indexing_service(workspace_id: str) -> LegalDocumentIndexingService:
    return LegalDocumentIndexingService(
        PROJECT_ROOT,
        workspace_id,
        quality_service=get_quality_service(workspace_id),
    )


@st.cache_resource(show_spinner=False)
def get_legal_retrieval_manager() -> LegalRetrievalServiceManager:
    return LegalRetrievalServiceManager(PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_legal_answer_generator() -> LocalLegalAnswerGenerator:
    return LocalLegalAnswerGenerator(model="phi4-mini:3.8b")


@st.cache_resource(show_spinner=False)
def get_gemini_answer_generator() -> GeminiLegalAnswerGenerator:
    return GeminiLegalAnswerGenerator()


def _matter_label(matter: dict) -> str:
    reference = f" · {matter['reference_number']}" if matter.get("reference_number") else ""
    return f"{matter['title']} · {matter['matter_type']}{reference}"


def render_create_matter(registry: MatterRegistry) -> None:
    with st.sidebar:
        st.header("Create a matter")
        with st.form("legal_create_matter", clear_on_submit=True):
            title = st.text_input("Matter title", max_chars=200)
            matter_type = st.selectbox("Matter type", MATTER_TYPES)
            reference = st.text_input("Reference number (optional)", max_chars=128)
            description = st.text_area("Description (optional)", max_chars=2000)
            submitted = st.form_submit_button("Create matter", type="primary")

        if submitted:
            try:
                matter = registry.create_matter(
                    title=title,
                    matter_type=matter_type,
                    reference_number=reference or None,
                    description=description or None,
                )
            except (TypeError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.session_state["legal_selected_matter_id"] = matter["matter_id"]
                st.session_state["legal_matter_selector"] = matter["matter_id"]
                st.success("Matter created.")
                st.rerun()


def render_documents(matter: dict, retrieval_manager: LegalRetrievalServiceManager) -> None:
    st.subheader("Documents")
    if matter["status"] == "archived":
        st.info("This matter is archived. Reopen it before adding documents.")
    else:
        # Keep the uploader outside a form so its selected files trigger a rerun.
        # Inside a form, uploads are held client-side until submission, while the
        # server-side `disabled=not uploads` check still sees an empty list.
        version_key = f"legal_upload_version_{matter['matter_id']}"
        upload_key = f"legal_pdf_upload_{matter['matter_id']}_{st.session_state.get(version_key, 0)}"
        uploads = st.file_uploader(
            "Upload case PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            max_upload_size=50,
            key=upload_key,
            help="PDFs up to 50 MB each. Originals are preserved unchanged.",
        )

        if st.button(
            "Validate and register PDFs",
            type="primary",
            disabled=not uploads,
            key=f"legal_register_pdfs_{matter['matter_id']}",
        ):
            document_registry = get_document_registry(matter["workspace_id"])
            all_processed = True
            for upload in uploads:
                try:
                    result = document_registry.register_pdf(
                        data=upload.getvalue(),
                        original_filename=upload.name,
                    )
                except PDFValidationError as exc:
                    all_processed = False
                    st.error(f"{upload.name}: {exc}")
                except Exception as exc:
                    all_processed = False
                    st.error(f"{upload.name}: registration failed ({type(exc).__name__}).")
                else:
                    document = result["document"]
                    if result["is_duplicate"]:
                        st.info(f"{upload.name}: duplicate of an already registered PDF.")
                    else:
                        st.success(
                            f"{upload.name}: validated and registered "
                            f"({document['page_count']} pages)."
                        )
                    for warning in result.get("warnings", []):
                        st.warning(f"{upload.name}: {warning}")

            # Clear the uploader after successful processing; keep failed files
            # selected so the user can inspect the error and retry if appropriate.
            if all_processed:
                st.session_state[version_key] = st.session_state.get(version_key, 0) + 1
                st.rerun()

    try:
        records = get_document_registry(matter["workspace_id"]).list_documents()
    except Exception as exc:
        st.error(f"Could not read this matter's document registry: {type(exc).__name__}.")
        return

    if not records:
        st.info("No documents have been registered for this matter yet.")
        return

    st.dataframe(
        [
            {
                "Filename": row["original_filename"],
                "Pages": row["page_count"],
                "Registration status": row["status"],
                "Low-text pages": row["pages_with_little_or_no_text"],
                "Uploaded (UTC)": row["uploaded_at_utc"],
            }
            for row in records
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption("Original PDFs remain unchanged and are stored in this matter workspace.")
    render_processing(matter, records, retrieval_manager)
    render_legal_search(
        st, matter, retrieval_manager.use,
        get_legal_answer_generator, get_gemini_answer_generator,
    )


def render_processing(
    matter: dict, records: list[dict], retrieval_manager: LegalRetrievalServiceManager
) -> None:
    st.divider()
    st.subheader("Extract and prepare documents")
    st.caption(
        f"Parser: {LEGAL_PARSER_BACKEND.title()}. Extraction and chunk preparation run locally. "
        "OCR is not enabled yet; low-text pages will be flagged for review. "
        "No embeddings or search indexing are performed in this milestone."
    )
    if not records:
        st.info("Register a PDF before starting document processing.")
        return

    document_by_id = {row["document_id"]: row for row in records}
    document_ids = list(document_by_id)
    selected_document_id = st.selectbox(
        "Select a registered PDF",
        options=document_ids,
        format_func=lambda document_id: document_by_id[document_id]["original_filename"],
        key=f"legal_process_document_{matter['matter_id']}",
    )
    processor = get_processing_service(matter["workspace_id"])

    if matter["status"] == "open" and st.button(
        "Extract and prepare chunks",
        type="primary",
        key=f"legal_process_button_{matter['matter_id']}_{selected_document_id}",
    ):
        try:
            with st.spinner("Extracting PDF pages and preparing reviewable chunks..."):
                result = processor.process_document(selected_document_id)
        except Exception as exc:
            st.error(f"Document processing failed: {type(exc).__name__}: {exc}")
        else:
            st.success("Extraction and chunk preparation completed.")
            extraction = result["extraction"]
            preparation = result["preparation"]
            columns = st.columns(4)
            columns[0].metric("Pages", extraction.get("page_count", 0))
            columns[1].metric("Extracted chunks", extraction.get("chunk_count", 0))
            columns[2].metric("Prepared chunks", preparation.get("indexable_chunk_count", 0))
            columns[3].metric("Quarantined", preparation.get("quarantined_chunk_count", 0))
            st.write(f"Extraction status: **{extraction['status']}**")
            st.write(f"Preparation status: **{preparation['status']}**")
            if result["already_extracted"] or result["already_prepared"]:
                st.info("A matching successful processing run was reused where possible.")
            if result["pages_flagged_for_review"]:
                pages = ", ".join(map(str, result["pages_flagged_for_review"]))
                st.warning(
                    f"Pages {pages} contain little or no extractable text. OCR is not enabled; "
                    "inspect these pages before relying on their contents."
                )
            for warning in result["warnings"]:
                st.warning(warning)
            st.info(
                "Prepared chunks receive automated quality assessment. Blocking page-level extraction "
                "findings also flag affected chunks; visual-only findings remain warnings. Auto-cleared "
                "chunks are eligible for indexing; flagged chunks stay out until a reviewer explicitly "
                "keeps them searchable or quarantines them."
            )

    runs = processor.list_runs(selected_document_id)
    successful_extractions = [
        run for run in runs["extractions"]
        if run["status"] in {"completed", "completed_with_warnings"}
    ]
    successful_preparations = [
        run for run in runs["preparations"]
        if run["status"] in {"completed", "completed_with_warnings"}
    ]
    latest_preparation = successful_preparations[0] if successful_preparations else None
    latest_extraction = successful_extractions[0] if successful_extractions else None

    if latest_extraction:
        with st.expander("Inspect extracted page text", expanded=False):
            try:
                previews = processor.page_previews(
                    selected_document_id, latest_extraction["extraction_run_id"]
                )
            except Exception as exc:
                st.warning(f"Could not load extraction preview: {type(exc).__name__}: {exc}")
            else:
                for page in previews:
                    with st.expander(
                        f"Page {page['page_number']} · {page['char_count']} characters",
                        expanded=False,
                    ):
                        if page["text"].strip():
                            st.text(page["text"][:4000])
                            if len(page["text"]) > 4000:
                                st.caption("Preview limited to the first 4,000 characters.")
                        else:
                            st.warning("No text was extracted from this page.")

    if latest_preparation:
        st.caption(
            "Latest preparation: "
            f"{latest_preparation['status']} · "
            f"{latest_preparation.get('indexable_chunk_count') or 0} reviewable candidates · "
            f"{latest_preparation.get('quarantined_chunk_count') or 0} quarantined"
        )
        quality_service = get_quality_service(matter["workspace_id"])
        render_quality_assessment(st, quality_service, latest_preparation)
        render_legal_indexing(
            st,
            matter,
            selected_document_id,
            latest_preparation,
            quality_service,
            get_legal_indexing_service(matter["workspace_id"]),
            indexing_context_factory=retrieval_manager.indexing,
        )


def main() -> None:
    st.set_page_config(page_title="EvidencePilot Legal", page_icon="⚖️", layout="wide")
    st.title("⚖️ EvidencePilot Legal")
    st.caption("Private, matter-centred document workspace — initial prototype")
    st.warning(
        "Prototype notice: matter metadata and PDFs are currently stored locally without "
        "application-level encryption or user authentication. Do not upload real "
        "confidential client documents yet."
    )

    registry = get_matter_registry()
    render_create_matter(registry)

    with st.sidebar:
        st.divider()
        show_archived = st.checkbox("Show archived matters", value=False)

    matters = registry.list_matters(include_archived=show_archived)
    if not matters:
        st.info("No matters match this filter. Create a matter or show archived matters.")
        return

    matters_by_id = {matter["matter_id"]: matter for matter in matters}
    matter_ids = list(matters_by_id)
    selected_id = st.session_state.get(
        "legal_matter_selector", st.session_state.get("legal_selected_matter_id")
    )
    selected_index = matter_ids.index(selected_id) if selected_id in matters_by_id else 0
    selected_id = st.selectbox(
        "Select matter",
        options=matter_ids,
        index=selected_index,
        format_func=lambda matter_id: _matter_label(matters_by_id[matter_id]),
        key="legal_matter_selector",
    )
    st.session_state["legal_selected_matter_id"] = selected_id
    matter = matters_by_id[selected_id]

    st.header(matter["title"])
    col1, col2, col3 = st.columns(3)
    col1.metric("Matter type", matter["matter_type"].title())
    col2.metric("Status", matter["status"].title())
    col3.metric("Reference", matter.get("reference_number") or "Not provided")
    if matter.get("description"):
        st.write(matter["description"])

    action = "Archive matter" if matter["status"] == "open" else "Reopen matter"
    if st.button(action, key=f"legal_status_{matter['matter_id']}"):
        new_status = "archived" if matter["status"] == "open" else "open"
        registry.set_status(matter["matter_id"], new_status)
        st.rerun()

    st.divider()
    render_documents(matter, get_legal_retrieval_manager())


if __name__ == "__main__":
    main()
