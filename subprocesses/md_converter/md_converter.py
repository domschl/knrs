from __future__ import annotations

import os

# Silence verbose progress bar output from huggingface and tqdm
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYSPROGRESS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

# Also programmatically disable them to be extra safe
try:
    import tqdm
    from functools import partialmethod
    tqdm.tqdm.__init__ = partialmethod(tqdm.tqdm.__init__, disable=True)
except Exception:
    pass

try:
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
except Exception:
    pass
import sys
import json
import posixpath
import re
import subprocess
import tempfile
import zipfile
import argparse
import logging
import warnings
import gc
from typing import Any

# Setup logging (to stderr so stdout stays clean for capabilities)
from rich.console import Console
from rich.logging import RichHandler

logging.basicConfig(
    level=logging.INFO if os.environ.get("KNRS_VERBOSE") == "1" else logging.WARNING,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[
        RichHandler(
            console=Console(stderr=True),
            rich_tracebacks=True,
            show_path=False,
            markup=False,
        )
    ],
)
logger = logging.getLogger("md_converter")

DEFAULT_CONFIG: dict[str, str] = {
    "device": "auto"
}

def get_platform_config() -> dict[str, Any]:
    config_file = os.path.expanduser("~/.config/knrs/converter_config_md_converter.json")
    try:
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Error loading platform config: {e}")

    try:
        os.makedirs(os.path.dirname(config_file), exist_ok=True)
        with open(config_file, 'w') as f:
            json.dump(DEFAULT_CONFIG, f, indent=4)
    except Exception as e:
        logger.error(f"Failed to create default config at {config_file}: {e}")

    return DEFAULT_CONFIG.copy()

def _get_device(config_device: str = "auto") -> str:
    import torch
    if config_device and config_device != "auto":
        return config_device

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def _normalize_epub_opf_paths(source_file: str, tmp_epub_path: str) -> bool:
    """
    Create a temporary EPUB copy with the OPF moved to the archive root and all
    relative manifest hrefs normalized.

    Pandoc's EPUB reader joins the OPF directory with manifest hrefs without
    normalizing '..' segments (failing with exit code 64: 'No entry on path:
    OPS/../...'). Moving the OPF to the archive root and normalizing hrefs
    resolves those paths while keeping relative links inside content files intact.
    Returns True if a normalized copy was written, False otherwise.
    """
    try:
        with zipfile.ZipFile(source_file, "r") as zin:
            names = set(zin.namelist())
            if "META-INF/container.xml" not in names:
                return False

            container_xml = zin.read("META-INF/container.xml").decode("utf-8")
            match = re.search(r'full-path\s*=\s*(["\'])([^"\']+)\1', container_xml)
            if not match:
                return False

            opf_path = match.group(2)
            opf_dir = posixpath.dirname(opf_path)
            if not opf_dir or opf_path not in names:
                return False

            opf_data = zin.read(opf_path).decode("utf-8")
            new_opf_path = posixpath.basename(opf_path)
            if new_opf_path in names and new_opf_path != opf_path:
                new_opf_path = f"_normalized_{new_opf_path}"

            def _rewrite_href(m: re.Match[str]) -> str:
                quote, href = m.group(1), m.group(2)
                if (
                    not href
                    or href.startswith(("#", "/"))
                    or "://" in href
                    or href.startswith(("mailto:", "data:"))
                ):
                    return m.group(0)
                norm = posixpath.normpath(posixpath.join(opf_dir, href.replace("\\", "/")))
                return f"href={quote}{norm}{quote}"

            new_opf_data = re.sub(r'href\s*=\s*(["\'])([^"\']+)\1', _rewrite_href, opf_data)
            new_container_xml = (
                container_xml[: match.start(2)]
                + new_opf_path
                + container_xml[match.end(2) :]
            )

            with zipfile.ZipFile(tmp_epub_path, "w") as zout:
                for item in zin.infolist():
                    if item.filename == "META-INF/container.xml":
                        zout.writestr(item, new_container_xml.encode("utf-8"))
                    elif item.filename == opf_path:
                        new_info = zipfile.ZipInfo(new_opf_path, date_time=item.date_time)
                        new_info.compress_type = item.compress_type
                        zout.writestr(new_info, new_opf_data.encode("utf-8"))
                    else:
                        zout.writestr(item, zin.read(item.filename))
            return True
    except Exception as exc:
        logger.warning(f"Failed to normalize EPUB OPF paths: {exc}")
        return False


def _run_pandoc(input_file: str, output_file: str, output_format: str) -> None:
    subprocess.run(
        ["pandoc", input_file, "-t", output_format, "-o", output_file],
        capture_output=True,
        text=True,
        check=True,
    )


def _convert_epub(source_file: str, destination_file: str) -> None:
    target_dir = os.path.dirname(destination_file)
    if target_dir and not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)

    temp_dest = destination_file + ".tmp"
    normalized_epub: str | None = None

    try:
        try:
            _run_pandoc(source_file, temp_dest, "gfm-raw_html")
        except subprocess.CalledProcessError as e:
            if e.returncode != 64:
                raise

            stderr_msg = (e.stderr or "").strip()
            fd, tmp_epub = tempfile.mkstemp(suffix=".epub")
            os.close(fd)
            if not _normalize_epub_opf_paths(source_file, tmp_epub):
                if os.path.exists(tmp_epub):
                    os.remove(tmp_epub)
                raise

            normalized_epub = tmp_epub
            logger.warning(
                f"Pandoc gfm-raw_html failed with exit code 64 ({stderr_msg}); retrying with normalized EPUB OPF paths..."
            )
            _run_pandoc(normalized_epub, temp_dest, "gfm-raw_html")

        os.replace(temp_dest, destination_file)
        logger.info(f"Successfully converted EPUB: {source_file} to {destination_file}")
        sys.exit(0)
    except subprocess.CalledProcessError as e:
        stderr_msg = (e.stderr or "").strip()
        logger.error(f"Pandoc conversion failed: {e}" + (f" ({stderr_msg})" if stderr_msg else ""))
        sys.exit(1)
    except FileNotFoundError:
        logger.error("Error: pandoc is not installed or not in PATH.")
        sys.exit(1)
    finally:
        if os.path.exists(temp_dest):
            os.remove(temp_dest)
        if normalized_epub and os.path.exists(normalized_epub):
            os.remove(normalized_epub)


def convert(source_file: str, destination_file: str) -> None:
    import torch
    
    # Monkey-patch to avoid docling/transformers/accelerate crashes on Intel Arc when querying device memory info
    if hasattr(torch, "xpu"):
        def _patched_mem_get_info(device=None):
            if device is None:
                try:
                    device = torch.xpu.current_device()
                except Exception:
                    device = 0
            try:
                total = torch.xpu.get_device_properties(device).total_memory
            except Exception:
                total = 16 * 1024**3  # Fallback to 16GB
            allocated = torch.xpu.memory_allocated(device)
            free = max(total - allocated, 0)
            return free, total
        torch.xpu.mem_get_info = _patched_mem_get_info

    if hasattr(torch, "cuda") and hasattr(torch, "xpu"):
        # In case some libraries query torch.cuda instead of torch.xpu
        torch.cuda.mem_get_info = torch.xpu.mem_get_info
    from pypdf import PdfReader, PdfWriter
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.pipeline_options import VlmPipelineOptions
    from docling.pipeline.vlm_pipeline import VlmPipeline
    from docling.datamodel.accelerator_options import AcceleratorOptions

    sys.setrecursionlimit(10000)
    
    if not os.path.exists(source_file):
        logger.error(f"Source file does not exist: {source_file}")
        sys.exit(1)
        
    ext = source_file.lower()
    
    if ext.endswith('.epub'):
        _convert_epub(source_file, destination_file)
            
    elif ext.endswith('.pdf'):
        try:
            # Silence specific noisy loggers that spam non-fatal errors or progress
            logging.getLogger("transformers").setLevel(logging.ERROR)
            logging.getLogger("docling.models.inference_engines.vlm.transformers_engine").setLevel(logging.WARNING)
            logging.getLogger("docling.models.inference_engines.vlm.auto_inline_engine").setLevel(logging.WARNING)
            logging.getLogger("httpx").setLevel(logging.WARNING)
            warnings.filterwarnings("ignore", message="The tied weights mapping")
            
            # Use Docling VLM pipeline (defaults to granite_docling_v2_500m in docling>=2.156.0),
            # which natively handles OCR, layout, tables, and math formulas via DocLang.
            pipeline_options = VlmPipelineOptions()
            
            config = get_platform_config()
            device = _get_device(config.get("device", "auto"))
            pipeline_options.accelerator_options = AcceleratorOptions(device=device)
            
            reader = PdfReader(source_file)
            total_pages = len(reader.pages)
            chunk_size = 200
            
            markdown_chunks: list[str] = []
            target_dir = os.path.dirname(destination_file)
            if target_dir and not os.path.exists(target_dir):
                os.makedirs(target_dir, exist_ok=True)
                
            for start_page in range(0, total_pages, chunk_size):
                end_page = min(start_page + chunk_size, total_pages)
                logger.info(f"Processing chunk: pages {start_page + 1} to {end_page} of {total_pages}...")
                
                # Write chunk to temp file in the same directory as source
                temp_pdf_path = f"{source_file}.chunk_{start_page}_{end_page}.pdf"
                writer = PdfWriter()
                for i in range(start_page, end_page):
                    writer.add_page(reader.pages[i])
                    
                with open(temp_pdf_path, "wb") as f_out:
                    writer.write(f_out)
                
                # Process chunk
                converter_instance = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(
                            pipeline_cls=VlmPipeline,
                            pipeline_options=pipeline_options,
                        )
                    }
                )
                try:
                    result = converter_instance.convert(temp_pdf_path)
                    markdown_content: str = result.document.export_to_markdown()
                    markdown_chunks.append(markdown_content)
                    
                    if hasattr(result, 'input') and hasattr(result.input, '_backend'):
                        result.input._backend.unload()
                        
                finally:
                    # Clean up temp file and force garbage collection
                    if os.path.exists(temp_pdf_path):
                        os.remove(temp_pdf_path)
                    del converter_instance
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    elif hasattr(torch, "xpu") and torch.xpu.is_available():
                        torch.xpu.empty_cache()

            # Write combined result atomically
            temp_dest = destination_file + ".tmp"
            with open(temp_dest, 'w', encoding='utf-8') as f:
                f.write("\n\n".join(markdown_chunks))
            os.replace(temp_dest, destination_file)
                
            logger.info(f"Successfully converted document: {source_file} to {destination_file}")
            sys.exit(0)
            
        except Exception as e:
            logger.error(f"Docling conversion failed: {e}")
            sys.exit(1)
    else:
        logger.error(f"Error: Unsupported file extension for {source_file}. Only .pdf and .epub are supported.")
        sys.exit(1)

def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDF/EPUB to Markdown (Unified)")
    parser.add_argument("source", nargs="?", help="Path to the source file (e.g. .pdf, .epub)")
    parser.add_argument("destination", nargs="?", help="Path to the destination Markdown file")
    parser.add_argument("--capabilities", action="store_true", help="Print backend capabilities as JSON")
    
    args = parser.parse_args()

    if args.capabilities:
        cap: dict[str, Any] = {
            "name": "md_converter",
            "type": "converter",
            "config_file": "converter_config_md_converter.json",
            "platform": "any",
            "validated_models": ["pandoc", "docling"],
            "available_models": ["pandoc", "docling"],
            "parameters": {
                "device": {"type": "str"}
            },
        }
        print(json.dumps(cap))
        sys.exit(0)

    if not args.source or not args.destination:
        parser.error("source and destination are required unless --capabilities is passed")

    config = get_platform_config()
    device = _get_device(config.get("device", "auto"))
    logger.info("Using device: %s", device)
    convert(args.source, args.destination)

if __name__ == "__main__":
    main()
