"""Generate a plain-English ARC Testnet deployment and run report as DOCX."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
EXPORTS_DIR = ROOT / "artifacts" / "rizemind_local_chain" / "exports" / "rizemind-arc-testnet"
FORGE_BROADCAST = ROOT / "rizemind-carbon-blueprint" / "forge" / "broadcast"
OUTPUT_PATH = ROOT / "presentations" / "arc_testnet_deployment_and_run_report.docx"
EXPLORER = "https://testnet.arcscan.app"

NAVY = "102A43"
BLUE = "2563EB"
MUTED = "52616B"
LIGHT_BLUE = "EAF2FF"
LIGHT_GRAY = "F3F4F6"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def latest_run_dir() -> Path:
    runs = [path for path in EXPORTS_DIR.iterdir() if path.is_dir()]
    if not runs:
        raise FileNotFoundError(f"No ARC Testnet run exports found in {EXPORTS_DIR}")
    return max(runs, key=lambda path: path.name)


def deployment_contracts() -> list[dict[str, str]]:
    sources = [
        ("SelectorFactory", "SelectorFactory.s.sol", "Selects and manages the trainer-selection contracts."),
        ("AlwaysSampled", "AlwaysSampled.s.sol", "A selector option that includes every eligible trainer."),
        ("RandomSampling", "RandomSampling.s.sol", "A selector option that randomly chooses eligible trainers."),
        ("SwarmV1Factory", "SwarmV1Factory.s.sol", "Creates a separate Swarm contract for each federated-learning job."),
    ]
    contracts: list[dict[str, str]] = []
    for label, script_name, purpose in sources:
        path = FORGE_BROADCAST / script_name / "5042002" / "run-latest.json"
        data = load_json(path)
        match = next(
            (
                transaction
                for transaction in data["transactions"]
                if transaction.get("contractName") == label and transaction.get("contractAddress")
            ),
            None,
        )
        if match is None:
            raise ValueError(f"Could not find {label} in {path}")
        contracts.append(
            {
                "name": label,
                "address": match["contractAddress"],
                "transaction": match["hash"],
                "purpose": purpose,
            }
        )
    return contracts


def add_hyperlink(paragraph, text: str, url: str) -> None:
    hyperlink = OxmlElement("w:hyperlink")
    relationship_id = paragraph.part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), BLUE)
    properties.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.append(underline)
    run.append(properties)
    text_element = OxmlElement("w:t")
    text_element.text = text
    run.append(text_element)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def shade(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        shade(cell, NAVY)
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = value
            if len(rows) % 2 == 0:
                shade(cells[index], LIGHT_GRAY)


def add_link_row(table, row_index: int, name: str, address: str, purpose: str, tx_hash: str) -> None:
    cells = table.add_row().cells
    cells[0].text = name
    address_paragraph = cells[1].paragraphs[0]
    add_hyperlink(address_paragraph, address, f"{EXPLORER}/address/{address}")
    cells[2].text = purpose
    tx_paragraph = cells[3].paragraphs[0]
    add_hyperlink(tx_paragraph, "View deployment", f"{EXPLORER}/tx/{tx_hash}")
    if row_index % 2 == 0:
        for cell in cells:
            shade(cell, LIGHT_GRAY)


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)

    styles = document.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos")
    styles["Normal"].font.size = Pt(10)
    styles["Normal"].font.color.rgb = RGBColor.from_string(NAVY)
    for style_name, size in [("Title", 24), ("Heading 1", 15), ("Heading 2", 11)]:
        style = styles[style_name]
        style.font.name = "Aptos Display"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos Display")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(NAVY)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("ARC Testnet deployment and federated-learning run report | Testnet only")
    footer.runs[0].font.size = Pt(8)
    footer.runs[0].font.color.rgb = RGBColor.from_string(MUTED)


def add_summary_card(document: Document, label: str, value: str, detail: str) -> None:
    table = document.add_table(rows=1, cols=1)
    table.style = "Light Shading Accent 1"
    cell = table.cell(0, 0)
    shade(cell, LIGHT_BLUE)
    heading = cell.paragraphs[0]
    heading.add_run(label.upper()).bold = True
    heading.runs[0].font.size = Pt(8)
    heading.runs[0].font.color.rgb = RGBColor.from_string(MUTED)
    value_p = cell.add_paragraph()
    value_run = value_p.add_run(value)
    value_run.bold = True
    value_run.font.size = Pt(18)
    value_run.font.color.rgb = RGBColor.from_string(BLUE)
    detail_p = cell.add_paragraph(detail)
    detail_p.runs[0].font.size = Pt(9)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def main() -> None:
    run_dir = latest_run_dir()
    summary = load_json(run_dir / "run_summary.json")
    audit = load_json(run_dir / "rizemind_audit.json")
    training_config = load_json(run_dir / "training_config.json")
    blockchain = audit["blockchain"]
    contribution_rounds = audit["contribution_rounds"]
    contracts = deployment_contracts()

    document = Document()
    configure_document(document)

    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("ARC Testnet Deployment & Run Report")
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run(
        "RizeMind-enabled federated XGBoost | Public testnet evidence | "
        f"Generated {datetime.now(timezone.utc).strftime('%d %B %Y')}"
    )
    subtitle_run.font.size = Pt(10)
    subtitle_run.font.color.rgb = RGBColor.from_string(MUTED)

    document.add_paragraph(
        "This report records a federated-learning experiment connected to ARC Testnet. "
        "It is a testnet deployment, so it demonstrates technical integration and public transaction evidence."
    )

    document.add_heading("1. Executive Summary", level=1)
    add_summary_card(
        document,
        "Network",
        "ARC Testnet",
        f"Chain ID {blockchain['chain_id']} | 4 trainers and 1 aggregator",
    )
    add_summary_card(
        document,
        "Training Result",
        f"{summary['rounds_completed']} rounds",
        "Early stopping was enabled and ended the run before the maximum number of rounds.",
    )
    add_summary_card(
        document,
        "On-chain Evidence",
        f"{len(contribution_rounds)} contribution rounds",
        f"{len(contribution_rounds) * 2} recorded lifecycle transactions: reward distribution and next-round advance.",
    )

    document.add_heading("2. What Was Deployed", level=1)
    document.add_paragraph(
        "The following contracts were deployed on ARC Testnet. Each address is public and can be opened in the ARC explorer. "
        "These contracts provide the blockchain coordination layer for the federated-learning workflow."
    )
    table = document.add_table(rows=1, cols=4)
    table.style = "Light Shading Accent 1"
    for index, header in enumerate(["Contract", "Public address", "What it does", "Proof"]):
        cell = table.rows[0].cells[index]
        cell.text = header
        shade(cell, NAVY)
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    for index, contract in enumerate(contracts):
        add_link_row(
            table,
            index,
            contract["name"],
            contract["address"],
            contract["purpose"],
            contract["transaction"],
        )

    document.add_paragraph(
        "For this specific training job, the factory created a separate Swarm contract. "
        "The Swarm is the contract that keeps the training-round state and records the contribution and reward actions."
    )
    swarm = blockchain["swarm_address"]
    swarm_paragraph = document.add_paragraph()
    swarm_paragraph.add_run("Training Swarm address: ").bold = True
    add_hyperlink(swarm_paragraph, swarm, f"{EXPLORER}/address/{swarm}")

    document.add_heading("3. What Happened in This Run", level=1)
    final_test = summary["final_test"]
    add_table(
        document,
        ["Item", "Result", "Simple meaning"],
        [
            ["Participants", "4 trainer nodes + 1 aggregator", "Four parties trained locally. One aggregator coordinated the global model."],
            ["Maximum rounds", str(training_config["num_rounds_configured"]), "The run could continue up to this number."],
            ["Completed rounds", str(summary["rounds_completed"]), "The run finished earlier because early stopping was active."],
            ["Local epochs", str(training_config["local_epochs"]), "Each trainer performed this many local training passes before sending its update."],
            ["Final test accuracy", f"{final_test['test_accuracy']:.2%}", "The final model made correct predictions for this share of the test data."],
            ["Final macro F1", f"{final_test['test_f1_macro']:.2%}", "A balanced quality score across all carbon-credit classes."],
        ],
    )

    document.add_heading("4. Public Transaction Evidence", level=1)
    document.add_paragraph(
        "For each recorded contribution round, the system created two blockchain actions: first it distributed the contribution-based reward, then it advanced the Swarm to the next round. "
        "The complete list of transaction hashes is available in the run audit file."
    )
    evidence_table = document.add_table(rows=1, cols=3)
    evidence_table.style = "Light Shading Accent 1"
    for index, header in enumerate(["Recorded rounds", "Distribution transactions", "Next-round transactions"]):
        cell = evidence_table.rows[0].cells[index]
        cell.text = header
        shade(cell, NAVY)
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    row = evidence_table.add_row().cells
    row[0].text = str(len(contribution_rounds))
    first_distribute = contribution_rounds[0]["distribute_tx_hash"]
    first_next_round = contribution_rounds[0]["next_round_tx_hash"]
    add_hyperlink(row[1].paragraphs[0], "Open an example", f"{EXPLORER}/tx/{first_distribute}")
    add_hyperlink(row[2].paragraphs[0], "Open an example", f"{EXPLORER}/tx/{first_next_round}")

    document.add_heading("5. Cost and Speed: How to Read the Numbers", level=1)
    document.add_paragraph(
        "The initial deployment of the core contracts used approximately 0.184812 testnet USDC for gas. "
        "This is only the initial deployment cost. It does not include the Swarm created for a run or the per-round blockchain transactions."
    )
    document.add_paragraph(
        "The current audit records public transaction hashes, which prove that the blockchain actions happened. "
        "It does not record the exact time between transaction submission and confirmation. Therefore, an exact average confirmation time should not be published from this file alone."
    )
    document.add_paragraph(
        "For a social post, the safe statement is: the integration completed 19 recorded on-chain contribution rounds, with two public contract actions per recorded round. "
        "Do not describe the total training time as blockchain speed, because it also includes local XGBoost training and communication between the federated nodes."
    )

    document.add_heading("6. Addresses Involved in the Run", level=1)
    participants = [["Aggregator", blockchain["aggregator_address"]]] + [
        [f"Trainer {index}", address]
        for index, address in enumerate(blockchain["trainer_addresses"], start=1)
    ]
    table = document.add_table(rows=1, cols=2)
    table.style = "Light Shading Accent 1"
    for index, header in enumerate(["Role", "Public address"]):
        cell = table.rows[0].cells[index]
        cell.text = header
        shade(cell, NAVY)
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    for row_index, (role, address) in enumerate(participants):
        cells = table.add_row().cells
        cells[0].text = role
        add_hyperlink(cells[1].paragraphs[0], address, f"{EXPLORER}/address/{address}")
        if row_index % 2 == 0:
            for cell in cells:
                shade(cell, LIGHT_GRAY)

    document.add_heading("7. Scope and Next Measurement", level=1)
    document.add_paragraph(
        "This was an ARC Testnet validation, not a production deployment. The report shows that the smart-contract layer, federated-learning workflow, contribution calculation, and public transaction trail are connected and working together."
    )
    document.add_paragraph(
        "For a future performance report, record the time immediately before sending each transaction and immediately after its receipt arrives. "
        "That will provide an exact average confirmation time and an exact gas-cost total for each complete training run."
    )

    source_note = document.add_paragraph()
    source_note.add_run("Source files: ").bold = True
    source_note.add_run(
        f"{run_dir.relative_to(ROOT)}\\run_summary.json, "
        f"{run_dir.relative_to(ROOT)}\\rizemind_audit.json, and Forge deployment receipts for chain 5042002."
    )
    source_note.runs[-1].font.size = Pt(8)
    source_note.runs[-1].font.color.rgb = RGBColor.from_string(MUTED)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT_PATH)
    print(f"Created {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
