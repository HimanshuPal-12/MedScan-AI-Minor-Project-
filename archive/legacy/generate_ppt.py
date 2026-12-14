"""Generate MedScan AI presentation from UPES template - Clean version."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from lxml import etree
import copy, os

TEMPLATE = r'C:\Minor Dataset\Project Presentation Template.pptx'
OUTPUT = r'C:\Minor Dataset\Research Paper\MedScan_AI_Presentation.pptx'
IMG = r'C:\Minor Dataset\New Training'

# Colors from template
BLUE = RGBColor(0x46, 0xB0, 0xFA)
RED = RGBColor(0xFF, 0x00, 0x00)
ORANGE = RGBColor(0xFF, 0x7F, 0x00)
PURPLE = RGBColor(0xAE, 0x36, 0xFF)
BLACK = RGBColor(0x33, 0x33, 0x33)
DARK = RGBColor(0x44, 0x44, 0x44)
TEAL = RGBColor(0x00, 0x79, 0x6B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LGRAY = RGBColor(0xE8, 0xF5, 0xE9)

# Build fresh from blank - no template slide deletion issues
prs = Presentation(TEMPLATE)
blank_layout = prs.slide_layouts[2]

# Delete ALL existing slides (we rebuild from scratch using blank layout + template background)
while len(prs.slides._sldIdLst) > 0:
    rId = prs.slides._sldIdLst[0].get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
    prs.part.drop_rel(rId)
    prs.slides._sldIdLst.remove(prs.slides._sldIdLst[0])

# ========== HELPER FUNCTIONS ==========

def new_slide(title_text=None):
    slide = prs.slides.add_slide(blank_layout)
    if title_text:
        txBox = slide.shapes.add_textbox(Emu(457200), Emu(100000), Emu(11277600), Emu(685800))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title_text
        r.font.name = "Arial"
        r.font.size = Pt(32)
        r.font.bold = True
        r.font.color.rgb = BLUE
    return slide

def add_text(slide, left, top, width, height, texts, default_sz=14):
    txBox = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(texts):
        if isinstance(item, str):
            txt, color, bold, sz = item, BLACK, False, default_sz
        else:
            txt = item[0]
            color = item[1] if len(item) > 1 else BLACK
            bold = item[2] if len(item) > 2 else False
            sz = item[3] if len(item) > 3 else default_sz
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(2)
        r = p.add_run()
        r.text = txt
        r.font.name = "Arial"
        r.font.size = Pt(sz)
        r.font.bold = bold
        r.font.color.rgb = color
    return txBox

def add_bullets(slide, left, top, width, height, heading, bullets, hcolor=PURPLE, sz=12):
    txBox = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.space_after = Pt(4)
    r = p.add_run()
    r.text = heading
    r.font.name = "Arial"
    r.font.size = Pt(sz + 2)
    r.font.bold = True
    r.font.color.rgb = hcolor
    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(2)
        r = p.add_run()
        r.text = f"  \u2022 {b}"
        r.font.name = "Arial"
        r.font.size = Pt(sz)
        r.font.color.rgb = DARK
    return txBox

def add_table(slide, left, top, width, height, headers, rows):
    tbl = slide.shapes.add_table(len(rows)+1, len(headers), Emu(left), Emu(top), Emu(width), Emu(height))
    table = tbl.table
    for i, h in enumerate(headers):
        c = table.cell(0, i)
        c.text = h
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for r in p.runs:
                r.font.name = "Arial"; r.font.size = Pt(10); r.font.bold = True; r.font.color.rgb = WHITE
        c.fill.solid(); c.fill.fore_color.rgb = TEAL
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            c = table.cell(ri+1, ci)
            c.text = str(val)
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.name = "Arial"; r.font.size = Pt(9); r.font.color.rgb = BLACK
            if ri % 2 == 0:
                c.fill.solid(); c.fill.fore_color.rgb = LGRAY

def add_img(slide, path, left, top, width, height=None):
    if os.path.exists(path):
        args = [path, Emu(left), Emu(top), Emu(width)]
        if height: args.append(Emu(height))
        slide.shapes.add_picture(*args)

# =============================================
# SLIDE 1: Title Slide
# =============================================
s = new_slide()
# Blue accent bar at top-right
rect = s.shapes.add_shape(1, Emu(10668000), Emu(150000), Emu(1381246), Emu(682906))
rect.fill.solid(); rect.fill.fore_color.rgb = BLUE
rect.line.fill.background()

# Project type
add_text(s, 2756262, 800000, 6701245, 923330, [
    ("Minor Project", WHITE, True, 48),
], 48)
# Title
add_text(s, 1200000, 2000000, 10000000, 1200000, [
    ("Title: ", DARK, True, 16),
    ("Selective Medical Image Diagnosis Using Uncertainty-Aware Deep Learning for Safer Clinical Decision Support", BLACK, False, 15),
], 15)
# Presented by
add_text(s, 800000, 3600000, 5000000, 2500000, [
    ("Presented by:", DARK, True, 13),
    ("500125939 - Himanshu Pal", BLACK, False, 12),
    ("500125601 - Jasleen Kaur", BLACK, False, 12),
    ("500125548 - Bhavya Singh", BLACK, False, 12),
    ("500124217 - Umesh Mamgai", BLACK, False, 12),
], 12)
# Mentor
add_text(s, 7000000, 3600000, 4500000, 1200000, [
    ("Mentored By:", DARK, True, 13),
    ("Dr. Sonam Saluja", BLACK, False, 13),
], 13)
# Dept info
add_text(s, 800000, 5800000, 10000000, 600000, [
    ("Department of Computer Science and Engineering, UPES Dehradun", DARK, False, 10),
], 10)

# =============================================
# SLIDE 2: Content
# =============================================
s = new_slide("Content")
toc = ["Introduction", "Literature Review", "Objectives", "Methodology",
       "Working Model", "Results", "Conclusion", "References"]
items = [(t, PURPLE, False, 20) for t in toc]
add_text(s, 3200000, 1100000, 7500000, 5000000, items, 20)
add_text(s, 500000, 1100000, 2500000, 3000000, [
    ("Colour Code:", BLACK, True, 11),
    ("Synopsis:  Red", RED, False, 11),
    ("Mid term:  Orange", ORANGE, False, 11),
    ("End Term:  Purple", PURPLE, False, 11),
], 11)

# =============================================
# SLIDE 3: Introduction
# =============================================
s = new_slide("Introduction")
add_bullets(s, 350000, 950000, 5400000, 2100000,
    "Technical Background", [
        "Medical AI system for 4 imaging domains",
        "DenseNet121 CNN with MC Dropout (T=20 passes)",
        "Selective prediction: accept or refer to expert",
        "Grad-CAM visual explanations for trust",
    ], PURPLE, 11)
add_bullets(s, 6000000, 950000, 5700000, 2100000,
    "Motivation & Problem Statement", [
        "Neural networks give overconfident wrong predictions",
        "Silent failures = direct threat to patient safety",
        "Current AI has no 'I don't know' mechanism",
        "Need: uncertainty-aware clinical decision support",
    ], RED, 11)
add_bullets(s, 350000, 3300000, 5400000, 3200000,
    "Diseases & Datasets", [
        "Brain Tumor (BT): 4-class MRI | 7,023 images",
        "Chest X-Ray (CX): Binary | CheXpert | 15,200 images",
        "Diabetic Retinopathy (DR): Binary | APTOS | 3,662 images",
        "Breast Cancer (BC): Binary | IDC Histopath | 16,000 images",
    ], RED, 11)
add_bullets(s, 6000000, 3300000, 5700000, 3200000,
    "Algorithms & Techniques", [
        "DenseNet121: dense connections, feature reuse",
        "MC Dropout: Bayesian uncertainty via 20 passes",
        "GradientBoosting: 24-feature image validator",
        "Grad-CAM: heatmaps on denseblock4",
        "Selective Prediction: threshold-based referral",
    ], RED, 11)

# =============================================
# SLIDE 4: Literature Review
# =============================================
s = new_slide("Literature Review")
add_bullets(s, 350000, 950000, 11000000, 1600000,
    "Base Paper: Lambert et al. (2024) - Trustworthy Clinical AI Solutions", [
        "Comprehensive review of 218 papers on UQ in medical imaging",
        "MC Dropout = most practical Bayesian approximation for production networks",
        "Selective prediction recovers near-perfect accuracy at practical coverage levels",
        "Called for integration of explainability + uncertainty (our system delivers this)",
    ], RED, 11)
add_text(s, 350000, 2700000, 11000000, 400000, [("SWOT Analysis", RED, True, 16)], 16)
add_table(s, 350000, 3100000, 11200000, 3200000,
    ["Strengths", "Weaknesses", "Opportunities", "Threats"],
    [
        ["Unified 4-disease architecture", "20-pass inference (~1s/image)", "Conformal Prediction", "Domain shift risk"],
        ["~100% image validation accuracy", "Empirical thresholds (no guarantees)", "Evidential DL (single-pass UQ)", "CheXpert label noise"],
        ["Grad-CAM explainability", "No epistemic/aleatoric split", "Active learning pipeline", "Regulatory barriers"],
        ["Selective prediction safety", "PDF-only output format", "ONNX export for speed", "Scanner/demographic variation"],
    ]
)

# =============================================
# SLIDE 5: Objectives
# =============================================
s = new_slide("Objectives")
add_bullets(s, 350000, 950000, 11000000, 1800000,
    "Main Objective", [
        "Build a unified, uncertainty-aware medical imaging diagnostic framework that automatically accepts confident predictions and refers uncertain cases to human experts for clinical safety",
    ], RED, 13)
add_bullets(s, 350000, 2600000, 11000000, 3800000,
    "Sub Objectives", [
        "Train DenseNet121 models for 4 diseases: BT (4-class), CX, DR, BC (binary)",
        "Implement MC Dropout (T=20, p=0.5) for calibrated uncertainty estimation",
        "Build selective prediction with per-disease thresholds targeting >= 95% accuracy",
        "Integrate Grad-CAM spatial explanations for clinician interpretability",
        "Train GradientBoosting classifier for cross-modality image validation (~100%)",
        "Deploy as Streamlit web application with automated PDF diagnostic reports",
    ], PURPLE, 13)

# =============================================
# SLIDE 6: Methodology
# =============================================
s = new_slide("Methodology")
add_bullets(s, 350000, 950000, 5200000, 2200000,
    "Training Configuration", [
        "DenseNet121 (ImageNet pretrained)",
        "All layers unfrozen (full fine-tuning)",
        "Adam optimizer, lr = 1e-4",
        "Weighted CrossEntropyLoss",
        "ReduceLROnPlateau (factor=0.5, patience=3)",
        "25 epochs per disease, best model saved",
        "GPU: NVIDIA RTX 4050 (6GB VRAM)",
    ], RED, 11)
add_bullets(s, 6100000, 950000, 5600000, 2200000,
    "MC Dropout Inference (T=20)", [
        "Insert Dropout(p=0.5) before classifier",
        "BatchNorm: eval mode (running stats)",
        "Dropout: train mode (stochastic masks)",
        "20 forward passes per image",
        "p(x) = (1/T) * sum of predictions",
        "Uncertainty = variance across T passes",
    ], RED, 11)
add_bullets(s, 350000, 3400000, 5200000, 3000000,
    "Selective Prediction Logic", [
        "If variance <= threshold: ACCEPT prediction",
        "If variance > threshold: REFER to expert",
        "Threshold calibrated per-disease on val set",
        "Target: >= 95% selective accuracy",
        "Coverage = % of images auto-diagnosed",
    ], RED, 11)
add_bullets(s, 6100000, 3400000, 5600000, 3000000,
    "Image-Type Validation", [
        "24 handcrafted features extracted:",
        "  HSV color, edge density, Sobel response",
        "  spatial brightness, circular region analysis",
        "GradientBoosting classifier trained",
        "~100% accuracy on 7,261 test images",
        "Blocks cross-modality input errors",
    ], PURPLE, 11)

# =============================================
# SLIDE 7: Working Model — Architecture Pipeline
# =============================================
s = new_slide("Working Model — System Architecture")
# Pipeline flow as numbered steps
add_text(s, 350000, 900000, 11200000, 5500000, [
    ("End-to-End Processing Pipeline:", TEAL, True, 15),
    ("", BLACK, False, 4),
    ("Step 1:  User selects scan type (Brain MRI / Chest X-Ray / Fundus / Histopathology)", DARK, False, 12),
    ("Step 2:  User uploads medical image (JPG / PNG) via Streamlit interface", DARK, False, 12),
    ("Step 3:  Image-Type Validator extracts 24 features --> GradientBoosting classifies modality", DARK, False, 12),
    ("Step 4:  MISMATCH detected --> Block inference, display descriptive error", RED, True, 12),
    ("Step 5:  VALID --> Preprocess: resize 224x224, RGB conversion, ImageNet normalization", DARK, False, 12),
    ("Step 6:  DenseNet121 + MC Dropout: 20 stochastic forward passes with random masks", DARK, False, 12),
    ("Step 7:  Compute mean prediction (final class) + variance (uncertainty score)", DARK, False, 12),
    ("Step 8:  Selective Prediction: if uncertainty <= threshold --> ACCEPT; else --> REFER", TEAL, True, 12),
    ("Step 9:  Grad-CAM: generate class-activation heatmap overlay from denseblock4", DARK, False, 12),
    ("Step 10: User fills patient details --> Generate & download PDF diagnostic report", DARK, False, 12),
    ("", BLACK, False, 6),
    ("Tech Stack: PyTorch 2.1.0+cu128 | Streamlit | fpdf2 | scikit-learn | OpenCV", TEAL, True, 11),
    ("Model Size: ~27-28 MB each | Inference: ~0.8-1.2s per image (T=20) on RTX 4050", DARK, False, 11),
], 12)

# =============================================
# SLIDE 8: Results — Performance Summary
# =============================================
s = new_slide("Results — Classification Performance")
add_text(s, 350000, 900000, 5200000, 400000, [
    ("Test Accuracy Summary", PURPLE, True, 15)], 15)
add_table(s, 350000, 1300000, 5200000, 1600000,
    ["Disease", "Classes", "Total", "Best Val", "Test Acc"],
    [
        ["Brain Tumor", "4", "7,023", "99.65%", "99.47%"],
        ["Chest X-Ray", "2", "15,200", "83.82%", "82.50%"],
        ["Diabetic Ret.", "2", "3,662", "99.27%", "98.00%"],
        ["Breast Cancer", "2", "16,000", "89.77%", "88.20%"],
    ])

add_text(s, 350000, 3100000, 5200000, 400000, [
    ("Selective Prediction Results", PURPLE, True, 15)], 15)
add_table(s, 350000, 3500000, 5200000, 2800000,
    ["Disease", "Coverage", "Sel. Accuracy", "Status"],
    [
        ["BT", "100%", "99.47%", "Exceeds 95%"],
        ["BT", "90%", "100.00%", "Perfect"],
        ["CX", "10%", "94.17%", "Near 95%"],
        ["DR", "100%", "98.00%", "Exceeds 95%"],
        ["DR", "70%", "100.00%", "Perfect"],
        ["BC", "73.37%", "95.18%", "Crosses 95%"],
        ["BC", "10%", "100.00%", "Perfect"],
    ])

add_text(s, 5900000, 900000, 5700000, 400000, [
    ("Image-Type Validator (7,261 test images)", PURPLE, True, 13)], 13)
add_table(s, 5900000, 1300000, 5700000, 1500000,
    ["Modality", "Precision", "Recall", "F1"],
    [
        ["Brain MRI (BT)", "1.00", "0.99", "1.00"],
        ["Chest X-Ray (CX)", "1.00", "1.00", "1.00"],
        ["Fundus (DR)", "1.00", "1.00", "1.00"],
        ["Histopath (BC)", "1.00", "1.00", "1.00"],
    ])

add_bullets(s, 5900000, 3100000, 5700000, 3200000,
    "Key Findings", [
        "BT: 100% accuracy at 90% (only 10% referred)",
        "DR: exceeds 95% at full coverage; 100% at 70%",
        "BC: 95% clinical target at 73.37% coverage",
        "CX: 94.17% at 10% on noisy CheXpert data",
        "Only 7 BT errors out of 1,311 test images",
        "Validator: ~100% across all 4 modalities",
    ], PURPLE, 10)

# =============================================
# SLIDE 9: Results — Coverage vs Accuracy Curves
# =============================================
s = new_slide("Results — Coverage vs Accuracy Curves")
plots = [
    (os.path.join(IMG, "BT", "coverage_accuracy_BT.png"), "Brain Tumor"),
    (os.path.join(IMG, "CX", "coverage_accuracy_CX_binary.png"), "Chest X-Ray"),
    (os.path.join(IMG, "DR", "coverage_accuracy_DR_binary.png"), "Diabetic Retinopathy"),
    (os.path.join(IMG, "BC", "coverage_accuracy_BC.png"), "Breast Cancer"),
]
positions = [(300000, 1050000), (6100000, 1050000), (300000, 3900000), (6100000, 3900000)]
for (path, label), (x, y) in zip(plots, positions):
    add_text(s, x, y - 250000, 5600000, 300000, [(label, PURPLE, True, 12)], 12)
    add_img(s, path, x, y, 5600000, 2600000)

# =============================================
# SLIDE 10: Results — Confusion Matrices
# =============================================
s = new_slide("Results — Confusion Matrices")
cms = [
    (os.path.join(IMG, "BT", "confusion_matrix_BT.png"), "Brain Tumor"),
    (os.path.join(IMG, "CX", "confusion_matrix_CX.png"), "Chest X-Ray"),
    (os.path.join(IMG, "DR", "confusion_matrix_DR.png"), "Diabetic Retinopathy"),
    (os.path.join(IMG, "BC", "confusion_matrix_BC.png"), "Breast Cancer"),
]
for (path, label), (x, y) in zip(cms, positions):
    add_text(s, x, y - 250000, 5600000, 300000, [(label, PURPLE, True, 12)], 12)
    add_img(s, path, x, y, 5600000, 2600000)

# =============================================
# SLIDE 11: Conclusion
# =============================================
s = new_slide("Conclusion")
add_bullets(s, 350000, 950000, 11000000, 2600000,
    "Justification of Objectives", [
        "Unified 4-disease framework achieved: DenseNet121 + MC Dropout across MRI, X-Ray, Fundus, Histopathology",
        "Selective prediction delivers up to 100% accuracy at reduced coverage (BT@90%, DR@70%)",
        "Image-type validator achieves ~100% accuracy across 7,261 test images, preventing cross-modality errors",
        "Grad-CAM provides interpretable spatial heatmaps for every accepted prediction",
        "Deployed as interactive Streamlit web app with automated PDF diagnostic reports",
        "Core principle validated: 'A system that knows when to say I don't know is clinically safer'",
    ], PURPLE, 12)
add_bullets(s, 350000, 3800000, 11000000, 2600000,
    "Future Scope", [
        "Conformal Prediction: replace empirical thresholds with provable coverage guarantees",
        "Evidential Deep Learning: single-pass uncertainty estimation (faster than 20-pass MC Dropout)",
        "Multi-centre validation: test robustness across hospitals, scanners, patient demographics",
        "Active learning: use expert-verified referred cases to continuously improve models",
        "HIS/PACS integration: HL7 FHIR / DICOM Structured Reports for hospital workflows",
    ], PURPLE, 12)

# =============================================
# SLIDE 12: References
# =============================================
s = new_slide("References")
refs = [
    "[1]  Lambert et al. (2024) - Trustworthy Clinical AI Solutions: Unified Review of UQ in DL for Medical Image Analysis. Artif. Intell. Med. 139, 102551",
    "[2]  Gal & Ghahramani (2016) - Dropout as a Bayesian Approximation: Representing Model Uncertainty in DL. ICML, pp. 1050-1059",
    "[3]  Huang et al. (2017) - Densely Connected Convolutional Networks. CVPR, pp. 4700-4708",
    "[4]  Selvaraju et al. (2017) - Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV",
    "[5]  Geifman & El-Yaniv (2017) - Selective Classification for Deep Neural Networks. NeurIPS, vol. 30",
    "[6]  Irvin et al. (2019) - CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels. AAAI, vol. 33",
    "[7]  Gulshan et al. (2016) - Development and Validation of a DL Algorithm for Detection of DR. JAMA 316(22)",
    "[8]  Angelopoulos & Bates (2023) - A Gentle Introduction to Conformal Prediction. Found. Trends ML 16(4)",
    "[9]  Lakshminarayanan et al. (2017) - Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles. NeurIPS",
    "[10] Sensoy et al. (2018) - Evidential Deep Learning to Quantify Classification Uncertainty. NeurIPS, vol. 31",
]
ref_items = [(r, DARK, False, 10) for r in refs]
add_text(s, 350000, 950000, 11200000, 5500000, ref_items, 10)

# =============================================
# SLIDE 13: Thank You
# =============================================
s = new_slide()
add_text(s, 2000000, 2000000, 8000000, 2000000, [
    ("Thank You", BLUE, True, 72),
], 72)
add_text(s, 2000000, 3800000, 8000000, 1000000, [
    ("MedScan AI — Selective Medical Image Diagnosis", DARK, False, 16),
    ("Department of Computer Science and Engineering, UPES Dehradun", DARK, False, 12),
], 16)

# Save
prs.save(OUTPUT)
fsize = os.path.getsize(OUTPUT)
print(f"Presentation saved: {OUTPUT}")
print(f"Size: {fsize:,} bytes")
print(f"Total slides: {len(prs.slides)}")
