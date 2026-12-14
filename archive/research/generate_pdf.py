"""Generate comprehensive project documentation PDF."""
from fpdf import FPDF
import os

BASE = r"C:\Minor Dataset"
NT = os.path.join(BASE, "New Training")
OUT = os.path.join(BASE, "Research Paper", "MedScan_AI_Project_Report.pdf")

class Report(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100,100,100)
            self.cell(0, 5, "MedScan AI - Selective Medical Image Diagnosis", align="C")
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(130,130,130)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def chapter_title(self, title):
        self.set_font("Helvetica", "B", 18)
        self.set_text_color(0, 121, 107)
        self.cell(0, 12, title, ln=True)
        self.set_draw_color(0, 121, 107)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(6)

    def section_title(self, title):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(27, 94, 32)
        self.cell(0, 10, title, ln=True)
        self.ln(2)

    def sub_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(50, 50, 50)
        self.cell(0, 8, title, ln=True)

    def body(self, txt):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5.5, txt)
        self.ln(2)

    def bullet(self, txt):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        x = self.get_x()
        self.cell(8, 5.5, "  -")
        self.multi_cell(172, 5.5, txt)

    def add_table(self, headers, rows, col_widths=None):
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)
        # Header
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(0, 121, 107)
        self.set_text_color(255, 255, 255)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 7, h, border=1, fill=True, align="C")
        self.ln()
        # Rows
        self.set_font("Helvetica", "", 9)
        self.set_text_color(40, 40, 40)
        for j, row in enumerate(rows):
            if j % 2 == 0:
                self.set_fill_color(232, 245, 233)
            else:
                self.set_fill_color(255, 255, 255)
            for i, cell in enumerate(row):
                self.cell(col_widths[i], 6.5, str(cell), border=1, fill=True, align="C")
            self.ln()
        self.ln(4)

    def add_image_safe(self, path, w=170):
        if os.path.exists(path):
            try:
                self.image(path, x=(210-w)/2, w=w)
                self.ln(4)
            except Exception as e:
                self.body(f"[Image not loaded: {e}]")
        else:
            self.body(f"[Image not found: {path}]")


pdf = Report()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ============ TITLE PAGE ============
pdf.add_page()
pdf.ln(40)
pdf.set_font("Helvetica", "B", 26)
pdf.set_text_color(0, 121, 107)
pdf.multi_cell(0, 14, "Selective Medical Image Diagnosis\nUsing Uncertainty-Aware Deep Learning\nfor Safer Clinical Decision Support", align="C")
pdf.ln(10)
pdf.set_font("Helvetica", "", 14)
pdf.set_text_color(80, 80, 80)
pdf.cell(0, 8, "MedScan AI - Minor Project Report", align="C", ln=True)
pdf.ln(5)
pdf.set_draw_color(0, 121, 107)
pdf.line(60, pdf.get_y(), 150, pdf.get_y())
pdf.ln(10)
pdf.set_font("Helvetica", "", 11)
pdf.set_text_color(60, 60, 60)
pdf.cell(0, 7, "Department of Computer Science and Engineering", align="C", ln=True)
pdf.ln(30)
pdf.set_font("Helvetica", "B", 11)
pdf.set_text_color(0, 121, 107)
pdf.cell(0, 7, "Technologies: PyTorch | DenseNet121 | MC Dropout | Grad-CAM | Streamlit | fpdf2", align="C", ln=True)

# ============ TABLE OF CONTENTS ============
pdf.add_page()
pdf.chapter_title("Table of Contents")
toc = [
    "1. Project Overview",
    "2. System Architecture",
    "3. Image-Type Validation System",
    "4. Brain Tumor (BT) - 4-Class MRI Classification",
    "5. Chest X-Ray (CX) - Binary Classification",
    "6. Diabetic Retinopathy (DR) - Binary Classification",
    "7. Breast Cancer (BC) - Binary Classification",
    "8. Frontend Application (Streamlit)",
    "9. Comparative Results Summary",
    "10. Technical Details",
]
for item in toc:
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 8, item, ln=True)
pdf.ln(5)

# ============ 1. PROJECT OVERVIEW ============
pdf.add_page()
pdf.chapter_title("1. Project Overview")
pdf.body("MedScan AI is a unified, uncertainty-aware medical image diagnostic system that combines DenseNet121 deep learning with Monte Carlo (MC) Dropout for selective prediction across four medical imaging domains. The system automatically identifies uncertain predictions and refers them to human experts, while accepting confident predictions - embodying the principle that 'it is better to say I don't know than to be confidently wrong.'")
pdf.section_title("Diseases Covered")
pdf.add_table(
    ["Disease", "Modality", "Classes", "Dataset", "Test Accuracy"],
    [
        ["Brain Tumor", "MRI", "4", "Kaggle BT", "99.47%"],
        ["Chest X-Ray", "X-Ray", "2", "CheXpert", "82.50%"],
        ["Diabetic Retinopathy", "Fundus", "2", "APTOS 2019", "98.00%"],
        ["Breast Cancer", "Histopath", "2", "IDC", "88.20%"],
    ],
    [40, 30, 22, 48, 50]
)
pdf.section_title("Key Features")
for f in [
    "DenseNet121 pretrained on ImageNet with full fine-tuning",
    "MC Dropout (p=0.5, T=20 passes) for uncertainty quantification",
    "Selective Prediction: accept confident, refer uncertain to experts",
    "Grad-CAM visual explanations on denseblock4",
    "Trained GradientBoosting image-type classifier (~100% accuracy)",
    "Interactive Streamlit web application",
    "Automated PDF diagnostic report generation",
]:
    pdf.bullet(f)

# ============ 2. SYSTEM ARCHITECTURE ============
pdf.add_page()
pdf.chapter_title("2. System Architecture")
pdf.section_title("Processing Pipeline")
pdf.body("1. User selects scan type (Brain MRI / Chest X-Ray / Fundus / Histopathology)\n2. User uploads a medical image (JPG/PNG)\n3. Image-Type Validator checks if the image matches the selected modality\n4. If mismatch: shows error, blocks inference\n5. If valid: preprocesses image to 224x224, ImageNet normalization\n6. DenseNet121 + MC Dropout performs 20 stochastic forward passes\n7. Computes mean prediction + uncertainty (variance)\n8. If uncertainty <= threshold: accepts prediction with confidence score\n9. If uncertainty > threshold: refers to medical expert\n10. Grad-CAM generates heatmap overlay on the original image\n11. User fills patient details and downloads PDF diagnostic report")

pdf.section_title("MC Dropout Uncertainty Estimation")
pdf.body("Following Gal & Ghahramani (2016), we approximate Bayesian inference by inserting Dropout (p=0.5) before the classifier and keeping it active during inference. For each input image, T=20 forward passes are performed with different random dropout masks. The mean prediction gives the final class, and the variance across passes measures uncertainty.")
pdf.body("Mean Prediction: p_bar(x) = (1/T) * sum(p_t(x)) for t=1..T\nUncertainty: sigma^2(x) = (1/T) * sum(||p_t(x) - p_bar(x)||^2)")

pdf.section_title("Selective Prediction")
pdf.body("Given uncertainty sigma^2 and threshold tau:\n- If sigma^2 <= tau: ACCEPT prediction (output class + confidence)\n- If sigma^2 > tau: REFER to medical expert\n\nThe threshold tau is optimized per disease to maximize coverage while maintaining >= 95% selective accuracy.")

pdf.section_title("Grad-CAM Visual Explanation")
pdf.body("Grad-CAM hooks into denseblock4 (last conv block) of DenseNet121. It computes gradient-weighted class activation maps showing which image regions the model focused on. The heatmap is overlaid on the original image with JET colormap (alpha=0.45), providing clinicians visual verification that the model is 'looking at the right things.'")

# ============ 3. IMAGE VALIDATION ============
pdf.add_page()
pdf.chapter_title("3. Image-Type Validation System")
pdf.body("To prevent cross-modality errors (e.g., submitting a chest X-ray to the brain tumor model), we trained a GradientBoosting classifier on 24 hand-crafted structural and color features.")
pdf.section_title("24 Features Extracted")
pdf.add_table(
    ["Category", "Features"],
    [
        ["Color (HSV)", "Mean/std saturation, mean brightness, std brightness, mean hue"],
        ["Dark/Bright", "% pixels < 30/50/80 brightness, % > 200, gray ratio"],
        ["Edge Analysis", "Canny edge density, horizontal vs vertical Sobel ratio"],
        ["Spatial", "Center-border brightness ratio, center mean, border mean"],
        ["Circular Region", "Inner circle vs outer ring brightness ratio"],
        ["Percentiles", "5th, 25th, 75th, 95th percentile of brightness"],
    ],
    [40, 150]
)
pdf.section_title("Validation Results (7,261 test images)")
pdf.add_table(
    ["Modality", "Precision", "Recall", "F1-Score", "Test Images"],
    [
        ["Brain MRI (BT)", "1.00", "0.99", "1.00", "1,311"],
        ["Chest X-Ray (CX)", "1.00", "1.00", "1.00", "2,400"],
        ["Fundus (DR)", "1.00", "1.00", "1.00", "550"],
        ["Histopath (BC)", "1.00", "1.00", "1.00", "3,000"],
        ["Overall", "1.00", "1.00", "1.00", "7,261"],
    ],
    [40, 30, 30, 30, 30]
)
pdf.body("Key distinguishing features:\n- MRI vs X-Ray: MRIs have bright center with dark corners (high center-border ratio), X-rays have high edge density from rib structures and stronger horizontal Sobel responses\n- Fundus vs Histopath: Both colorful, but fundus has red/orange hue (< 60), histopath has pink/purple hue (>= 60) from chemical staining")

# ============ 4. BRAIN TUMOR ============
pdf.add_page()
pdf.chapter_title("4. Brain Tumor (BT) - 4-Class Classification")
pdf.section_title("Dataset")
pdf.add_table(
    ["Class", "Train", "Val", "Test"],
    [
        ["Glioma", "1,321", "300", "302"],
        ["Meningioma", "1,339", "300", "306"],
        ["No Tumor", "1,595", "400", "405"],
        ["Pituitary", "1,457", "300", "295"],
        ["Total", "5,712", "1,300", "1,311"],
    ],
    [50, 45, 45, 45]
)
pdf.section_title("Training Configuration")
pdf.body("Model: DenseNet121 (ImageNet pretrained)\nOptimizer: Adam (lr=1e-4)\nScheduler: ReduceLROnPlateau\nAugmentation: HorizontalFlip, Rotation(10), ColorJitter\nEpochs: 25, GPU: NVIDIA RTX 4050")
pdf.section_title("Results")
pdf.add_table(
    ["Metric", "Value"],
    [
        ["Best Val Accuracy", "99.65%"],
        ["Test Accuracy", "99.47%"],
        ["Best Epoch", "14"],
    ],
    [95, 95]
)
pdf.section_title("Class-wise Test Accuracy")
pdf.add_table(
    ["Class", "Accuracy", "Correct/Total"],
    [
        ["Glioma", "99.38%", "300/302"],
        ["Meningioma", "99.03%", "306/309"],
        ["No Tumor", "100.00%", "405/405"],
        ["Pituitary", "99.66%", "294/295"],
    ],
    [60, 60, 60]
)
pdf.section_title("Selective Prediction Results")
pdf.add_table(
    ["Coverage", "Samples", "Selective Accuracy"],
    [
        ["70%", "918", "100.00%"],
        ["80%", "1049", "100.00%"],
        ["90%", "1180", "100.00%"],
        ["97.41%", "1277", "99.84%"],
        ["100%", "1311", "99.47%"],
    ],
    [60, 60, 60]
)

# BT plots
pdf.add_page()
pdf.section_title("Coverage vs Accuracy Curve - Brain Tumor")
pdf.add_image_safe(os.path.join(NT, "BT", "coverage_accuracy_BT.png"), 160)
pdf.section_title("Confusion Matrix - Brain Tumor")
pdf.add_image_safe(os.path.join(NT, "BT", "confusion_matrix_BT.png"), 140)
if pdf.get_y() > 200:
    pdf.add_page()
pdf.section_title("Uncertainty Distribution - Brain Tumor")
pdf.add_image_safe(os.path.join(NT, "BT", "uncertainty_boxplot_BT.png"), 140)

# ============ 5. CHEST X-RAY ============
pdf.add_page()
pdf.chapter_title("5. Chest X-Ray (CX) - Binary Classification")
pdf.body("The original CheXpert dataset has 4 classes with severe class imbalance. The 4-class model maxed at only 64.18% accuracy. We converted to binary (Normal vs Abnormal) achieving 82.50% test accuracy, and with selective prediction reaching 94.17% at 10% coverage.")
pdf.section_title("Dataset")
pdf.add_table(
    ["Class", "Train", "Val", "Test"],
    [
        ["0 (Normal)", "5,000", "1,400", "1,200"],
        ["1 (Abnormal)", "5,000", "1,400", "1,200"],
        ["Total", "10,000", "2,800", "2,400"],
    ],
    [50, 45, 45, 45]
)
pdf.section_title("Results")
pdf.add_table(
    ["Metric", "4-Class (failed)", "Binary"],
    [
        ["Best Val Accuracy", "64.18%", "83.82%"],
        ["Test Accuracy", "~64%", "82.50%"],
    ],
    [60, 60, 60]
)
pdf.section_title("Selective Prediction Results")
pdf.add_table(
    ["Coverage", "Samples", "Selective Accuracy"],
    [
        ["10%", "240", "94.17%"],
        ["20%", "480", "93.96%"],
        ["30%", "720", "93.61%"],
        ["50%", "1,200", "92.25%"],
        ["70%", "1,680", "90.36%"],
        ["80%", "1,920", "88.54%"],
        ["100%", "2,400", "82.50%"],
    ],
    [60, 60, 60]
)

pdf.add_page()
pdf.section_title("Coverage vs Accuracy Curve - Chest X-Ray")
pdf.add_image_safe(os.path.join(NT, "CX", "coverage_accuracy_CX_binary.png"), 160)
pdf.section_title("Confusion Matrix - Chest X-Ray")
pdf.add_image_safe(os.path.join(NT, "CX", "confusion_matrix_CX.png"), 140)
if pdf.get_y() > 200:
    pdf.add_page()
pdf.section_title("Uncertainty Distribution - Chest X-Ray")
pdf.add_image_safe(os.path.join(NT, "CX", "uncertainty_boxplot_CX.png"), 140)

# ============ 6. DIABETIC RETINOPATHY ============
pdf.add_page()
pdf.chapter_title("6. Diabetic Retinopathy (DR) - Binary Classification")
pdf.body("APTOS 2019 dataset originally has 5 severity grades (0-4). We converted to binary: Grade 0 = No DR, Grades 1-4 = DR Present. Achieved 98.00% test accuracy with selective prediction reaching 100% at 70% coverage.")
pdf.section_title("Dataset")
pdf.add_table(
    ["Class", "Train", "Val", "Test"],
    [
        ["0 (No DR)", "1,282", "274", "275"],
        ["1 (DR Present)", "1,281", "275", "275"],
        ["Total", "2,563", "549", "550"],
    ],
    [50, 45, 45, 45]
)
pdf.section_title("Results")
pdf.add_table(
    ["Metric", "Value"],
    [
        ["Best Val Accuracy", "98.91%"],
        ["Test Accuracy", "98.00%"],
    ],
    [95, 95]
)
pdf.section_title("Selective Prediction Results")
pdf.add_table(
    ["Coverage", "Samples", "Selective Accuracy"],
    [
        ["70%", "385", "100.00%"],
        ["80%", "440", "100.00%"],
        ["90%", "495", "99.80%"],
        ["96.91%", "533", "98.87%"],
        ["100%", "550", "98.00%"],
    ],
    [60, 60, 60]
)

pdf.add_page()
pdf.section_title("Coverage vs Accuracy Curve - Diabetic Retinopathy")
pdf.add_image_safe(os.path.join(NT, "DR", "coverage_accuracy_DR_binary.png"), 160)
pdf.section_title("Confusion Matrix - Diabetic Retinopathy")
pdf.add_image_safe(os.path.join(NT, "DR", "confusion_matrix_DR.png"), 140)
if pdf.get_y() > 200:
    pdf.add_page()
pdf.section_title("Uncertainty Distribution - Diabetic Retinopathy")
pdf.add_image_safe(os.path.join(NT, "DR", "uncertainty_boxplot_DR.png"), 140)

# ============ 7. BREAST CANCER ============
pdf.add_page()
pdf.chapter_title("7. Breast Cancer (BC) - Binary Classification")
pdf.body("IDC Breast Histopathology dataset with severe imbalance (139K vs 55K). Balanced by undersampling. Achieved 88.20% test accuracy, with selective prediction reaching 100% at 10% coverage and 95.18% at 73.37% coverage.")
pdf.section_title("Dataset")
pdf.add_table(
    ["Class", "Train", "Val", "Test"],
    [
        ["0 (Non-IDC)", "5,000", "1,500", "1,500"],
        ["1 (IDC)", "5,000", "1,500", "1,500"],
        ["Total", "10,000", "3,000", "3,000"],
    ],
    [50, 45, 45, 45]
)
pdf.section_title("Results")
pdf.add_table(
    ["Metric", "Value"],
    [
        ["Best Val Accuracy", "89.77%"],
        ["Test Accuracy", "88.20%"],
    ],
    [95, 95]
)
pdf.section_title("Selective Prediction Results")
pdf.add_table(
    ["Coverage", "Samples", "Selective Accuracy"],
    [
        ["10%", "300", "100.00%"],
        ["20%", "600", "99.67%"],
        ["30%", "900", "99.22%"],
        ["50%", "1,500", "97.80%"],
        ["73.37%", "2,201", "95.18%"],
        ["80%", "2,400", "93.67%"],
        ["100%", "3,000", "88.20%"],
    ],
    [60, 60, 60]
)

pdf.add_page()
pdf.section_title("Coverage vs Accuracy Curve - Breast Cancer")
pdf.add_image_safe(os.path.join(NT, "BC", "coverage_accuracy_BC.png"), 160)
pdf.section_title("Confusion Matrix - Breast Cancer")
pdf.add_image_safe(os.path.join(NT, "BC", "confusion_matrix_BC.png"), 140)
if pdf.get_y() > 200:
    pdf.add_page()
pdf.section_title("Uncertainty Distribution - Breast Cancer")
pdf.add_image_safe(os.path.join(NT, "BC", "uncertainty_boxplot_BC.png"), 140)

# ============ 8. FRONTEND ============
pdf.add_page()
pdf.chapter_title("8. Frontend Application (Streamlit)")
pdf.section_title("Overview")
pdf.body("The MedScan AI web application is built using Streamlit with a Light Glassmorphism theme. It provides a unified interface for all four disease models with real-time Grad-CAM visual explanations and downloadable PDF diagnostic reports.")
pdf.section_title("Files")
pdf.add_table(
    ["File", "Purpose"],
    [
        ["app.py", "Main application (UI + inference + PDF generation)"],
        ["gradcam.py", "Grad-CAM utility for DenseNet121"],
        ["image_type_classifier.pkl", "Trained GradientBoosting classifier"],
    ],
    [60, 130]
)
pdf.section_title("UI Design - Light Glassmorphism Theme")
pdf.add_table(
    ["Element", "Style"],
    [
        ["Background", "Gradient: mint green -> teal -> light blue"],
        ["Cards", "Semi-transparent white with backdrop-filter blur"],
        ["Headings", "Teal (#00695c) and forest green (#1b5e20)"],
        ["Typography", "Inter font (Google Fonts)"],
        ["Success", "Light green card with green border"],
        ["Refer to Expert", "Light amber card with orange border"],
        ["Mismatch Error", "Light pink card with red border"],
    ],
    [50, 140]
)
pdf.section_title("PDF Diagnostic Report Contents")
for item in [
    "MedScan AI branding with teal header bar",
    "Generated date/time with AM/PM (top-right)",
    "Patient Information: Name, Age, Gender, Scan Type",
    "Diagnosis: Result, Predicted Class, Confidence %, Uncertainty, Decision",
    "Visual Explanation: Original Image + Grad-CAM Heatmap side-by-side",
    "Clinical Explanation: Disease-specific text",
]:
    pdf.bullet(item)
pdf.ln(3)
pdf.section_title("How to Run")
pdf.body('cd "C:\\Minor Dataset\\frontend"\nstreamlit run app.py\n\nOpens at http://localhost:8501')

pdf.section_title("Dependencies")
pdf.add_table(
    ["Package", "Purpose"],
    [
        ["streamlit", "Web application framework"],
        ["torch / torchvision", "DenseNet121 inference"],
        ["opencv-python", "Image processing, HSV analysis"],
        ["Pillow", "Image loading"],
        ["numpy", "Array operations"],
        ["fpdf2", "PDF report generation"],
        ["scikit-learn", "GradientBoosting image classifier"],
    ],
    [60, 130]
)

# ============ 9. COMPARATIVE SUMMARY ============
pdf.add_page()
pdf.chapter_title("9. Comparative Results Summary")
pdf.section_title("Test Accuracy Comparison")
pdf.add_table(
    ["Disease", "Classes", "Total Images", "Val Acc", "Test Acc"],
    [
        ["Brain Tumor", "4", "7,023", "99.65%", "99.47%"],
        ["Chest X-Ray", "2", "15,200", "83.82%", "82.50%"],
        ["Diabetic Retinopathy", "2", "3,662", "98.91%", "98.00%"],
        ["Breast Cancer", "2", "16,000", "89.77%", "88.20%"],
    ],
    [42, 25, 35, 38, 38]
)
pdf.section_title("Selective Prediction: Best Accuracy at Key Coverages")
pdf.add_table(
    ["Coverage", "BT", "CX", "DR", "BC"],
    [
        ["10%", "-", "94.17%", "-", "100.00%"],
        ["50%", "-", "92.25%", "-", "97.80%"],
        ["70%", "100.00%", "90.36%", "100.00%", "-"],
        ["90%", "100.00%", "-", "99.80%", "91.19%"],
        ["100%", "99.47%", "82.50%", "98.00%", "88.20%"],
    ],
    [30, 40, 40, 40, 40]
)
pdf.section_title("Key Highlights")
for h in [
    "BT: 100% accuracy at 90% coverage - only 10% need expert review",
    "DR: 100% at 70% coverage - exceeds 95% target at near-full coverage",
    "BC: 95.18% at 73.37% coverage - crosses clinical threshold",
    "CX: 94.17% at 10% coverage - hardest dataset (CheXpert noise)",
    "Image Validation: ~100% accuracy separating all 4 modalities",
    "All models use same architecture (DenseNet121 + MC Dropout)",
]:
    pdf.bullet(h)

# ============ 10. TECHNICAL DETAILS ============
pdf.add_page()
pdf.chapter_title("10. Technical Details")
pdf.add_table(
    ["Parameter", "Value"],
    [
        ["Model", "DenseNet121 (pretrained ImageNet)"],
        ["Input Size", "224 x 224 x 3 (RGB)"],
        ["Framework", "PyTorch 2.11.0+cu128"],
        ["GPU", "NVIDIA GeForce RTX 4050 Laptop"],
        ["MC Dropout Passes", "T = 20"],
        ["Dropout Rate", "p = 0.5"],
        ["Optimizer", "Adam (lr = 1e-4)"],
        ["Scheduler", "ReduceLROnPlateau"],
        ["Loss", "Weighted CrossEntropyLoss"],
        ["Epochs", "25 per disease"],
        ["Normalization", "ImageNet mean/std"],
        ["Grad-CAM Target", "denseblock4"],
        ["Image Validation", "GradientBoosting (24 features)"],
        ["Frontend", "Streamlit"],
        ["PDF Library", "fpdf2"],
    ],
    [60, 130]
)
pdf.section_title("Model File Locations")
pdf.add_table(
    ["Disease", "Model File", "Size"],
    [
        ["Brain Tumor", "DenseNet121_BT.pth", "~28 MB"],
        ["Chest X-Ray", "DenseNet121_CX_binary.pth", "~28 MB"],
        ["Diabetic Retinopathy", "DenseNet121_DR_binary.pth", "~28 MB"],
        ["Breast Cancer", "DenseNet121_BC.pth", "~27 MB"],
    ],
    [50, 80, 50]
)

# Save
pdf.output(OUT)
print(f"PDF generated: {OUT}")
print(f"Size: {os.path.getsize(OUT):,} bytes")
print(f"Pages: {pdf.page_no()}")
