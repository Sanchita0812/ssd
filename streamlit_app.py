import streamlit as st
import torch
import torch.nn as nn
from torchvision.models import resnet34, efficientnet_b3
from torchvision import transforms
from PIL import Image
import io
import os
import time

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Steel Defect Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom CSS for a Premium "Not-AI-Slop" Look
# ---------------------------------------------------------
st.markdown("""
    <style>
    /* Global Font & Background */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #f8fafc;
    }
    
    /* Header Styling */
    .main-header {
        text-align: center;
        padding-top: 1rem;
        padding-bottom: 0.5rem;
    }
    .main-header h1 {
        color: #0f172a;
        font-weight: 800;
        letter-spacing: -0.025em;
        font-size: 2.75rem;
        margin-bottom: 0;
    }
    .main-header p {
        color: #64748b;
        font-size: 1.125rem;
        margin-top: 0.5rem;
    }
    
    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        border-radius: 0.75rem;
        padding: 1rem 1.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.06);
    }
    div[data-testid="metric-container"] label {
        color: #64748b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-size: 0.75rem;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #0f172a;
        font-weight: 700;
    }
    
    /* Severity Colors */
    .severity-high { 
        color: #ef4444; 
        font-weight: 700;
        background: #fef2f2;
        padding: 0.2rem 0.6rem;
        border-radius: 0.25rem;
        border: 1px solid #fca5a5;
    }
    .severity-medium { 
        color: #f59e0b; 
        font-weight: 700;
        background: #fffbeb;
        padding: 0.2rem 0.6rem;
        border-radius: 0.25rem;
        border: 1px solid #fcd34d;
    }
    .severity-low { 
        color: #10b981; 
        font-weight: 700;
        background: #ecfdf5;
        padding: 0.2rem 0.6rem;
        border-radius: 0.25rem;
        border: 1px solid #6ee7b7;
    }
    
    /* Custom divider */
    hr {
        border-color: #e2e8f0;
        margin-top: 2rem;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 1. Model Definition
# ---------------------------------------------------------
class SteelDefectModel(nn.Module):
    def __init__(self, num_classes=6, model_name='resnet34', pretrained=False):
        super(SteelDefectModel, self).__init__()
        
        if model_name == 'resnet34':
            self.backbone = resnet34(weights=None)
            in_features = self.backbone.fc.in_features
        elif model_name == 'efficientnet_b3':
            self.backbone = efficientnet_b3(weights=None)
            in_features = self.backbone.classifier[1].in_features
        else:
            raise ValueError(f"Unknown model: {model_name}")
            
        self.backbone.fc = nn.Identity()
        
        self.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x

@st.cache_resource(show_spinner=False)
def load_model():
    model_path = 'steel_defect_model.pth'
    device = torch.device('cpu')
    
    if not os.path.exists(model_path):
        return None, None
        
    artifact = torch.load(model_path, map_location=device)
    
    model = SteelDefectModel(
        num_classes=artifact['num_classes'],
        model_name=artifact['model_architecture'],
        pretrained=False
    )
    model.load_state_dict(artifact['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, artifact

# ---------------------------------------------------------
# 2. Prediction Logic
# ---------------------------------------------------------
def predict_image(image_bytes, model, artifact):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)
        
    probs = probs.numpy()[0]
    top_indices = probs.argsort()[::-1]
    top_prob = float(probs[top_indices[0]])
    top_class_idx = top_indices[0]
    second_prob = float(probs[top_indices[1]])
    
    confidence_threshold = artifact['confidence_threshold']
    uncertainty_threshold = artifact['uncertainty_threshold']
    class_names = artifact['class_names']
    severity_map = artifact['severity_map']
    
    if top_prob < confidence_threshold:
        return {
            "status": "UNCERTAIN",
            "confidence": top_prob,
            "message": f"Confidence ({top_prob:.1%}) is below the {confidence_threshold:.0%} threshold.",
            "class_name": "Unknown",
            "severity": "Unknown"
        }
        
    if (top_prob - second_prob) < uncertainty_threshold:
        class_name = class_names[int(top_class_idx)]
        return {
            "status": "UNCERTAIN",
            "confidence": top_prob,
            "message": f"The top two predictions are too close (Uncertainty threshold).",
            "class_name": class_name,
            "severity": severity_map[class_name]
        }
        
    class_name = class_names[int(top_class_idx)]
    return {
        "status": "SUCCESS",
        "confidence": top_prob,
        "class_name": class_name,
        "severity": severity_map[class_name],
        "message": "Prediction successful"
    }

def get_severity_html(severity: str) -> str:
    s = severity.lower()
    if s in ["high", "critical"]:
        return f"<span class='severity-high'>{severity}</span>"
    elif s == "medium":
        return f"<span class='severity-medium'>{severity}</span>"
    elif s == "low":
        return f"<span class='severity-low'>{severity}</span>"
    return f"<span>{severity}</span>"

# ---------------------------------------------------------
# 3. Application Layout
# ---------------------------------------------------------

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/8654/8654152.png", width=64)
    st.title("Inspection Settings")
    st.markdown("Configure the parameters for the defect detection pipeline.")
    
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown("""
    This application runs a **ResNet34** deep learning model trained on the NEU-DET dataset. 
    It classifies steel surfaces into one of 6 defect categories:
    - Scratches
    - Pitted Surface
    - Rolled-in Scale
    - Crazing
    - Surface Patches
    - Inclusion
    """)
    if os.path.exists("defect_types.png"):
        st.image("defect_types.png", caption="Types of Steel Defects", use_container_width=True)
    st.markdown("---")
    st.caption("Powered by PyTorch & Streamlit")

# --- Main Content ---
st.markdown("""
    <div class="main-header">
        <h1>Steel Defect Detection</h1>
        <p>Intelligent Surface Inspection Pipeline</p>
    </div>
""", unsafe_allow_html=True)

model, artifact = load_model()

if model is None:
    st.error("Model file `steel_defect_model.pth` not found in the root directory. Please upload the model file to proceed.")
    st.stop()

# Layout: Two main columns
col_input, col_results = st.columns([1, 1.2], gap="large")

with col_input:
    st.subheader("1. Input Source")
    st.markdown("Select an image of the steel surface for analysis.")
    
    tab_upload, tab_camera = st.tabs(["Upload File", "Live Camera"])
    
    image_file = None
    
    with tab_upload:
        uploaded = st.file_uploader("Drag and drop or click to browse", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded is not None:
            image_file = uploaded
            
    with tab_camera:
        camera = st.camera_input("Take a picture", label_visibility="collapsed")
        if camera is not None:
            image_file = camera

with col_results:
    st.subheader("2. Analysis & Results")
    
    if image_file is None:
        st.info("Please upload an image or take a picture to begin the inspection process.")
        
        # Optional placeholder
        st.markdown("""
        <div style="border: 2px dashed #e2e8f0; border-radius: 0.75rem; padding: 4rem 2rem; text-align: center; color: #94a3b8; background: #ffffff;">
            <div style="font-size: 3rem; margin-bottom: 1rem;"></div>
            <h3 style="color: #64748b; font-weight: 500; font-size: 1.1rem; margin: 0;">Waiting for image input...</h3>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Show image preview
        st.image(image_file, caption="Captured Input", use_container_width=True)
        
        # Add a small analyze button to give a sense of control
        if st.button("Run Inspection", type="primary", use_container_width=True):
            with st.spinner("Analyzing surface morphology..."):
                time.sleep(0.5) # Slight delay for UI polish
                image_bytes = image_file.getvalue()
                result = predict_image(image_bytes, model, artifact)
            
            st.markdown("### Detection Report")
            
            if result["status"] == "ERROR":
                st.error(result["message"])
            else:
                # Dashboard Metrics
                m1, m2, m3 = st.columns(3)
                
                with m1:
                    st.metric(label="Detected Class", value=result["class_name"])
                with m2:
                    st.metric(label="Confidence", value=f"{result['confidence']:.1%}")
                with m3:
                    # Streamlit metrics don't support custom HTML easily for the value, 
                    # so we just show the severity and add a colorful hint below
                    st.metric(label="Severity", value=result["severity"])
                
                # Visual Severity Badge
                st.markdown(f"""
                <div style="margin-top: 1rem; margin-bottom: 1rem;">
                    <strong>Assessed Severity Level:</strong> &nbsp; {get_severity_html(result["severity"])}
                </div>
                """, unsafe_allow_html=True)
                
                # Feedback messages
                if result["status"] == "SUCCESS":
                    st.success("**Inspection Complete:** The model is highly confident in this classification.")
                    if result["severity"].lower() in ["high", "critical"]:
                        st.warning("**Action Required:** This defect requires immediate attention.")
                else:
                    st.warning(f"**Manual Review Recommended:** {result['message']}")
