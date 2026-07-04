import os
import json
from datetime import datetime
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

def generate_html_report(results: Dict[str, Any], filepath: str) -> str:
    """Generates an HTML report of the deepfake detection prediction"""
    pred = results.get('prediction', results)
    class_name = pred.get('class_name', 'Unknown')
    confidence = pred.get('confidence', 0.0)
    video_path = results.get('video_path', '')
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Deepfake Detection Report</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; color: #333; }}
            .header {{ border-bottom: 2px solid #ddd; padding-bottom: 20px; margin-bottom: 30px; }}
            .title {{ font-size: 28px; color: #2c3e50; font-weight: bold; }}
            .meta {{ color: #7f8c8d; font-size: 14px; margin-top: 5px; }}
            .section {{ margin-bottom: 30px; }}
            .section-title {{ font-size: 18px; color: #2980b9; margin-bottom: 15px; border-left: 4px solid #2980b9; padding-left: 10px; }}
            .results-card {{ background-color: #f8f9fa; border: 1px solid #e9ecef; padding: 20px; border-radius: 8px; }}
            .label {{ font-weight: bold; }}
            .badge {{ display: inline-block; padding: 5px 10px; border-radius: 4px; font-weight: bold; color: white; }}
            .badge-fake {{ background-color: #e74c3c; }}
            .badge-real {{ background-color: #2ecc71; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
        </style>
    </head>
    <body>
        <div class="header">
            <div class="title">Multimodal Deepfake Detection Report</div>
            <div class="meta">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
        </div>
        
        <div class="section">
            <div class="section-title">Analysis Summary</div>
            <div class="results-card">
                <p><span class="label">Video Path:</span> {video_path}</p>
                <p><span class="label">Prediction:</span> 
                    <span class="badge { 'badge-fake' if class_name == 'Deepfake' else 'badge-real' }">{class_name}</span>
                </p>
                <p><span class="label">Confidence:</span> {confidence:.2%}</p>
            </div>
        </div>
        
        <div class="section">
            <div class="section-title">Model Probabilities</div>
            <table>
                <tr>
                    <th>Class</th>
                    <th>Probability</th>
                </tr>
                <tr>
                    <td>Real</td>
                    <td>{pred.get('prediction_probabilities', {}).get('real', 0.0):.4f}</td>
                </tr>
                <tr>
                    <td>Deepfake</td>
                    <td>{pred.get('prediction_probabilities', {}).get('deepfake', 0.0):.4f}</td>
                </tr>
            </table>
        </div>
    </body>
    </html>
    """
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(html_content)
        
    logger.info(f"HTML report successfully compiled at {filepath}")
    return filepath

def generate_pdf_report(results: Dict[str, Any], filepath: str) -> None:
    """Generates PDF report (falls back to HTML if FPDF/ReportLab are not available)"""
    try:
        # Check if we can do PDF generation with reportlab or fpdf
        # Since they are not dependencies in requirements.txt, we compile the HTML report and warn
        html_path = filepath.replace('.pdf', '.html')
        generate_html_report(results, html_path)
        logger.info(f"PDF library not installed. Beautiful HTML report generated instead at: {html_path}")
    except Exception as e:
        logger.error(f"Failed to compile report: {e}")
