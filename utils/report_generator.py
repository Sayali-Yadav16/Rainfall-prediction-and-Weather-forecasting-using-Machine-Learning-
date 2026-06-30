from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.charts.barcharts import VerticalBarChart
from io import BytesIO
from datetime import datetime

def generate_pdf_report(data):
    """Generate PDF report for rainfall predictions"""
    buffer = BytesIO()
    
    # Create the PDF document
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72,
                           topMargin=72, bottomMargin=72)
    
    # Container for the 'Flowable' objects
    elements = []
    
    # Get styles
    styles = getSampleStyleSheet()
    title_style = styles['Title']
    heading_style = styles['Heading1']
    normal_style = styles['Normal']
    
    # Add title
    elements.append(Paragraph("Rainfall Prediction Report", title_style))
    elements.append(Spacer(1, 0.25 * inch))
    
    # Add timestamp
    timestamp = Paragraph(
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        normal_style
    )
    elements.append(timestamp)
    elements.append(Spacer(1, 0.25 * inch))
    
    # Add prediction summary
    if data.get('prediction'):
        pred = data['prediction']
        elements.append(Paragraph("Prediction Summary", heading_style))
        elements.append(Spacer(1, 0.15 * inch))
        
        # Create prediction details table
        prediction_data = [
            ["Parameter", "Value"],
            ["City", pred.get('city_name', 'N/A')],
            ["Temperature", f"{pred.get('temperature', 0):.1f}°C"],
            ["Humidity", f"{pred.get('humidity', 0):.1f}%"],
            ["Pressure", f"{pred.get('pressure', 0):.1f} hPa"],
            ["Wind Speed", f"{pred.get('wind_speed', 0):.1f} km/h"],
            ["Rain Prediction", "Yes" if pred.get('predicted_class') else "No"],
            ["Probability", f"{pred.get('predicted_probability', 0) * 100:.1f}%"],
            ["Confidence Score", f"{pred.get('confidence_score', 0) * 100:.1f}%"]
        ]
        
        table = Table(prediction_data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(table)
        elements.append(Spacer(1, 0.25 * inch))
    
    # Add model predictions breakdown
    if data.get('model_predictions'):
        elements.append(Paragraph("Model Predictions Breakdown", heading_style))
        elements.append(Spacer(1, 0.15 * inch))
        
        model_data = [["Model", "Prediction", "Probability", "Confidence"]]
        for model in data['model_predictions']:
            model_data.append([
                model['model_name'].replace('_', ' ').title(),
                "Rain" if model['prediction_class'] else "No Rain",
                f"{model['prediction_probability'] * 100:.1f}%",
                f"{model['confidence'] * 100:.1f}%"
            ])
        
        table = Table(model_data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(table)
        elements.append(Spacer(1, 0.25 * inch))
    
    # Add historical summary if available
    if data.get('historical_summary'):
        elements.append(Paragraph("Historical Analysis", heading_style))
        elements.append(Spacer(1, 0.15 * inch))
        
        summary = data['historical_summary']
        summary_data = [
            ["Metric", "Value"],
            ["Total Predictions", str(summary.get('total', 0))],
            ["Rainy Days", str(summary.get('rainy_days', 0))],
            ["Non-Rainy Days", str(summary.get('non_rainy_days', 0))],
            ["Average Confidence", f"{summary.get('avg_confidence', 0) * 100:.1f}%"],
            ["Maximum Probability", f"{summary.get('max_probability', 0) * 100:.1f}%"]
        ]
        
        table = Table(summary_data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(table)
    
    # Add footer
    elements.append(Spacer(1, 0.5 * inch))
    footer_text = "This report is generated by Rainfall Prediction & Analytics System using ensemble machine learning models."
    elements.append(Paragraph(footer_text, normal_style))
    
    # Build PDF
    doc.build(elements)
    
    buffer.seek(0)
    return buffer
