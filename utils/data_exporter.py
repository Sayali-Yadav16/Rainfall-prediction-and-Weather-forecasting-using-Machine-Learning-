import csv
from io import StringIO
from datetime import datetime

def export_to_csv(data):
    """Export data to CSV format"""
    output = StringIO()
    writer = csv.writer(output)
    
    if data.get('type') == 'historical' and data.get('records'):
        # Write headers
        writer.writerow([
            'Date', 'City', 'Temperature', 'Humidity', 'Pressure',
            'Wind Speed', 'Prediction', 'Probability', 'Confidence'
        ])
        
        # Write data rows
        for record in data['records']:
            writer.writerow([
                record.get('created_at', '').strftime('%Y-%m-%d %H:%M:%S'),
                record.get('city_name', ''),
                f"{record.get('temperature', 0):.1f}",
                f"{record.get('humidity', 0):.1f}",
                f"{record.get('pressure', 0):.1f}",
                f"{record.get('wind_speed', 0):.1f}",
                'Rain' if record.get('predicted_class') else 'No Rain',
                f"{record.get('predicted_probability', 0) * 100:.1f}%",
                f"{record.get('confidence_score', 0) * 100:.1f}%"
            ])
    
    elif data.get('type') == 'model_metrics' and data.get('metrics'):
        writer.writerow(['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score'])
        for metric in data['metrics']:
            writer.writerow([
                metric.get('model_name', ''),
                f"{metric.get('accuracy', 0) * 100:.2f}%",
                f"{metric.get('precision', 0) * 100:.2f}%",
                f"{metric.get('recall', 0) * 100:.2f}%",
                f"{metric.get('f1_score', 0) * 100:.2f}%"
            ])
    
    output.seek(0)
    
    # Convert StringIO to BytesIO for Flask send_file
    from io import BytesIO
    bytes_output = BytesIO()
    bytes_output.write(output.getvalue().encode('utf-8'))
    bytes_output.seek(0)
    
    return bytes_output