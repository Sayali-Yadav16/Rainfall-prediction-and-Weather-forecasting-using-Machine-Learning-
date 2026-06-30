 // Dashboard Management
class DashboardManager {
    constructor() {
        this.updateInterval = null;
        this.init();
    }

    init() {
        this.loadStats();
        this.loadCharts();
        this.startRealTimeUpdates();
    }

    async loadStats() {
        try {
            const response = await fetch('/api/dashboard/stats');
            const data = await response.json();
            this.updateStats(data);
        } catch (error) {
            console.error('Error loading stats:', error);
        }
    }

    updateStats(data) {
        document.querySelectorAll('[data-stat]').forEach(element => {
            const stat = element.dataset.stat;
            if (data[stat] !== undefined) {
                element.textContent = data[stat];
            }
        });
    }

    async loadCharts() {
        try {
            const response = await fetch('/api/dashboard/charts');
            const data = await response.json();
            
            // Create various charts
            if (data.historical) {
                chartManager.createHistoricalTrendChart('historicalChart', data.historical);
            }
            
            if (data.models) {
                chartManager.createModelComparisonChart('modelComparisonChart', data.models);
            }
            
            if (data.features) {
                chartManager.createFeatureImportanceChart('featureImportanceChart', data.features);
            }
        } catch (error) {
            console.error('Error loading charts:', error);
        }
    }

    startRealTimeUpdates() {
        this.updateInterval = setInterval(() => {
            this.loadStats();
        }, 30000); // Update every 30 seconds
    }

    stopRealTimeUpdates() {
        if (this.updateInterval) {
            clearInterval(this.updateInterval);
            this.updateInterval = null;
        }
    }
}

// Prediction Form Handler
class PredictionFormHandler {
    constructor() {
        this.form = document.getElementById('predictionForm');
        this.resultContainer = document.getElementById('predictionResult');
        this.init();
    }

    init() {
        if (this.form) {
            this.form.addEventListener('submit', (e) => this.handleSubmit(e));
        }
    }

    async handleSubmit(e) {
        e.preventDefault();
        
        const formData = new FormData(this.form);
        const data = Object.fromEntries(formData.entries());
        
        // Show loading state
        this.showLoading();
        
        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });
            
            const result = await response.json();
            this.displayResult(result);
        } catch (error) {
            console.error('Error making prediction:', error);
            this.showError('Failed to make prediction. Please try again.');
        }
    }

    showLoading() {
        this.resultContainer.innerHTML = `
            <div class="text-center p-4">
                <div class="spinner mx-auto"></div>
                <p class="mt-3">Analyzing weather patterns...</p>
            </div>
        `;
    }

    displayResult(result) {
        const predictionClass = result.prediction ? 'rain' : 'no-rain';
        const probabilityPercent = (result.probability * 100).toFixed(1);
        const confidencePercent = (result.confidence * 100).toFixed(1);
        
        this.resultContainer.innerHTML = `
            <div class="prediction-result prediction-${predictionClass} fade-in">
                <h3>${result.prediction ? '🌧️ Rain Predicted' : '☀️ No Rain Predicted'}</h3>
                <div class="stat-value">${probabilityPercent}%</div>
                <p>Rain Probability</p>
                
                <div class="confidence-meter">
                    <div class="confidence-fill" style="width: ${confidencePercent}%"></div>
                </div>
                <p>Confidence: ${confidencePercent}%</p>
                
                <div class="model-breakdown mt-4">
                    <h4>Model Predictions</h4>
                    <div class="row mt-3">
                        ${Object.entries(result.model_predictions).map(([model, pred]) => `
                            <div class="col-md-6 mb-2">
                                <div class="card p-2">
                                    <strong>${model.replace('_', ' ')}</strong>
                                    <span class="${pred.prediction ? 'text-primary' : 'text-warning'}">
                                        ${pred.prediction ? 'Rain' : 'No Rain'}
                                    </span>
                                    <small>${(pred.probability * 100).toFixed(1)}% confidence</small>
                                </div>
                            </div>
                        `).join('')}
                    </div>
                </div>
            </div>
        `;
        
        // Create probability chart
        chartManager.createPredictionChart('probabilityChart', {
            probability: result.probability
        });
    }

    showError(message) {
        this.resultContainer.innerHTML = `
            <div class="alert alert-danger fade-in">
                <i class="fas fa-exclamation-circle"></i>
                ${message}
            </div>
        `;
    }
}

// Initialize dashboard when page loads
document.addEventListener('DOMContentLoaded', () => {
    if (document.getElementById('dashboard')) {
        window.dashboardManager = new DashboardManager();
    }
    
    if (document.getElementById('predictionForm')) {
        window.predictionHandler = new PredictionFormHandler();
    }
});