 
// Chart Management
class ChartManager {
    constructor() {
        this.charts = {};
    }

    createPredictionChart(elementId, data) {
        const ctx = document.getElementById(elementId).getContext('2d');
        this.charts[elementId] = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Rain Probability', 'No Rain Probability'],
                datasets: [{
                    data: [data.probability * 100, (1 - data.probability) * 100],
                    backgroundColor: ['#4cc9f0', '#f72585'],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom'
                    },
                    tooltip: {
                        callbacks: {
                            label: (context) => {
                                return `${context.raw.toFixed(1)}%`;
                            }
                        }
                    }
                }
            }
        });
    }

    createModelComparisonChart(elementId, data) {
        const ctx = document.getElementById(elementId).getContext('2d');
        this.charts[elementId] = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
                datasets: data.models.map((model, index) => ({
                    label: model.name,
                    data: [model.accuracy, model.precision, model.recall, model.f1_score],
                    backgroundColor: `rgba(${index * 50}, ${100 + index * 30}, 200, 0.2)`,
                    borderColor: `rgb(${index * 50}, ${100 + index * 30}, 200)`,
                    borderWidth: 2
                }))
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 1
                    }
                }
            }
        });
    }

    createHistoricalTrendChart(elementId, data) {
        const ctx = document.getElementById(elementId).getContext('2d');
        this.charts[elementId] = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.labels,
                datasets: [{
                    label: 'Rainfall (mm)',
                    data: data.rainfall,
                    borderColor: '#4361ee',
                    backgroundColor: 'rgba(67, 97, 238, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4
                }, {
                    label: 'Probability',
                    data: data.probability,
                    borderColor: '#f72585',
                    backgroundColor: 'rgba(247, 37, 133, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4,
                    yAxisID: 'y1'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: 'Rainfall (mm)'
                        }
                    },
                    y1: {
                        beginAtZero: true,
                        max: 1,
                        position: 'right',
                        title: {
                            display: true,
                            text: 'Probability'
                        },
                        grid: {
                            drawOnChartArea: false
                        }
                    }
                }
            }
        });
    }

    createFeatureImportanceChart(elementId, data) {
        const ctx = document.getElementById(elementId).getContext('2d');
        this.charts[elementId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.features,
                datasets: [{
                    label: 'Importance',
                    data: data.importance,
                    backgroundColor: 'rgba(67, 97, 238, 0.7)',
                    borderColor: '#4361ee',
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 1,
                        title: {
                            display: true,
                            text: 'Importance Score'
                        }
                    }
                }
            }
        });
    }

    destroyChart(elementId) {
        if (this.charts[elementId]) {
            this.charts[elementId].destroy();
            delete this.charts[elementId];
        }
    }
}

// Initialize chart manager
const chartManager = new ChartManager();