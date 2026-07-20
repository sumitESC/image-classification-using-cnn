import { useState, useEffect } from 'react';
import { getMetrics } from '../services/api';
import { HiOutlineExclamationCircle, HiOutlineRefresh } from 'react-icons/hi';

export default function ModelMetrics() {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchMetrics = async () => {
    setLoading(true);
    try {
      const res = await getMetrics();
      if (res.data.success && res.data.metrics) {
        setMetrics(res.data.metrics);
      }
    } catch {
      // Ignored for UI
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchMetrics();
  }, []);

  if (loading) {
    return (
      <div className="flex justify-center py-20">
        <div className="brutal-badge brutal-badge-yellow text-base px-6 py-3">⏳ Loading metrics...</div>
      </div>
    );
  }

  if (!metrics || !metrics.test_accuracy) {
    return (
      <div className="flex justify-center items-center min-h-[60vh] w-full">
        <div className="brutal-card-static w-full max-w-4xl flex flex-col items-center text-center py-24 px-8">
          
          <div className="w-20 h-20 rounded-xl bg-red-400 flex items-center justify-center mb-8 brutal-wiggle"
               style={{ border: '3px solid #000', boxShadow: '5px 5px 0px #000' }}>
            <HiOutlineExclamationCircle className="w-10 h-10 text-white" />
          </div>
          
          <h2 className="text-4xl font-black tracking-tight text-black mb-4 comic-shadow">
            📊 No Metrics Found
          </h2>
          
          <p className="text-gray-600 text-base max-w-sm mx-auto mb-10 leading-relaxed font-semibold">
            Train and evaluate the model to generate accuracy, loss, confusion matrix, and ROC metrics.
          </p>
          
          <button onClick={fetchMetrics} className="brutal-btn brutal-btn-blue">
            <HiOutlineRefresh className="text-lg" /> Refresh Metrics
          </button>
          
        </div>
      </div>
    );
  }

  const statCards = [
    { label: 'Test Accuracy', value: `${(metrics.test_accuracy * 100).toFixed(2)}%`, color: '#00C853' },
    { label: 'Test Loss', value: metrics.test_loss.toFixed(4), color: '#FF3333' },
    { label: 'F1 — Cat 🐱', value: metrics.classification_report['Cat']['f1-score'].toFixed(2), color: '#FF6B9D' },
    { label: 'F1 — Dog 🐶', value: metrics.classification_report['Dog']['f1-score'].toFixed(2), color: '#4169E1' },
  ];

  return (
    <div className="w-full max-w-4xl mx-auto flex flex-col gap-6">
      
      {/* Header */}
      <div className="brutal-card-static px-8 py-6 flex items-center justify-between" style={{ background: '#00C853' }}>
        <div>
          <h2 className="text-3xl font-extrabold tracking-tight text-black mb-1 comic-shadow">
            📊 Model Metrics
          </h2>
          <p className="text-black/60 text-sm font-semibold">Evaluation results from the trained CNN model.</p>
        </div>
        <button onClick={fetchMetrics} className="brutal-btn brutal-btn-white brutal-btn-small">
          <HiOutlineRefresh className="text-lg" /> Refresh
        </button>
      </div>

      {/* Metrics Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {statCards.map((stat, i) => (
          <div 
            key={i} 
            className="brutal-stat brutal-animate-in"
            style={{ animationDelay: `${i * 100}ms`, background: stat.color }}
          >
            <div className="brutal-stat-label text-white/70">{stat.label}</div>
            <div className="brutal-stat-value text-white">{stat.value}</div>
          </div>
        ))}
      </div>

      {/* Classification Report Card */}
      <div className="brutal-card-static p-8">
        <h3 className="text-xl font-extrabold text-black mb-6 flex items-center gap-2">
          <span className="brutal-badge brutal-badge-yellow">📋</span>
          Classification Report
        </h3>

        <div className="space-y-3">
          {['Cat', 'Dog'].map((cls) => {
            const report = metrics.classification_report[cls];
            return (
              <div key={cls} className="brutal-row">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-lg flex items-center justify-center text-lg font-black text-white"
                       style={{ 
                         background: cls === 'Cat' ? '#FF6B9D' : '#4169E1',
                         border: '2px solid #000', 
                         boxShadow: '2px 2px 0px #000' 
                       }}>
                    {cls === 'Cat' ? '🐱' : '🐶'}
                  </div>
                  <span className="font-extrabold text-black text-lg">{cls}</span>
                </div>
                <div className="flex gap-6">
                  <div className="text-center">
                    <p className="text-xs font-bold text-gray-500 uppercase">Precision</p>
                    <p className="font-black mono text-black">{report['precision'].toFixed(2)}</p>
                  </div>
                  <div className="text-center">
                    <p className="text-xs font-bold text-gray-500 uppercase">Recall</p>
                    <p className="font-black mono text-black">{report['recall'].toFixed(2)}</p>
                  </div>
                  <div className="text-center">
                    <p className="text-xs font-bold text-gray-500 uppercase">F1</p>
                    <p className="font-black mono text-black">{report['f1-score'].toFixed(2)}</p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
