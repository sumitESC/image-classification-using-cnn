import { useState, useEffect } from 'react';
import { HiOutlineServer, HiOutlineChip, HiOutlineDatabase, HiOutlineTrash, HiOutlineCheckCircle, HiOutlineExclamationCircle } from 'react-icons/hi';
import toast from 'react-hot-toast';
import { checkHealth, getDatasetStats, clearAllHistory } from '../services/api';

export default function About() {
  const [health, setHealth] = useState(null);
  const [dataset, setDataset] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchData = async () => {
    try {
      setLoading(true);
      const [healthRes, datasetRes] = await Promise.all([
        checkHealth().catch(() => ({ data: null })),
        getDatasetStats().catch(() => ({ data: null }))
      ]);
      
      if (healthRes.data?.success) setHealth(healthRes.data);
      if (datasetRes.data?.success) setDataset(datasetRes.data.stats);
    } catch (err) {
      toast.error('Failed to load system settings');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  const handleClearHistory = async () => {
    if (!window.confirm('Are you absolutely sure you want to delete all prediction history? This cannot be undone.')) return;
    
    try {
      const res = await clearAllHistory();
      if (res.data.success) {
        toast.success('Prediction history cleared!');
      } else {
        toast.error('Failed to clear history');
      }
    } catch (err) {
      toast.error('An error occurred');
    }
  };

  if (loading) {
    return (
      <div className="flex justify-center py-20">
        <div className="brutal-badge brutal-badge-yellow text-base px-6 py-3">⏳ Loading system status...</div>
      </div>
    );
  }

  const isModelLoaded = health?.model?.loaded;
  const isDbHealthy = health?.database === 'healthy';

  return (
    <div className="flex flex-col items-center w-full max-w-4xl mx-auto gap-6">
      
      {/* Header */}
      <div className="brutal-card-static w-full px-8 py-6" style={{ background: '#7C4DFF' }}>
        <h2 className="text-3xl font-extrabold tracking-tight text-white mb-1 comic-shadow">
          ⚙️ System Settings
        </h2>
        <p className="text-white/70 text-sm font-semibold">
          Monitor backend health, model status, and manage system data.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 w-full">
        
        {/* Server Status */}
        <div className="brutal-card-static brutal-animate-in">
          <div className="flex items-center justify-between mb-6">
            <div className="flex items-center gap-3 text-black">
              <div className="w-10 h-10 rounded-lg bg-green-400 flex items-center justify-center"
                   style={{ border: '3px solid #000', boxShadow: '3px 3px 0px #000' }}>
                <HiOutlineServer className="w-5 h-5 text-black" />
              </div>
              <h3 className="text-xl font-extrabold">Server Health</h3>
            </div>
            <span className={`brutal-badge ${health ? 'brutal-badge-green' : 'brutal-badge-red'}`}>
              {health ? '✅ Online' : '❌ Offline'}
            </span>
          </div>
          
          <div className="space-y-1">
            <div className="brutal-kv-row">
              <span className="brutal-kv-label">Uptime</span>
              <span className="brutal-kv-value">{health?.server?.uptime || 'N/A'}</span>
            </div>
            <div className="brutal-kv-row">
              <span className="brutal-kv-label">Python Version</span>
              <span className="brutal-kv-value">{health?.server?.python_version || 'N/A'}</span>
            </div>
            <div className="brutal-kv-row">
              <span className="brutal-kv-label">Platform</span>
              <span className="brutal-kv-value">{health?.server?.platform || 'N/A'}</span>
            </div>
          </div>
        </div>

        {/* Model Status */}
        <div className="brutal-card-static brutal-animate-in delay-100">
          <div className="flex items-center justify-between mb-6">
            <div className="flex items-center gap-3 text-black">
              <div className="w-10 h-10 rounded-lg bg-blue-400 flex items-center justify-center"
                   style={{ border: '3px solid #000', boxShadow: '3px 3px 0px #000' }}>
                <HiOutlineChip className="w-5 h-5 text-black" />
              </div>
              <h3 className="text-xl font-extrabold">Neural Network</h3>
            </div>
            {isModelLoaded ? (
              <span className="brutal-badge brutal-badge-green">✅ Loaded</span>
            ) : (
              <span className="brutal-badge brutal-badge-red">❌ Not Found</span>
            )}
          </div>
          
          <div className="space-y-1">
            <div className="brutal-kv-row">
              <span className="brutal-kv-label">Status</span>
              <span className="brutal-kv-value">{isModelLoaded ? 'In Memory' : 'Not Found'}</span>
            </div>
            <div className="brutal-kv-row">
              <span className="brutal-kv-label">Input Shape</span>
              <span className="brutal-kv-value">
                {isModelLoaded && health.model.info?.input_shape 
                  ? (Array.isArray(health.model.info.input_shape) 
                      ? health.model.info.input_shape.join(' × ') 
                      : String(health.model.info.input_shape))
                  : 'Unknown'}
              </span>
            </div>
            <div className="brutal-kv-row">
              <span className="brutal-kv-label">Parameters</span>
              <span className="brutal-kv-value">
                {isModelLoaded && health.model.info ? 'Trained' : 'Untrained'}
              </span>
            </div>
          </div>
        </div>

        {/* Database & Storage */}
        <div className="brutal-card-static brutal-animate-in delay-200 md:col-span-2">
          <div className="flex items-center justify-between mb-6">
            <div className="flex items-center gap-3 text-black">
              <div className="w-10 h-10 rounded-lg bg-yellow-400 flex items-center justify-center"
                   style={{ border: '3px solid #000', boxShadow: '3px 3px 0px #000' }}>
                <HiOutlineDatabase className="w-5 h-5 text-black" />
              </div>
              <h3 className="text-xl font-extrabold">Data Management</h3>
            </div>
            <span className={`brutal-badge ${isDbHealthy ? 'brutal-badge-green' : 'brutal-badge-red'}`}>
              {isDbHealthy ? '✅ DB Connected' : '❌ DB Error'}
            </span>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            <div className="space-y-1">
              <div className="brutal-kv-row">
                <span className="brutal-kv-label">Training Images</span>
                <span className="brutal-kv-value">{dataset?.train?.total?.toLocaleString() || 0}</span>
              </div>
              <div className="brutal-kv-row">
                <span className="brutal-kv-label">Validation Images</span>
                <span className="brutal-kv-value">{dataset?.validation?.total?.toLocaleString() || 0}</span>
              </div>
              <div className="brutal-kv-row">
                <span className="brutal-kv-label">Total Classes</span>
                <span className="brutal-kv-value">3 (Cat, Dog, Fruit)</span>
              </div>
            </div>
            
            <div className="flex flex-col justify-center p-6 rounded-xl" style={{ border: '3px dashed #FF3333', background: '#fff5f5' }}>
              <p className="text-sm text-gray-600 leading-relaxed mb-4 font-semibold">
                ⚠️ Clear your prediction history to free up space or reset the dashboard. This cannot be undone!
              </p>
              <button 
                onClick={handleClearHistory} 
                className="brutal-btn brutal-btn-danger w-full"
              >
                <HiOutlineTrash className="text-lg" /> 🗑️ Clear History
              </button>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}
