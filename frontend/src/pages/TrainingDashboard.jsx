import { useState, useEffect } from 'react';
import { HiOutlinePlay, HiOutlineStop, HiOutlineChartSquareBar } from 'react-icons/hi';
import toast from 'react-hot-toast';
import { startTraining, stopTraining, getTrainingStatus } from '../services/api';
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer
} from 'recharts';

export default function TrainingDashboard() {
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [epochs, setEpochs] = useState(10);
  const [batchSize, setBatchSize] = useState(32);

  const fetchStatus = async () => {
    try {
      const res = await getTrainingStatus();
      if (res.data.success) setStatus(res.data);
    } catch {
      toast.error('Failed to get training status');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchStatus();
    const interval = setInterval(() => {
      if (status?.is_training) fetchStatus();
    }, 2000);
    return () => clearInterval(interval);
  }, [status?.is_training]);

  const handleStart = async () => {
    try {
      setLoading(true);
      const res = await startTraining({ epochs, batch_size: batchSize });
      if (res.data.success) {
        toast.success('Training started!');
        fetchStatus();
      } else {
        toast.error(res.data.error || 'Failed to start');
      }
    } catch (err) {
      toast.error('Failed to start training');
    } finally {
      setLoading(false);
    }
  };

  const handleStop = async () => {
    if (!window.confirm('Are you sure you want to stop training?')) return;
    try {
      setLoading(true);
      const res = await stopTraining();
      if (res.data.success) fetchStatus();
    } catch {
      toast.error('Failed to stop training');
    } finally {
      setLoading(false);
    }
  };

  const isTraining = status?.is_training || false;

  const getTrainingMessage = () => {
    if (!isTraining) return 'No training has been started yet. Configure the session and hit start when ready.';
    if (status?.message) return status.message;
    
    if (status?.current_epoch > 0 && status?.total_epochs) {
      const remaining = status.total_epochs - status.current_epoch;
      let etaStr = '';
      if (status.metrics?.elapsed_seconds) {
        const secondsPerEpoch = status.metrics.elapsed_seconds;
        const totalEtaSeconds = remaining * secondsPerEpoch;
        const etaMins = Math.round(totalEtaSeconds / 60);
        if (etaMins > 0) etaStr = ` • ETA: ~${etaMins} mins`;
        else if (remaining === 0) etaStr = ` • Finishing up...`;
        else etaStr = ` • ETA: < 1 min`;
      }
      
      if (remaining === 0) return 'Training complete! Finalizing metrics...';
      return `Currently training Epoch ${status.current_epoch + 1} of ${status.total_epochs}...${etaStr}`;
    }
    
    return 'Initializing training pipeline... (This may take a minute before the first epoch completes)';
  };

  const progressPercent = isTraining && status?.total_epochs 
    ? (status.current_epoch / status.total_epochs) * 100 
    : 0;

  return (
    <div className="w-full max-w-5xl mx-auto flex flex-col gap-6">
      
      {/* Header */}
      <div className="brutal-card-static px-8 py-6" style={{ background: '#FFD700' }}>
        <h2 className="text-3xl font-extrabold tracking-tight text-black mb-1 comic-shadow">
          🎯 Training Dashboard
        </h2>
        <p className="text-black/60 text-sm font-semibold">
          Tune hyperparameters and monitor model training progress in real time.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        
        {/* Control Panel */}
        <div className="brutal-card-static p-8 flex flex-col justify-between" style={{ minHeight: '420px' }}>
          <div>
            <div className="flex items-center gap-3 mb-4">
              <span className={`brutal-badge ${isTraining ? 'brutal-badge-green' : 'brutal-badge-offline'}`}>
                {isTraining ? '🔥 Training' : '💤 Idle'}
              </span>
            </div>
            
            <h3 className="text-xl font-extrabold text-black mb-2">
              {isTraining ? 'Training in Progress' : 'System Idle'}
            </h3>
            <p className="text-gray-600 text-sm leading-relaxed mb-6 font-semibold">
              {getTrainingMessage()}
            </p>

            {/* Config Inputs (only when not training) */}
            {!isTraining && (
              <div className="grid grid-cols-2 gap-4 mb-6">
                <div>
                  <label className="text-xs font-bold text-gray-500 uppercase tracking-wider mb-2 block">Epochs</label>
                  <input 
                    type="number" 
                    value={epochs} 
                    onChange={e => setEpochs(Number(e.target.value))}
                    min={1} max={100}
                    className="brutal-input"
                  />
                </div>
                <div>
                  <label className="text-xs font-bold text-gray-500 uppercase tracking-wider mb-2 block">Batch Size</label>
                  <input 
                    type="number" 
                    value={batchSize} 
                    onChange={e => setBatchSize(Number(e.target.value))}
                    min={1} max={256}
                    className="brutal-input"
                  />
                </div>
              </div>
            )}
          </div>
          
          <div className="space-y-4">
            {!isTraining ? (
              <button onClick={handleStart} disabled={loading} className="brutal-btn brutal-btn-green w-full">
                <HiOutlinePlay className="text-lg" /> 🚀 Start Training
              </button>
            ) : (
              <button onClick={handleStop} disabled={loading} className="brutal-btn brutal-btn-danger w-full">
                <HiOutlineStop className="text-lg" /> Stop Training
              </button>
            )}

            {/* Progress Bar */}
            <div className="brutal-progress">
              <div 
                className="brutal-progress-bar"
                style={{ width: `${progressPercent}%` }}
              />
            </div>
            
            <div className="flex justify-between text-xs font-bold text-gray-500 mono">
              <span>Epochs: {epochs}</span>
              <span>Batch: {batchSize}</span>
              <span>{Math.round(progressPercent)}%</span>
            </div>
          </div>
        </div>

        {/* Chart Panel */}
        <div className="brutal-card-static p-8 flex flex-col justify-center items-center text-center" style={{ minHeight: '420px' }}>
          {status?.all_epochs?.length > 0 ? (
            <div className="w-full h-full flex flex-col">
              <h3 className="text-sm font-extrabold text-black mb-4 self-start flex items-center gap-2">
                <span className="brutal-badge brutal-badge-yellow">📈</span>
                Accuracy Over Epochs
              </h3>
              <div className="flex-1 w-full min-h-[250px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={status.all_epochs}>
                    <XAxis dataKey="epoch" stroke="#000" strokeWidth={2} tick={{ fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 12 }} />
                    <YAxis domain={[0, 1]} stroke="#000" strokeWidth={2} tick={{ fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 12 }} />
                    <Tooltip 
                      contentStyle={{ 
                        background: '#FFD700', 
                        border: '3px solid #000', 
                        borderRadius: '8px', 
                        boxShadow: '4px 4px 0px #000',
                        color: '#000',
                        fontFamily: "'Space Grotesk', sans-serif",
                        fontWeight: 700
                      }} 
                    />
                    <Line type="monotone" dataKey="accuracy" stroke="#FF3333" strokeWidth={4} dot={{ fill: '#FF3333', stroke: '#000', strokeWidth: 2, r: 5 }} />
                    <Line type="monotone" dataKey="val_accuracy" stroke="#4169E1" strokeWidth={4} strokeDasharray="8 4" dot={{ fill: '#4169E1', stroke: '#000', strokeWidth: 2, r: 5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="flex gap-6 justify-center mt-4">
                <span className="flex items-center gap-2 text-xs font-bold">
                  <span className="w-4 h-4 rounded" style={{ background: '#FF3333', border: '2px solid #000' }}></span>
                  Train Accuracy
                </span>
                <span className="flex items-center gap-2 text-xs font-bold">
                  <span className="w-4 h-4 rounded" style={{ background: '#4169E1', border: '2px solid #000' }}></span>
                  Val Accuracy
                </span>
              </div>
            </div>
          ) : (
            <>
              <div className="w-20 h-20 rounded-xl bg-yellow-300 flex items-center justify-center mb-6 brutal-float"
                   style={{ border: '3px solid #000', boxShadow: '5px 5px 0px #000' }}>
                <HiOutlineChartSquareBar className="w-10 h-10 text-black" />
              </div>
              <h3 className="text-xl font-extrabold text-black mb-2">No Training Data Yet</h3>
              <p className="text-gray-500 text-sm max-w-xs leading-relaxed font-semibold">
                Training curves and loss/accuracy summaries will appear here once the run starts.
              </p>
            </>
          )}
        </div>

      </div>
    </div>
  );
}
