import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { HiOutlineClock, HiOutlineCloudUpload } from 'react-icons/hi';
import { getHistory } from '../services/api';

export default function PredictionHistory() {
  const [data, setData] = useState({ predictions: [], total: 0 });
  const [loading, setLoading] = useState(true);
  const navigate = useNavigate();

  useEffect(() => {
    getHistory({ page: 1, per_page: 50 })
      .then(res => {
        if (res.data.success) setData(res.data);
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="flex justify-center py-20">
        <div className="brutal-badge brutal-badge-yellow text-base px-6 py-3">⏳ Loading...</div>
      </div>
    );
  }

  if (data.total === 0) {
    return (
      <div className="flex justify-center items-center min-h-[60vh] w-full">
        <div className="brutal-card-static w-full max-w-3xl flex flex-col items-center text-center py-24 px-8">
          
          <div className="w-20 h-20 rounded-2xl bg-pink-400 flex items-center justify-center mb-8 brutal-float"
               style={{ border: '3px solid #000', boxShadow: '5px 5px 0px #000' }}>
            <HiOutlineClock className="w-10 h-10 text-white" />
          </div>
          
          <h2 className="text-4xl font-black tracking-tight text-black mb-4 comic-shadow">
            📋 Prediction History
          </h2>
          
          <p className="text-gray-600 text-base max-w-sm mx-auto mb-10 leading-relaxed font-semibold">
            No predictions have been stored yet. Upload an image to begin building your classification log.
          </p>
          
          <button onClick={() => navigate('/predict')} className="brutal-btn">
            <HiOutlineCloudUpload className="text-lg" /> New Prediction
          </button>
          
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-center items-start w-full">
      <div className="brutal-card-static w-full max-w-4xl p-8">
        <div className="flex items-center justify-between mb-8">
          <h2 className="text-3xl font-black text-black comic-shadow">📋 Recent Predictions</h2>
          <span className="brutal-badge brutal-badge-yellow">{data.total} Total</span>
        </div>

        <div className="space-y-4">
          {data.predictions.map((p, i) => {
            
            const getBgColor = (cls) => {
              if (cls === 'Cat') return '#FF6B9D';
              if (cls === 'Dog') return '#4169E1';
              if (cls === 'Fruit') return '#00C853';
              return '#FF3333';
            };

            const getEmoji = (cls) => {
              if (cls === 'Cat') return '🐱';
              if (cls === 'Dog') return '🐶';
              if (cls === 'Fruit') return '🍎';
              return '⚠️';
            };

            return (
            <div 
              key={p.id} 
              className="brutal-row brutal-animate-in"
              style={{ animationDelay: `${i * 60}ms` }}
            >
              <div className="flex items-center gap-4">
                {/* Class Icon */}
                <div className="w-12 h-12 rounded-lg flex items-center justify-center font-black text-lg text-white"
                     style={{ 
                       backgroundColor: getBgColor(p.predicted_class),
                       border: '3px solid #000',
                       boxShadow: '3px 3px 0px #000' 
                     }}>
                  {getEmoji(p.predicted_class)}
                </div>
                <div>
                  <p className="font-extrabold text-base text-black">{p.predicted_class}</p>
                  <div className="text-xs text-gray-500 font-semibold mono flex items-center gap-2 mt-1">
                    <span>{p.prediction_date}</span>
                    {p.resolution && (
                      <>
                        <span>•</span>
                        <span>{p.resolution}</span>
                      </>
                    )}
                    {p.dominant_color && (
                      <>
                        <span>•</span>
                        <div className="w-3 h-3 rounded-full border border-black inline-block" 
                             style={{ backgroundColor: p.dominant_color }}></div>
                      </>
                    )}
                  </div>
                </div>
              </div>
              <div className="text-right">
                <p className="font-black mono text-black text-lg">{(p.confidence * 100).toFixed(1)}%</p>
                <p className="text-xs text-gray-500 font-bold uppercase">Confidence</p>
              </div>
            </div>
          )})}
        </div>
      </div>
    </div>
  );
}
