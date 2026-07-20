import { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { HiOutlineCloudUpload, HiCheckCircle, HiOutlineExclamationCircle } from 'react-icons/hi';
import toast from 'react-hot-toast';
import { predictImage } from '../services/api';

export default function Prediction() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const onDrop = useCallback((acceptedFiles) => {
    const f = acceptedFiles[0];
    if (f) {
      setFile(f);
      setPreview(URL.createObjectURL(f));
      setResult(null);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.png', '.jpg', '.jpeg', '.webp'] },
    maxFiles: 1,
  });

  const handlePredict = async () => {
    if (!file) return;
    setLoading(true);
    try {
      const res = await predictImage(file);
      if (res.data.success) {
        setResult(res.data.prediction);
      } else {
        toast.error(res.data.error || 'Prediction failed');
      }
    } catch (err) {
      toast.error('Server error');
    } finally {
      setLoading(false);
    }
  };

  const getBgColor = (cls) => {
    if (cls === 'Cat') return '#FF6B9D';
    if (cls === 'Dog') return '#4169E1';
    if (cls === 'Fruit') return '#00C853';
    return '#FF3333'; // Default Error
  };

  const getEmoji = (cls) => {
    if (cls === 'Cat') return '🐱';
    if (cls === 'Dog') return '🐶';
    if (cls === 'Fruit') return '🍎';
    return '⚠️';
  };

  return (
    <div className="w-full max-w-6xl mx-auto flex flex-col gap-6 relative z-10">
      
      {/* Header */}
      <div className="brutal-card-static px-8 py-6 flex justify-between items-center" style={{ background: '#FF3333' }}>
        <div>
          <h2 className="text-3xl font-extrabold tracking-tight text-white mb-1 comic-shadow">
            🔬 Image Classification & Analysis
          </h2>
          <p className="text-white/80 text-sm font-semibold">Upload an image for deep neural network classification and OpenCV diagnostics.</p>
        </div>
        {file && (
          <button 
            onClick={() => { setFile(null); setPreview(null); setResult(null); }} 
            className="brutal-btn brutal-btn-white brutal-btn-small"
          >
            ↺ Reset Dashboard
          </button>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* Left Column: Input Panel */}
        <div className="lg:col-span-5 brutal-card-static p-6 flex flex-col h-full min-h-[500px]">
          <h3 className="text-lg font-extrabold text-black mb-5 flex items-center gap-2">
            <span className="brutal-badge brutal-badge-yellow">Step 1</span>
            Source Image
          </h3>
          
          <div 
            {...getRootProps()} 
            className={`brutal-dropzone flex-1 flex flex-col items-center justify-center relative overflow-hidden mb-6 ${isDragActive ? 'active' : ''}`}
          >
            <input {...getInputProps()} />
            {preview ? (
              <img src={preview} alt="Preview" className="absolute inset-0 w-full h-full object-contain bg-gray-100" />
            ) : (
              <div className="text-center p-8 relative z-10">
                <div className="w-20 h-20 mx-auto rounded-xl bg-yellow-300 flex items-center justify-center mb-5 brutal-float"
                     style={{ border: '3px solid #000', boxShadow: '3px 3px 0px #000' }}>
                  <HiOutlineCloudUpload className="text-4xl text-black" />
                </div>
                <p className="font-extrabold text-black text-lg mb-2">Drop your image here!</p>
                <p className="text-sm text-gray-500 font-semibold">PNG, JPG, WEBP • Max 10MB</p>
              </div>
            )}
          </div>

          <button 
            onClick={handlePredict} 
            disabled={!file || loading} 
            className="brutal-btn w-full text-lg py-4"
          >
            {loading ? '⏳ Analyzing Image...' : '🚀 Run Complete Analysis'}
          </button>
        </div>

        {/* Right Column: Results & Dashboard */}
        <div className="lg:col-span-7 flex flex-col gap-6">
          
          {result ? (
            <>
              {/* Classification Result Card */}
              <div className="brutal-card-static p-8 text-center relative brutal-animate-in"
                   style={{ 
                     background: getBgColor(result.class),
                     border: '3px solid #000',
                     borderRadius: '12px',
                     boxShadow: '6px 6px 0px #000' 
                   }}>
                <div className="absolute top-4 right-4 bg-white px-3 py-1 rounded-full font-bold text-xs flex items-center gap-1 border-2 border-black shadow-[2px_2px_0px_#000]">
                  <HiCheckCircle className="text-green-500 text-lg" />
                  {result.processing_ms}ms
                </div>
                
                <p className="text-sm text-white/90 uppercase tracking-widest font-bold mb-2">Primary Classification</p>
                <p className="text-6xl md:text-7xl font-black text-white mb-6 comic-shadow">
                  {getEmoji(result.class)} {result.class}
                </p>
                
                {/* Probability Bars */}
                {result.probabilities && (
                  <div className="bg-black/10 rounded-xl p-4 max-w-sm mx-auto" style={{ border: '2px solid rgba(255,255,255,0.4)' }}>
                    {Object.entries(result.probabilities).sort((a,b) => b[1]-a[1]).map(([cls, prob]) => (
                      <div key={cls} className="mb-2 last:mb-0">
                        <div className="flex justify-between text-xs font-bold text-white mb-1 uppercase tracking-wide">
                          <span>{cls}</span>
                          <span>{(prob * 100).toFixed(1)}%</span>
                        </div>
                        <div className="w-full bg-black/20 h-2.5 rounded-full overflow-hidden border border-white/30">
                          <div className="bg-white h-full" style={{ width: `${prob * 100}%` }}></div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Advanced Image Diagnostics */}
              {result.metrics && (
                <div className="brutal-card-static p-6 brutal-animate-in delay-100 bg-white">
                  <h3 className="text-lg font-extrabold text-black mb-6 flex items-center gap-2 border-b-2 border-black pb-2">
                    <span className="brutal-badge brutal-badge-blue">Diagnostics</span>
                    OpenCV Analysis Report
                  </h3>
                  
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                    {/* Basic Meta */}
                    <div className="brutal-stat col-span-2 md:col-span-2 flex flex-col justify-center bg-gray-50 p-4">
                      <div className="text-sm font-bold text-gray-500 uppercase tracking-wider mb-1">Dimensions</div>
                      <div className="text-xl font-black">{result.metrics.resolution || 'Unknown'}</div>
                      <div className="text-xs font-bold text-gray-400 mt-1">{result.metrics.filesize_kb?.toFixed(1) || 0} KB</div>
                    </div>
                    
                    {/* Dominant Color */}
                    <div className="brutal-stat col-span-2 md:col-span-2 flex items-center gap-4 bg-gray-50 p-4">
                      <div className="flex-1 text-left">
                        <div className="text-sm font-bold text-gray-500 uppercase tracking-wider mb-1">Dominant Color</div>
                        <div className="text-lg font-black mono uppercase">{result.metrics.dominant_color || '#000000'}</div>
                      </div>
                      <div className="w-16 h-16 rounded-lg border-2 border-black shadow-[3px_3px_0px_#000]"
                           style={{ backgroundColor: result.metrics.dominant_color || '#ccc' }}></div>
                    </div>
                  </div>

                  {/* Gauges */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {/* Brightness Gauge */}
                    <div className="p-4 border-2 border-black rounded-xl bg-yellow-50">
                      <div className="flex justify-between items-end mb-2">
                        <span className="font-bold uppercase text-xs tracking-wider">Brightness Level</span>
                        <span className="font-black text-xl">{(result.metrics.brightness * 100).toFixed(0)}%</span>
                      </div>
                      <div className="w-full bg-black/10 h-4 rounded-full overflow-hidden border-2 border-black">
                        <div className="h-full bg-gradient-to-r from-gray-800 to-yellow-400" 
                             style={{ width: `${(result.metrics.brightness || 0) * 100}%` }}></div>
                      </div>
                    </div>

                    {/* Sharpness Gauge */}
                    <div className="p-4 border-2 border-black rounded-xl bg-blue-50">
                      <div className="flex justify-between items-end mb-2">
                        <span className="font-bold uppercase text-xs tracking-wider">Sharpness Score</span>
                        <span className="font-black text-xl">{result.metrics.sharpness?.toFixed(0) || 0}</span>
                      </div>
                      <div className="w-full bg-black/10 h-4 rounded-full overflow-hidden border-2 border-black">
                        {/* Assuming a typical Laplacian variance > 100 is sharp */}
                        <div className="h-full bg-blue-500 transition-all" 
                             style={{ width: `${Math.min((result.metrics.sharpness || 0) / 500 * 100, 100)}%` }}></div>
                      </div>
                      <div className="text-right text-[10px] font-bold text-gray-400 mt-1 uppercase">Variance of Laplacian</div>
                    </div>
                  </div>
                </div>
              )}
            </>
          ) : (
            <div className="brutal-card-static h-full flex flex-col items-center justify-center text-gray-400 min-h-[500px]"
                 style={{ 
                   border: '3px dashed #ccc', 
                   background: 'repeating-linear-gradient(-45deg, transparent, transparent 10px, rgba(0,0,0,0.02) 10px, rgba(0,0,0,0.02) 11px)' 
                 }}>
              <div className="w-24 h-24 rounded-2xl bg-gray-100 flex items-center justify-center mb-5"
                   style={{ border: '3px solid #ddd' }}>
                <HiOutlineExclamationCircle className="text-5xl text-gray-300" />
              </div>
              <p className="font-black text-xl text-gray-400 mb-2">Awaiting Image</p>
              <p className="font-semibold text-sm text-gray-400 text-center max-w-xs">
                Upload an image on the left and run the analysis to view the diagnostic dashboard.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
