import { HiArrowLeft } from 'react-icons/hi';
import { useLocation, useNavigate } from 'react-router-dom';
import { useState, useEffect } from 'react';
import { checkHealth } from '../services/api';

const pageTitles = {
  '/': '🏠 Hub',
  '/predict': '🔬 Classification',
  '/history': '📋 History',
  '/dataset': '📦 Dataset',
  '/training': '🎯 Training',
  '/metrics': '📊 Metrics',
  '/about': '⚙️ Settings',
};

export default function Navbar() {
  const location = useLocation();
  const navigate = useNavigate();
  const title = pageTitles[location.pathname] || 'ImageBrain';
  const [apiOnline, setApiOnline] = useState(false);

  useEffect(() => {
    checkHealth().then(() => setApiOnline(true)).catch(() => setApiOnline(false));
  }, [location]);

  return (
    <nav className="brutal-nav">
      {location.pathname !== '/' && (
        <button 
          onClick={() => navigate('/')} 
          className="brutal-btn brutal-btn-white brutal-btn-small !rounded-full"
        >
          <HiArrowLeft /> Hub
        </button>
      )}

      <h2 className="text-lg font-extrabold tracking-tight text-black mx-2"
          style={{ fontFamily: "'Outfit', sans-serif" }}
      >
        {title}
      </h2>
      
      <div className={`brutal-badge ${apiOnline ? 'brutal-badge-green' : 'brutal-badge-offline'}`}>
        <span className={`inline-block w-2 h-2 rounded-full ${apiOnline ? 'bg-green-700 brutal-pulse' : 'bg-gray-400'}`}></span>
        {apiOnline ? 'Online' : 'Offline'}
      </div>

      <div className="w-10 h-10 rounded-full bg-red-500 text-white flex items-center justify-center font-extrabold text-sm"
           style={{ border: '3px solid #000', boxShadow: '2px 2px 0px #000', fontFamily: "'Outfit', sans-serif" }}
      >
        AI
      </div>
    </nav>
  );
}
