import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { HiOutlineCloudUpload, HiOutlineDatabase, HiOutlineAcademicCap, HiOutlineChartSquareBar, HiOutlineClock, HiOutlineCog } from 'react-icons/hi';
import { FaBrain } from 'react-icons/fa';

import comicCat from '../assets/comic_cat.png';
import comicDog from '../assets/comic_dog.png';
import comicPaw from '../assets/comic_paw.png';
import comicStar from '../assets/comic_star.png';

export default function Home() {
  const [loading, setLoading] = useState(true);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => {
      setProgress((oldProgress) => {
        if (oldProgress === 100) {
          clearInterval(timer);
          setTimeout(() => setLoading(false), 400);
          return 100;
        }
        const diff = Math.random() * 10 + 5;
        return Math.min(oldProgress + diff, 100);
      });
    }, 100);
    return () => clearInterval(timer);
  }, []);

  if (loading) {
    return (
      <div className="flex justify-center items-center min-h-[70vh] w-full relative">
        {/* Floating comic images during loading */}
        <img src={comicCat} alt="" className="comic-float-element" style={{ top: '5%', left: '5%', width: '100px', animationDelay: '0s', transform: 'rotate(-15deg)' }} />
        <img src={comicDog} alt="" className="comic-float-element" style={{ top: '10%', right: '8%', width: '110px', animationDelay: '1s', transform: 'rotate(10deg)' }} />
        
        <div className="brutal-card-static w-full max-w-2xl flex flex-col items-center text-center py-20 px-10 relative z-10">
          
          <div className="w-24 h-24 rounded-2xl flex items-center justify-center mb-8 bg-yellow-300 brutal-float"
               style={{ border: '3px solid #000', boxShadow: '5px 5px 0px #000' }}>
            <FaBrain className="text-5xl text-black" />
          </div>
          
          <h2 className="text-4xl font-extrabold tracking-tight text-black mb-4 comic-shadow">
            LOADING...
          </h2>
          
          <p className="text-gray-600 text-base max-w-sm mx-auto mb-10 leading-relaxed font-semibold">
            Preparing model weights, dataset summaries, and prediction workspace.
          </p>
          
          <div className="brutal-progress w-72">
            <div 
              className="brutal-progress-bar"
              style={{ width: `${progress}%` }}
            />
          </div>
          
          <p className="mt-4 text-sm font-bold text-gray-500 mono">{Math.round(progress)}%</p>
        </div>
      </div>
    );
  }

  const tools = [
    { name: 'Prediction', path: '/predict', icon: HiOutlineCloudUpload, desc: 'Classify new images', color: '#FF3333', emoji: '🔬' },
    { name: 'Dataset', path: '/dataset', icon: HiOutlineDatabase, desc: 'Browse training data', color: '#4169E1', emoji: '📦' },
    { name: 'Training', path: '/training', icon: HiOutlineAcademicCap, desc: 'Train the CNN model', color: '#FFD700', emoji: '🎯' },
    { name: 'Metrics', path: '/metrics', icon: HiOutlineChartSquareBar, desc: 'Model evaluation', color: '#00C853', emoji: '📊' },
    { name: 'History', path: '/history', icon: HiOutlineClock, desc: 'Past classifications', color: '#FF6B9D', emoji: '📋' },
    { name: 'Settings', path: '/about', icon: HiOutlineCog, desc: 'System configuration', color: '#7C4DFF', emoji: '⚙️' },
  ];

  return (
    <div className="flex flex-col justify-center items-center min-h-[70vh] w-full relative overflow-hidden">

      {/* Hero Section */}
      <div className="text-center mb-14 relative z-10">
        {/* Sticker Badge */}
        <div className="inline-block mb-6">
          <span className="sticker bg-yellow-300">✨ New — v2.0 Released!</span>
        </div>
        
        <div className="w-20 h-20 mx-auto rounded-2xl flex items-center justify-center mb-8 bg-red-500 brutal-float"
             style={{ border: '3px solid #000', boxShadow: '5px 5px 0px #000' }}>
          <FaBrain className="text-4xl text-white" />
        </div>
        
        <h1 className="text-5xl md:text-6xl font-black tracking-tight text-black mb-5 comic-shadow">
          Welcome to ImageBrain
        </h1>
        <p className="text-gray-600 text-lg max-w-lg mx-auto leading-relaxed font-semibold">
          Select a module below to manage your dataset, train the neural network, or classify images.
        </p>
      </div>

      {/* Comic Tool Grid */}
      <div className="grid grid-cols-2 md:grid-cols-3 gap-6 max-w-4xl w-full relative z-10">
        {tools.map((tool, index) => (
          <Link 
            key={tool.name}
            to={tool.path}
            className="brutal-card brutal-animate-in group cursor-pointer flex flex-col items-center text-center p-8"
            style={{ animationDelay: `${(index + 1) * 100}ms` }}
          >
            {/* Colored icon box */}
            <div className="mb-5 w-16 h-16 rounded-xl flex items-center justify-center group-hover:brutal-wiggle transition-transform"
                 style={{ 
                   backgroundColor: tool.color, 
                   border: '3px solid #000', 
                   boxShadow: '3px 3px 0px #000' 
                 }}>
              <tool.icon className="w-8 h-8 text-white" />
            </div>
            
            <div className="text-2xl mb-2">{tool.emoji}</div>
            <h3 className="text-lg font-extrabold text-black mb-2">{tool.name}</h3>
            <p className="text-sm text-gray-500 font-semibold">{tool.desc}</p>
          </Link>
        ))}
      </div>

      {/* Stats Row */}
      <div className="flex gap-6 mt-12 flex-wrap justify-center relative z-10">
        {[
          { value: '25K+', label: 'Images Trained' },
          { value: '95%+', label: 'Accuracy' },
          { value: 'CNN', label: 'Architecture' },
        ].map((stat, i) => (
          <div key={i} className="brutal-stat brutal-animate-in min-w-[140px]" style={{ animationDelay: `${700 + i * 100}ms` }}>
            <div className="brutal-stat-value">{stat.value}</div>
            <div className="brutal-stat-label">{stat.label}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
