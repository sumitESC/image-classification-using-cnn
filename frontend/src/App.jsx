import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import { ThemeProvider } from './context/ThemeContext';
import Navbar from './components/Navbar';
import Home from './pages/Home';
import Prediction from './pages/Prediction';
import PredictionHistory from './pages/PredictionHistory';
import DatasetExplorer from './pages/DatasetExplorer';
import TrainingDashboard from './pages/TrainingDashboard';
import ModelMetrics from './pages/ModelMetrics';
import About from './pages/About';

import comicCat from './assets/comic_cat.png';
import comicDog from './assets/comic_dog.png';
import comicPaw from './assets/comic_paw.png';
import comicStar from './assets/comic_star.png';

export default function App() {
  const floatingStickers = [
    { img: comicCat, style: { top: '2%', left: '2%', width: '140px', animationDelay: '0s' }, rotate: -12 },
    { img: comicDog, style: { top: '5%', right: '3%', width: '150px', animationDelay: '1.5s' }, rotate: 8 },
    { img: comicPaw, style: { bottom: '15%', left: '1%', width: '90px', animationDelay: '0.8s' }, rotate: 20 },
    { img: comicStar, style: { bottom: '20%', right: '2%', width: '100px', animationDelay: '2s' }, rotate: -8 },
    { img: comicCat, style: { top: '45%', left: '0%', width: '100px', animationDelay: '2.5s' }, rotate: 15 },
    { img: comicDog, style: { top: '40%', right: '1%', width: '110px', animationDelay: '0.5s' }, rotate: -20 },
    { img: comicPaw, style: { top: '8%', left: '30%', width: '60px', animationDelay: '1.2s' }, rotate: 35 },
    { img: comicStar, style: { top: '12%', right: '28%', width: '70px', animationDelay: '3s' }, rotate: -25 },
  ];
  return (
    <ThemeProvider>
      <Router>
        <div className="flex flex-col min-h-screen w-full relative halftone-bg">
          
          {/* Floating Top Navigation */}
          <div className="fixed top-6 left-0 right-0 flex justify-center z-50 pointer-events-none">
            <div className="pointer-events-auto">
              <Navbar />
            </div>
          </div>

          {/* Global Floating Background Stickers */}
          <div className="fixed inset-0 overflow-hidden pointer-events-none z-0">
            {floatingStickers.map((sticker, i) => (
              <img
                key={i}
                src={sticker.img}
                alt=""
                className="comic-float-element"
                style={{
                  ...sticker.style,
                  transform: `rotate(${sticker.rotate}deg)`,
                }}
              />
            ))}
          </div>

          {/* Centered Main Content Area */}
          <main className="flex-1 flex flex-col items-center justify-center p-6 pt-28 pb-12 w-full relative z-10">
            <div className="w-full max-w-5xl brutal-animate-in">
              <Routes>
                <Route path="/" element={<Home />} />
                <Route path="/predict" element={<Prediction />} />
                <Route path="/history" element={<PredictionHistory />} />
                <Route path="/dataset" element={<DatasetExplorer />} />
                <Route path="/training" element={<TrainingDashboard />} />
                <Route path="/metrics" element={<ModelMetrics />} />
                <Route path="/about" element={<About />} />
              </Routes>
            </div>
          </main>

          {/* Comic Footer Decoration */}
          <footer className="text-center py-6 border-t-3 border-black">
            <p className="text-sm font-bold text-gray-500 uppercase tracking-widest">
              ⚡ ImageBrain — Powered by Neural Networks ⚡
            </p>
          </footer>
        </div>

        <Toaster
          position="bottom-center"
          toastOptions={{
            duration: 3000,
            style: {
              background: '#FFD700',
              color: '#000000',
              borderRadius: '8px',
              border: '3px solid #000',
              fontSize: '14px',
              fontWeight: '700',
              fontFamily: "'Outfit', sans-serif",
              boxShadow: '4px 4px 0px #000',
              textTransform: 'uppercase',
            },
          }}
        />
      </Router>
    </ThemeProvider>
  );
}
