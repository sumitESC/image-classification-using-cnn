import { useState, useEffect } from 'react';
import { getDatasetStats, getDatasetImages } from '../services/api';
import { HiOutlinePhotograph, HiOutlineSearch } from 'react-icons/hi';

export default function DatasetExplorer() {
  const [stats, setStats] = useState(null);
  const [images, setImages] = useState([]);
  const [loading, setLoading] = useState(true);
  const [split, setSplit] = useState('train');
  const [classFilter, setClassFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [total, setTotal] = useState(0);

  useEffect(() => {
    getDatasetStats().then(r => setStats(r.data.stats)).catch(() => {});
  }, []);

  useEffect(() => {
    setLoading(true);
    getDatasetImages({ split, class: classFilter, page, per_page: 12, search })
      .then(r => {
        setImages(r.data.images || []);
        setTotalPages(r.data.total_pages || 1);
        setTotal(r.data.total || 0);
      })
      .catch(() => setImages([]))
      .finally(() => setLoading(false));
  }, [split, classFilter, page, search]);

  return (
    <div className="w-full max-w-5xl mx-auto flex flex-col gap-6">
      
      {/* Header */}
      <div className="brutal-card-static px-8 py-6" style={{ background: '#4169E1' }}>
        <h2 className="text-3xl font-extrabold tracking-tight text-white mb-1 comic-shadow">
          📦 Dataset Explorer
        </h2>
        <p className="text-white/80 text-sm font-semibold">Browse the Cats vs Dogs training and evaluation image datasets.</p>
      </div>

      {/* Stats Row */}
      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="brutal-stat">
            <div className="brutal-stat-label">Total Images</div>
            <div className="brutal-stat-value">{stats.total?.total?.toLocaleString()}</div>
          </div>
          <div className="brutal-stat" style={{ background: '#FF6B9D' }}>
            <div className="brutal-stat-label text-white/70">Total Cats 🐱</div>
            <div className="brutal-stat-value text-white">{stats.total?.cats?.toLocaleString() || 0}</div>
          </div>
          <div className="brutal-stat" style={{ background: '#4169E1' }}>
            <div className="brutal-stat-label text-white/70">Total Dogs 🐶</div>
            <div className="brutal-stat-value text-white">{stats.total?.dogs?.toLocaleString() || 0}</div>
          </div>
          <div className="brutal-stat" style={{ background: '#00C853' }}>
            <div className="brutal-stat-label text-white/70">Total Fruits 🍎</div>
            <div className="brutal-stat-value text-white">{stats.total?.fruits?.toLocaleString() || 0}</div>
          </div>
        </div>
      )}

      {/* Browser Card */}
      <div className="brutal-card-static p-8">
        
        {/* Filters */}
        <div className="flex flex-wrap gap-3 items-center mb-8 p-4 rounded-xl"
             style={{ border: '3px solid #000', background: '#f8f8f0' }}>
          
          {/* Split Filter */}
          <div className="flex gap-2">
            {['train', 'validation', 'test'].map(s => (
              <button 
                key={s} 
                onClick={() => { setSplit(s); setPage(1); }}
                className={`brutal-filter-btn ${split === s ? 'active' : ''}`}
              >
                {s}
              </button>
            ))}
          </div>
          
          <div className="w-1 h-8 bg-black rounded-full mx-2" />
          
          {/* Class Filter */}
          <div className="flex gap-2">
            {[{ v: 'all', l: '🐾 All' }, { v: 'cats', l: '🐱 Cats' }, { v: 'dogs', l: '🐶 Dogs' }, { v: 'fruits', l: '🍎 Fruits' }].map(c => (
              <button 
                key={c.v} 
                onClick={() => { setClassFilter(c.v); setPage(1); }}
                className={`brutal-filter-btn ${classFilter === c.v ? 'active' : ''}`}
              >
                {c.l}
              </button>
            ))}
          </div>
          
          {/* Search */}
          <div className="flex-1 relative min-w-[200px]">
            <HiOutlineSearch className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-400 text-lg" />
            <input
              type="text" 
              value={search} 
              onChange={e => { setSearch(e.target.value); setPage(1); }}
              placeholder="Search filename..."
              className="brutal-input pl-11"
            />
          </div>
        </div>

        {/* Image Grid */}
        {loading ? (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {Array(8).fill(0).map((_, i) => (
              <div key={i} className="brutal-skeleton aspect-square" />
            ))}
          </div>
        ) : images.length === 0 ? (
          <div className="flex flex-col items-center py-20">
            <div className="w-20 h-20 rounded-xl bg-gray-100 flex items-center justify-center mb-6"
                 style={{ border: '3px solid #ccc' }}>
              <HiOutlinePhotograph className="w-10 h-10 text-gray-300" />
            </div>
            <h3 className="text-xl font-extrabold text-black mb-2">No images found!</h3>
            <p className="text-gray-500 text-sm font-semibold">Try adjusting your search filters.</p>
          </div>
        ) : (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {images.map((img, i) => (
              <div 
                key={i} 
                className="brutal-image-card brutal-animate-in" 
                style={{ animationDelay: `${i * 50}ms` }}
              >
                <img src={img.thumbnail} alt={img.filename} />
                <div className="brutal-image-overlay">
                  <span className="brutal-badge brutal-badge-yellow">
                    {img.class === 'cats' ? '🐱 Cat' : img.class === 'dogs' ? '🐶 Dog' : '🍎 Fruit'}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Pagination */}
        {totalPages > 1 && (
          <div className="flex items-center justify-center gap-4 mt-8">
            <button 
              onClick={() => setPage(p => Math.max(1, p - 1))} 
              disabled={page <= 1} 
              className="brutal-page-btn"
            >
              ← Prev
            </button>
            <span className="text-sm font-bold text-gray-600">
              Page <span className="brutal-badge brutal-badge-yellow">{page}</span> of {totalPages}
            </span>
            <button 
              onClick={() => setPage(p => Math.min(totalPages, p + 1))} 
              disabled={page >= totalPages} 
              className="brutal-page-btn"
            >
              Next →
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
