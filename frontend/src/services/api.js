/**
 * ============================================================
 * API Service Layer
 * ============================================================
 * Centralizes all backend API calls using Axios.
 * This keeps API logic out of components and makes it
 * easy to change the backend URL or add auth headers.
 */

import axios from 'axios';

// Create an Axios instance with default configuration
const api = axios.create({
  baseURL: '/api',
  timeout: 120000, // 2 minute timeout (training can be slow)
  headers: { 'Content-Type': 'application/json' },
});

// ============================================================
// HEALTH CHECK
// ============================================================
export const checkHealth = () => api.get('/health');

// ============================================================
// PREDICTION
// ============================================================
export const predictImage = (file) => {
  const formData = new FormData();
  formData.append('file', file);
  return api.post('/predict', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 60000,
  });
};

// ============================================================
// HISTORY
// ============================================================
export const getHistory = (params = {}) =>
  api.get('/history', { params });

export const getHistoryStats = () =>
  api.get('/history/stats');

export const deleteHistoryItem = (id) =>
  api.delete(`/history/${id}`);

export const clearAllHistory = () =>
  api.delete('/history');

// ============================================================
// DATASET
// ============================================================
export const getDatasetStats = () =>
  api.get('/dataset/stats');

export const getDatasetImages = (params = {}) =>
  api.get('/dataset/images', { params });

// ============================================================
// METRICS
// ============================================================
export const getMetrics = () =>
  api.get('/metrics');

export const getTrainingHistory = () =>
  api.get('/metrics/training-history');

// ============================================================
// TRAINING
// ============================================================
export const getTrainingStatus = () =>
  api.get('/training/status');

export const startTraining = (config = {}) =>
  api.post('/training/start', config);

export const stopTraining = () =>
  api.post('/training/stop');

export default api;
