/**
 * ============================================================
 * Theme Context — Neo-Brutalist Theme
 * ============================================================
 * Provides theme state globally via React Context API.
 * Currently locked to the brutalist light theme.
 */

import { createContext, useContext, useState, useEffect } from 'react';

const ThemeContext = createContext();

export function ThemeProvider({ children }) {
  const [theme] = useState('brutalist');

  useEffect(() => {
    // Ensure clean class on document
    document.documentElement.className = theme;
  }, [theme]);

  return (
    <ThemeContext.Provider value={{ theme }}>
      {children}
    </ThemeContext.Provider>
  );
}

export const useTheme = () => useContext(ThemeContext);
