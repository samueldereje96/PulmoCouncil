import React from 'react';
import { Sun, Moon, LayoutDashboard } from 'lucide-react';

export default function Layout({ children, isDarkMode, toggleTheme, isServerOnline }) {
  return (
    <div className={`min-h-screen flex flex-col font-sans ${isDarkMode ? 'dark' : ''}`}>
      <div className="flex-1 flex flex-col bg-white dark:bg-black text-black dark:text-white transition-colors duration-300">

        {/* Minimalist Top Navigation */}
        <header className="sticky top-0 z-50 glass-card border-b border-black/10 dark:border-white/10 px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <LayoutDashboard className="w-5 h-5 text-black dark:text-white" />
            <h1 className="text-sm font-semibold tracking-wide uppercase text-black dark:text-white">
              PulmoCouncil <span className="font-mono text-xs text-black/50 dark:text-white/50 font-normal">v1.0.0</span>
            </h1>
          </div>
          <div className="flex items-center gap-4">
            {/* Minimal Server Indicator */}
            <div className="flex items-center gap-2">
              {isServerOnline ? (
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                </span>
              ) : (
                <span className="relative inline-flex rounded-full h-2 w-2 bg-red-500"></span>
              )}
              <span className="text-[10px] uppercase font-mono tracking-widest text-black/40 dark:text-white/40">
                {isServerOnline ? 'Online' : 'Offline'}
              </span>
            </div>

            <button
              onClick={toggleTheme}
              className="p-2 rounded-md hover:bg-black/5 dark:hover:bg-white/10 transition-colors text-black dark:text-white"
              aria-label="Toggle Theme"
            >
              {isDarkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </header>

        {/* Main Content Area: Replaced max-w-5xl with full width */}
        <main className="flex-1 w-full px-4 sm:px-6 lg:px-8 py-8 flex flex-col gap-6">
          {children}
        </main>
      </div>
    </div>
  );
}
