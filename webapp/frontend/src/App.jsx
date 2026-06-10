import React, { useState, useEffect, useRef, useCallback } from 'react';
import Layout from './components/Layout';
import AudioInterface from './components/AudioInterface';
import CouncilVerdict from './components/CouncilVerdict';
import ModelCard from './components/ModelCard';
import SkeletonLoader from './components/SkeletonLoader';
import { AlertCircle, BrainCircuit } from 'lucide-react';

export default function App() {
  const [isDarkMode, setIsDarkMode] = useState(true);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [councilData, setCouncilData] = useState(null);
  const [isServerOnline, setIsServerOnline] = useState(false);
  const resultsRef = useRef(null);

  // Auto-scroll to results when data is ready
  useEffect(() => {
    if (!isLoading && councilData && resultsRef.current) {
      // Give the DOM a full second to render the layout shift and fade animations first
      setTimeout(() => {
        resultsRef.current.scrollIntoView({
          behavior: 'smooth',
          block: 'start'
        });
      }, 400); // Increased from 50ms to 400ms for a more premium delayed pan
    }
  }, [isLoading, councilData]);

  // Ping Server to check backend status
  useEffect(() => {
    const checkServerStatus = async () => {
      try {
        const response = await fetch('http://localhost:8000/');
        if (response.ok) setIsServerOnline(true);
        else setIsServerOnline(false);
      } catch (err) {
        setIsServerOnline(false);
      }
    };

    // Check immediately, then every 5 seconds
    checkServerStatus();
    const intervalId = setInterval(checkServerStatus, 5000);

    return () => clearInterval(intervalId);
  }, []);

  // Initialize Theme based on system or local storage
  useEffect(() => {
    const savedTheme = localStorage.getItem('theme');
    const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;

    if (savedTheme === 'dark' || (!savedTheme && prefersDark)) {
      setIsDarkMode(true);
      document.documentElement.classList.add('dark');
    } else {
      setIsDarkMode(false);
      document.documentElement.classList.remove('dark');
    }
  }, []);

  const toggleTheme = () => {
    setIsDarkMode((prev) => {
      const newTheme = !prev;
      if (newTheme) document.documentElement.classList.add('dark');
      else document.documentElement.classList.remove('dark');
      localStorage.setItem('theme', newTheme ? 'dark' : 'light');
      return newTheme;
    });
  };

  const processAudio = useCallback(async (file) => {
    setIsLoading(true);
    setError(null);
    setCouncilData(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      // In production, this should be an environment variable or relative path
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || "Server error occurred during analysis.");
      }

      const data = await response.json();

      // Simulate slight network delay for dramatic UI effect (Optional, can be removed)
      setTimeout(() => {
        setCouncilData(data);
        setIsLoading(false);
      }, 800);

    } catch (err) {
      console.error(err);
      setError(err.message);
      setIsLoading(false);
    }
  }, []);

  return (
    <Layout isDarkMode={isDarkMode} toggleTheme={toggleTheme} isServerOnline={isServerOnline}>

      {/* 1. Header Area for the "Workspace" concept */}
      <div className="mb-2">
        <h2 className="text-2xl font-bold tracking-tight text-black dark:text-white mb-1">
          Analysis Workspace
        </h2>
        <p className="text-sm font-medium text-black/60 dark:text-white/60">
          Upload or record respiratory audio for ensemble inference.
        </p>
      </div>

      {/* 2. The Audio Interface (Upload/Record + WaveSurfer) */}
      <AudioInterface onFileReady={processAudio} isLoading={isLoading} />

      {/* 3. Error State */}
      {error && (
        <div className="p-4 rounded-xl border border-red-200 dark:border-red-900/50 bg-red-50 dark:bg-red-950/20 flex items-start gap-3 text-red-700 dark:text-red-400">
          <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
          <p className="text-sm font-medium">{error}</p>
        </div>
      )}

      {/* 4. Loading State */}
      {isLoading && (
        <div className="mt-8">
          <SkeletonLoader />
        </div>
      )}

      {/* 5. Results Dashboard */}
      {!isLoading && councilData && (
        <div ref={resultsRef} className="mt-4 flex flex-col gap-8 animate-in fade-in slide-in-from-bottom-8 duration-700 scroll-mt-24">
          {/* Hero Verdict */}
          <CouncilVerdict
            verdict={councilData.council_verdict}
            confidence={councilData.council_confidence}
          />

          {/* Members Breakdown */}
          <div className="flex flex-col gap-4">
            <div className="flex items-center gap-3 py-2 border-b border-black/10 dark:border-white/10">
              <BrainCircuit className="w-5 h-5 text-black dark:text-white" />
              <h3 className="text-sm font-semibold tracking-wide uppercase text-black dark:text-white">
                Council Members ({councilData.individual_reports?.length || 0})
              </h3>
            </div>

            <div className="flex flex-col gap-3">
              {councilData.individual_reports?.map((report, idx) => (
                <ModelCard key={idx} report={report} />
              ))}
            </div>
          </div>

          {/* Metadata Footer */}
          {councilData.metadata && (
            <div className="mt-8 pt-6 border-t border-black/10 dark:border-white/10 flex flex-wrap gap-x-8 gap-y-2 text-xs font-mono text-black/40 dark:text-white/40 justify-center">
              <span>SR: {councilData.metadata.sample_rate}Hz</span>
              <span>Length: {councilData.metadata.input_length}</span>
              <span>Compute: {councilData.metadata.device.toUpperCase()}</span>
            </div>
          )}
        </div>
      )}

    </Layout>
  );
}
