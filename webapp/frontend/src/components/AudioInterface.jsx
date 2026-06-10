import React, { useEffect, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import { Upload, Mic, Square, Play, Pause, Loader2 } from 'lucide-react';
import RecordRTC, { StereoAudioRecorder } from 'recordrtc';

const AudioInterface = React.memo(({ onFileReady, isLoading }) => {
  const [activeTab, setActiveTab] = useState('upload'); // 'upload' or 'record'
  const [isPlaying, setIsPlaying] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [dbLevel, setDbLevel] = useState(0); // For live recording feedback
  const [isReady, setIsReady] = useState(false); // Tracks if audio is loaded into wavesurfer

  const waveformRef = useRef(null);
  const wavesurferRef = useRef(null);
  const fileInputRef = useRef(null);

  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const animationFrameRef = useRef(null);

  // Initialize WaveSurfer
  useEffect(() => {
    if (waveformRef.current && !wavesurferRef.current) {
      wavesurferRef.current = WaveSurfer.create({
        container: waveformRef.current,
        waveColor: '#737373', // tailwind neutral-500
        progressColor: '#171717', // tailwind neutral-900 (light mode)
        cursorColor: '#ef4444',
        barWidth: 2,
        barGap: 1,
        barRadius: 2,
        height: 64,
        normalize: true,
      });

      wavesurferRef.current.on('finish', () => setIsPlaying(false));
      wavesurferRef.current.on('play', () => setIsPlaying(true));
      wavesurferRef.current.on('pause', () => setIsPlaying(false));
      wavesurferRef.current.on('ready', () => setIsReady(true));
    }

    // Cleanup
    return () => {
      if (wavesurferRef.current) {
        wavesurferRef.current.destroy();
        wavesurferRef.current = null;
      }
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, []);

  // Update wave colors based on theme class on document (a bit hacky but works for demo)
  useEffect(() => {
    const isDark = document.documentElement.classList.contains('dark');
    if (wavesurferRef.current) {
      wavesurferRef.current.setOptions({
        progressColor: isDark ? '#f5f5f5' : '#171717', // neutral-100 or neutral-900
      });
    }
  }, []);

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      processAudioFile(file);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.name.toLowerCase().endsWith('.wav')) {
      processAudioFile(file);
    } else {
      alert("Please upload a .wav file only.");
    }
  };

  const processAudioFile = (file) => {
    const url = URL.createObjectURL(file);
    wavesurferRef.current.load(url);
    onFileReady(file);
  };

  const togglePlayPause = () => {
    if (wavesurferRef.current && wavesurferRef.current.getDuration() > 0) {
      wavesurferRef.current.playPause();
    }
  };

  // --- Recording Logic ---
  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      mediaRecorderRef.current = new RecordRTC(stream, {
        type: 'audio',
        mimeType: 'audio/wav',
        recorderType: StereoAudioRecorder,
        numberOfAudioChannels: 1, // Mono is preferred for inference
        desiredSampRate: 16000 // Resample to 16kHz for model
      });

      audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioContextRef.current.createMediaStreamSource(stream);
      analyserRef.current = audioContextRef.current.createAnalyser();
      analyserRef.current.fftSize = 256;
      source.connect(analyserRef.current);

      mediaRecorderRef.current.startRecording();
      setIsRecording(true);
      updateMeter();

    } catch (err) {
      console.error("Microphone access denied or error:", err);
      alert("Could not access microphone.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stopRecording(() => {
        const audioBlob = mediaRecorderRef.current.getBlob();
        const file = new File([audioBlob], "recording.wav", { type: 'audio/wav' });
        processAudioFile(file);

        // Stop all tracks
        if (streamRef.current) {
          streamRef.current.getTracks().forEach(track => track.stop());
        }
        if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
          audioContextRef.current.close();
        }

        mediaRecorderRef.current.destroy();
        mediaRecorderRef.current = null;
      });

      setIsRecording(false);
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
      setDbLevel(0);
    }
  };

  const updateMeter = () => {
    if (!analyserRef.current || !isRecording) return;

    const dataArray = new Uint8Array(analyserRef.current.frequencyBinCount);
    analyserRef.current.getByteFrequencyData(dataArray);

    // Calculate volume
    let sum = 0;
    for (let i = 0; i < dataArray.length; i++) {
      sum += dataArray[i];
    }
    const average = sum / dataArray.length;
    // Map strictly to 0-100 for percentage width
    setDbLevel(Math.min(100, (average / 128) * 100));

    animationFrameRef.current = requestAnimationFrame(updateMeter);
  };

  return (
    <div className="glass-card rounded-xl overflow-hidden flex flex-col">
      {/* 
        PROPOSAL FOR FULL-WIDTH SCALING (Audio Visualizer):
        Since we made the app full width, the waveform might stretch extremely long on widescreen monitors.
        To maintain the premium visual aesthetics of this element: 
        1. We can constrain this specific card's width (e.g. max-w-5xl mx-auto).
        2. Alternatively, on xl breakpoints, we can change this container to a 2-column layout (flex-row): 
           putting the upload/record tabs on the left (w-1/3) and the waveform visualizer on the right (w-2/3),
           creating a proper studio dashboard setup.
       */}
      {/* Tabs */}
      <div className="flex border-b border-black/10 dark:border-white/10">
        <button
          className={`flex-1 py-3 text-xs font-medium tracking-wide uppercase transition-colors ${activeTab === 'upload' ? 'bg-black/5 dark:bg-white/10 text-black dark:text-white' : 'text-black/50 hover:text-black dark:text-white/50 dark:hover:text-white'}`}
          onClick={() => setActiveTab('upload')}
        >
          Upload Audio
        </button>
        <button
          className={`flex-1 py-3 text-xs font-medium tracking-wide uppercase transition-colors ${activeTab === 'record' ? 'bg-black/5 dark:bg-white/10 text-black dark:text-white' : 'text-black/50 hover:text-black dark:text-white/50 dark:hover:text-white'}`}
          onClick={() => setActiveTab('record')}
        >
          Record Live
        </button>
      </div>

      <div className="p-6 flex flex-col gap-6">
        {/* Input Area */}
        {activeTab === 'upload' ? (
          <div
            className="border-2 border-dashed border-black/20 dark:border-white/20 rounded-lg p-8 flex flex-col items-center justify-center cursor-pointer hover:border-black/40 dark:hover:border-white/40 transition-colors group relative"
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            {isLoading && (
              <div className="absolute inset-0 bg-white/50 dark:bg-black/50 backdrop-blur-sm rounded-lg flex items-center justify-center z-10 transition-all">
                <Loader2 className="w-6 h-6 animate-spin text-black dark:text-white" />
              </div>
            )}
            <input
              type="file"
              accept=".wav"
              className="hidden"
              ref={fileInputRef}
              onChange={handleFileUpload}
              disabled={isLoading}
            />
            <Upload className="w-8 h-8 text-black/40 group-hover:text-black/70 dark:text-white/40 dark:group-hover:text-white/70 mb-3" />
            <p className="text-sm font-medium text-black/80 dark:text-white/80">Click to upload or drag and drop</p>
            <p className="text-xs text-black/50 dark:text-white/50 mt-1">WAV format only, up to 10MB</p>
          </div>
        ) : (
          <div className="border border-black/10 dark:border-white/10 bg-black/5 dark:bg-white/5 rounded-lg p-8 flex flex-col items-center justify-center relative">
            {isLoading && (
              <div className="absolute inset-0 bg-white/50 dark:bg-black/50 backdrop-blur-sm rounded-lg flex items-center justify-center z-10 transition-all">
                <Loader2 className="w-6 h-6 animate-spin text-black dark:text-white" />
              </div>
            )}
            {!isRecording ? (
              <button
                onClick={startRecording}
                disabled={isLoading}
                className="w-16 h-16 rounded-full bg-red-500 text-white flex items-center justify-center shadow-lg hover:bg-red-600 transition-transform active:scale-95 disabled:opacity-50"
              >
                <Mic className="w-6 h-6" />
              </button>
            ) : (
              <button
                onClick={stopRecording}
                disabled={isLoading}
                className="w-16 h-16 rounded-full bg-black dark:bg-white text-white dark:text-black flex items-center justify-center shadow-lg hover:scale-105 transition-transform active:scale-95 animate-pulse"
              >
                <Square className="w-6 h-6 fill-current" />
              </button>
            )}
            <p className="text-sm font-medium text-black/80 dark:text-white/80 mt-4">
              {isRecording ? "Recording in progress..." : "Click to start recording"}
            </p>

            {/* Live Audio Meter */}
            <div className="w-full h-1 bg-black/10 dark:bg-white/10 rounded-full mt-6 overflow-hidden">
              <div
                className="h-full bg-red-500 transition-all duration-75 ease-out"
                style={{ width: `${isRecording ? dbLevel : 0}%` }}
              />
            </div>
          </div>
        )}

        {/* Visualizer Area */}
        <div
          className={`flex items-center gap-4 transition-all duration-700 ease-in-out ${isReady ? 'opacity-100 min-h-[64px]' : 'opacity-0 min-h-0 h-0 overflow-hidden pointer-events-none'
            }`}
        >
          <button
            onClick={togglePlayPause}
            className="p-3 rounded-md bg-black/5 dark:bg-white/10 hover:bg-black/10 dark:hover:bg-white/20 transition-colors text-black dark:text-white flex-shrink-0"
          >
            {isPlaying ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5 ml-0.5" />}
          </button>

          <div ref={waveformRef} className="flex-1 w-full" />
        </div>

      </div>
    </div>
  );
});

export default AudioInterface;
