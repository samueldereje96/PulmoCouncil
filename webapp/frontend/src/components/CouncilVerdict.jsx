import { Gavel, Scale } from 'lucide-react';
import React from 'react';

export default function CouncilVerdict({ verdict, confidence }) {
  // Determine gradient glow based on confidence
  const confValue = parseFloat(confidence);
  let glowColor = 'from-amber-500/20 to-amber-500/0'; // Default low (< 60%)

  if (confValue > 0.90) {
    glowColor = 'from-emerald-500/30 to-emerald-500/0 dark:from-emerald-500/20 dark:to-emerald-500/0';
  } else if (confValue >= 0.60) {
    glowColor = 'from-blue-500/20 to-blue-500/0 dark:from-sky-500/20 dark:to-sky-500/0';
  }

  // Map backend classes to display titles
  const formatVerdict = (v) => {
    if (!v) return "Awaiting Analysis";
    // Capitalize first letter
    return v.charAt(0).toUpperCase() + v.slice(1);
  };

  return (
    <div className="relative glass-card rounded-2xl p-8 lg:p-12 overflow-hidden flex flex-col items-center justify-center text-center mt-4">
      {/* 
        PROPOSAL FOR FULL-WIDTH SCALING (Council Verdict):
        Since the layout is now full screen, the hero verdict might stretch out too much.
        To keep it looking sharp and prominent without feeling overwhelming:
        1. We can wrap the inner content in a `max-w-3xl mx-auto` to center it gracefully inside the wide glass card.
        2. Or, we can use a "split view" for the entire app: left side for audio processing, right side for council verdict results. 
      */}
      {/* The Striking Radial Dynamic Glow */}
      <div
        className={`absolute inset-0 bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] ${glowColor} opacity-70 blur-2xl pointer-events-none transition-all duration-700 ease-in-out`}
        style={{ transform: `scale(${0.8 + (confValue * 0.4)})` }}
      />

      <div className="relative z-10 flex flex-col items-center gap-4 w-full max-w-3xl mx-auto">
        <div className="flex items-center gap-2">
          <Scale className="w-5 h-5 text-black/50 dark:text-white/50" />
          <h2 className="text-sm font-semibold tracking-[0.2em] uppercase text-black/50 dark:text-white/50">
            Council Verdict
          </h2>
        </div>


        <div className="text-5xl sm:text-7xl font-bold tracking-tight text-black dark:text-white transition-colors">
          {formatVerdict(verdict)}
        </div>

        <div className="flex items-center gap-3 mt-4 bg-black/5 dark:bg-white/5 px-4 py-2 rounded-full border border-black/10 dark:border-white/10">
          <span className="text-sm font-medium text-black/60 dark:text-white/60">Confidence:</span>
          {/* Monospaced Precision formatting */}
          <span className="font-mono text-lg font-bold text-black dark:text-white">
            {confValue ? confValue.toFixed(5) : "0.00000"}
          </span>
        </div>
      </div>
    </div>
  );
}
