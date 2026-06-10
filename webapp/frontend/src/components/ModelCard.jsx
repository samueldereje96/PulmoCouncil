import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ChevronDown } from 'lucide-react';

export default function ModelCard({ report }) {
  const [isExpanded, setIsExpanded] = useState(false);
  
  const topPrediction = report.prediction;
  const confValue = parseFloat(report.confidence);
  
  // Dynamic background subtle tint based on confidence
  let bgColorClass = 'bg-amber-50/50 dark:bg-amber-950/20';
  if (confValue > 0.90) bgColorClass = 'bg-emerald-50/50 dark:bg-emerald-950/20';
  else if (confValue >= 0.60) bgColorClass = 'bg-blue-50/50 dark:bg-sky-950/20';

  // Sort raw scores descending
  const sortedScores = Object.entries(report.raw_scores).sort((a, b) => b[1] - a[1]);

  return (
    <div className={`glass-card rounded-xl overflow-hidden transition-colors ${bgColorClass}`}>
      {/* Header Row (Clickable) */}
      <div 
        className="flex items-center justify-between p-5 cursor-pointer hover:bg-black/5 dark:hover:bg-white/5 transition-colors"
        onClick={() => setIsExpanded(!isExpanded)}
      >
        <div className="flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-6">
          <h3 className="font-semibold text-lg text-black dark:text-white tracking-tight">
            {report.name}
          </h3>
          <div className="hidden sm:block w-px h-6 bg-black/20 dark:bg-white/20"></div>
          <div className="flex items-center gap-2">
            <span className="text-sm text-black/50 dark:text-white/50">Top Prediction:</span>
            <span className="font-medium text-black dark:text-white capitalize">
              {topPrediction}
            </span>
          </div>
        </div>
        
        <div className="flex items-center gap-4 sm:gap-6">
          <div className="flex flex-col items-end">
            <span className="text-xs font-semibold uppercase tracking-wider text-black/50 dark:text-white/50">Score</span>
            <span className="font-mono font-medium text-black dark:text-white">
              {confValue.toFixed(5)}
            </span>
          </div>
          <motion.div
            animate={{ rotate: isExpanded ? 180 : 0 }}
            transition={{ duration: 0.2 }}
            className="text-black/40 dark:text-white/40"
          >
            <ChevronDown className="w-5 h-5" />
          </motion.div>
        </div>
      </div>

      {/* Expandable Content (Framer Motion) */}
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.3, ease: 'easeInOut' }}
            className="border-t border-black/10 dark:border-white/10"
          >
            <div className="p-5 flex flex-col gap-3">
              <h4 className="text-xs font-bold uppercase tracking-widest text-black/50 dark:text-white/50 mb-2">Class Distribution</h4>
              {sortedScores.map(([className, scoreValue]) => {
                const isTop = className === topPrediction;
                const percentage = Math.max(0.5, scoreValue * 100); // Give tiny base width
                
                return (
                  <div key={className} className="flex items-center gap-4">
                    <div className="w-24 shrink-0 text-sm font-medium capitalize text-black/80 dark:text-white/80">
                      {className}
                    </div>
                    <div className="flex-1 h-3 bg-black/5 dark:bg-white/5 rounded-full overflow-hidden flex items-center">
                      <motion.div 
                        initial={{ width: 0 }}
                        animate={{ width: `${percentage}%` }}
                        transition={{ duration: 0.5, delay: 0.1 }}
                        className={`h-full rounded-full ${isTop ? 'bg-black dark:bg-white' : 'bg-black/30 dark:bg-white/30'}`}
                      />
                    </div>
                    <div className="w-20 shrink-0 text-right font-mono text-sm text-black/60 dark:text-white/60">
                      {Number(scoreValue).toFixed(5)}
                    </div>
                  </div>
                );
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
