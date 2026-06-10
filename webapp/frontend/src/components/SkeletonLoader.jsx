import React from 'react';

export default function SkeletonLoader() {
  return (
    <div className="w-full flex flex-col gap-6 animate-pulse mt-4">
      {/* Skeleton Verdict */}
      <div className="glass-card rounded-2xl p-8 lg:p-12 flex flex-col items-center justify-center gap-6 h-[300px]">
        <div className="h-4 w-32 bg-black/10 dark:bg-white/10 rounded-full"></div>
        <div className="h-16 w-64 md:w-96 bg-black/10 dark:bg-white/10 rounded-full"></div>
        <div className="h-8 w-48 bg-black/5 dark:bg-white/5 rounded-full mt-4"></div>
      </div>
      
      {/* Skeleton Header for List */}
      <div className="flex items-center gap-3 py-2">
        <div className="h-5 w-5 bg-black/10 dark:bg-white/10 rounded-sm"></div>
        <div className="h-5 w-40 bg-black/10 dark:bg-white/10 rounded-sm"></div>
      </div>

      {/* Skeleton Target Cards */}
      <div className="flex flex-col gap-3">
        {[1, 2].map((i) => (
          <div key={i} className="glass-card rounded-xl h-24 p-5 flex items-center justify-between">
            <div className="flex items-center gap-6">
              <div className="h-6 w-32 bg-black/10 dark:bg-white/10 rounded"></div>
              <div className="h-6 w-24 bg-black/5 dark:bg-white/5 rounded"></div>
            </div>
            <div className="flex flex-col items-end gap-2">
               <div className="h-3 w-12 bg-black/5 dark:bg-white/5 rounded"></div>
               <div className="h-5 w-20 bg-black/10 dark:bg-white/10 rounded"></div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
