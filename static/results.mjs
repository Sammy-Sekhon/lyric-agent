// Group LRCLIB candidates by how well they can follow the user's own audio file.
// Server order (relevance) is kept inside each group.
export function groupLyricResults(results, canListen = false) {
  const usable = (results || []).filter(r => !r.instrumental && r.has_lyrics !== false);
  const later = canListen ? 'The agent will re-time them by listening to your file (takes about a minute).'
                          : 'They can be translated for reading, without following the music.';
  const groups = [
    {key: 'synced', label: 'Synced', title: 'Synced to your file',
     note: 'Timestamps match your file, so lyrics follow the music right away.',
     items: usable.filter(r => r.compatible && r.has_timestamps)},
    {key: 'other-version', label: canListen ? 'Will auto-sync' : 'Reading only', title: 'Timed, but a different version',
     note: `These have timestamps for another recording (different title, artist or length). ${later}`,
     items: usable.filter(r => !r.compatible && r.has_timestamps)},
    {key: 'unsynced', label: canListen ? 'Will auto-sync' : 'Reading only', title: 'No timestamps',
     note: `Lyrics only. ${later}`,
     items: usable.filter(r => !r.has_timestamps)},
  ];
  return groups.filter(g => g.items.length);
}

// What the panel says once a result is picked.
export function selectionMessage(item, canListen = false) {
  if (item.compatible && item.has_timestamps) return `Ready to translate “${item.trackName}”: synced to your file.`;
  return canListen ? `Ready to translate “${item.trackName}”: the agent will time it by listening first.`
                   : `Ready to translate “${item.trackName}” for reading (it won’t follow the music).`;
}
