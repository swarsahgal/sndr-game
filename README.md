# SNDR Game: Lost in the Crowd

A music runner prototype for SNDR (Cornell Tech, DESIGN 8131 Specialization Project).
Every song you pick shapes the track, its hills and speed, and the crowd you run through.

Play it at the GitHub Pages address for this repository.

## Changing the songs

The songs live in the `songs` folder. The game lists whatever is in `songs/library.json`.

**Add a song**
1. Open the `songs` folder on GitHub, choose **Add file → Upload files**, drop in the mp3 and commit.
2. Open `songs/library.json`, click the pencil, add a line for it and commit:

```json
{ "title": "Song Title", "artist": "Artist", "file": "the-file-name.mp3" }
```

Lines are separated by commas, and the whole list sits inside `[ ]`.

**Remove a song**: delete its line from `library.json` (and the mp3 if you like).

**Reorder**: the menu shows songs in the order they are listed.

**Fix where the choruses are**: the game finds choruses by itself (each song card says where). If it gets one wrong,
add the real start times:

```json
{ "title": "Song Title", "artist": "Artist", "file": "the-file-name.mp3", "chorus": ["0:42", "1:18", "2:05"] }
```

Changes go live about a minute after you commit. The web address, and so the QR code, never changes.

Keep each mp3 under 25 MB, and only add music you have permission to use: everything in this repository is public.
