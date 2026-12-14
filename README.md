# DJ Mix Analyzer

DJ Mix Analyzer is a Windows desktop tool for inspecting recorded DJ sets. It estimates local tempo and key, marks candidate transitions and loops, and exports a visual report alongside CSV data. You can manually align a track from Traktor or rekordbox to a section of the recording and compare its reference beat grid and tempo against the audio analysis.

## Run from source

Use Python 3.12 with Tk. Run these commands in PowerShell from the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analyze.py
```

## Try the synthetic demo

```powershell
.\.venv\Scripts\python.exe demo.py
```

In the app, click **ANALYZE MIXES** and select `demo-output/synthetic-mix.wav`. The generator produces a 48-second recording with a change from 144 to 156 BPM at 25 seconds. It requires no recorded audio or external assets. Look for the PNG report and timeline and tempo CSVs in `demo-output/Mix_Analysis_Results/`.

In the Windows smoke run, the report recovered both BPM values and placed the transition at 15 seconds. Use this demo to check installation and output generation. The reported boundary is an estimate.

## Library references

The app can read Traktor `collection.nml`, rekordbox collection XML and supported rekordbox ANLZ DAT data. Import the library from the library view, select a track, then enter the section start and end in the mix, the corresponding start in the source track, and the playback speed ratio. Analyze the mix to export a comparison CSV and reference beats. To reuse the alignment, select **연결 정보 저장 (로컬 경로 포함)** in the library window and choose where to save it.

Manual alignment assumes constant playback speed within each section. Split sections at speed changes, cue jumps or loops. Tempo and key are estimates, and transition and loop markers are candidates. The app does not identify tracks automatically or verify that a saved cue was used in a set.

## Privacy

The desktop app has no accounts, telemetry, or uploads. It analyzes selected audio locally and reads only the libraries you import in the desktop interface. The fallback audio decoder accepts supported standalone audio containers through the file protocol. Reports are written alongside the selected mix and can contain file names and track titles. Saved alignment JSON can also contain full file paths and library metadata. Review these files before sharing them. The command-line library audit is a separate, explicitly run local diagnostic.

See the [Korean v28 usage guide](library-v28-사용방법.txt) for the full workflow.

See [Contributing](CONTRIBUTING.md) to report an issue or propose a fix.
