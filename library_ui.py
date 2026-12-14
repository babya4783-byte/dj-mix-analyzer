"""Tk interface for read-only library import and explicit mix/source anchors."""
import copy
import json
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from dj_library import load_library, number, validate_anchor


def seconds(text):
    parts = text.strip().split(':')
    if not 1 <= len(parts) <= 3:
        raise ValueError('Use seconds, mm:ss, or hh:mm:ss')
    values = [float(p) for p in parts]
    if any(v < 0 for v in values) or any(v >= 60 for v in values[1:]):
        raise ValueError('Invalid timestamp')
    total = 0
    for value in values:
        total = total * 60 + value
    return total


class LibraryMixin:
    def setup_library_ui(self):
        self.library_tracks = []
        self.library_errors = []
        self.library_anchors = []
        self.analysis_anchors = []
        self.library_window = None
        self._library_messages = queue.Queue()
        frame = tk.Frame(self.root, bg='#181818', padx=15, pady=5)
        frame.pack(side=tk.TOP, fill=tk.X, before=self.txt_report.master)
        tk.Button(frame, text='DJ 라이브러리 / 믹스 구간 연결', command=self.open_library).pack(side=tk.LEFT)
        self.library_status = tk.StringVar(value='사용자가 가져온 라이브러리만 읽습니다.')
        tk.Label(frame, textvariable=self.library_status, bg='#181818', fg='#80DEEA').pack(side=tk.LEFT, padx=12)
        self.root.after(100, self._poll_library)

    def _poll_library(self):
        try:
            while True:
                tracks, errors = self._library_messages.get_nowait()
                self._receive_library(tracks, errors)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_library)

    def _receive_library(self, tracks, errors):
        known = {t['id'] for t in self.library_tracks}
        for track in tracks:
            if track['id'] not in known:
                self.library_tracks.append(track)
                known.add(track['id'])
        self.library_errors.extend(errors)
        self._library_summary()
        if self.library_window is not None and self.library_window.winfo_exists():
            self._refresh_library()

    def _library_summary(self):
        nml = sum(t['source'] == 'Traktor NML' for t in self.library_tracks)
        rb = len(self.library_tracks) - nml
        self.library_status.set(f'Traktor {nml} / rekordbox {rb} · 연결 구간 {len(self.library_anchors)}'
                                f' · 읽기 오류 {len(self.library_errors)}')

    def _refresh_library(self, *_):
        tree = self.library_tree
        tree.delete(*tree.get_children())
        query = self.library_search.get().casefold()
        for i, t in enumerate(self.library_tracks):
            if query and query not in f"{t['title']} {t['artist']} {t['path']}".casefold():
                continue
            tree.insert('', 'end', iid=str(i), values=(t['source'], t['title'], t['artist'],
                        f"{t['bpm']:.3f}" if t['bpm'] else '?', t['key'] or '?',
                        len(t['beats']) or len(t['grid']), t['path']))
        self.anchor_list.delete(0, tk.END)
        for a in self.library_anchors:
            self.anchor_list.insert(tk.END, f"{os.path.basename(a['mix_path'])}: "
                                   f"{a['mix_start']:.2f}–{a['mix_end']:.2f}s → "
                                   f"{a['track']['title']} @ {a['source_start']:.2f}s × {a['speed']:.6f}")

    def _import_library(self, folder=False):
        path = (filedialog.askdirectory(title='rekordbox USBANLZ 폴더') if folder else
                filedialog.askopenfilename(title='Traktor NML / rekordbox XML / ANLZ DAT',
                    filetypes=[('DJ library', '*.nml *.xml *.DAT'), ('All files', '*.*')]))
        if not path:
            return
        def work():
            try:
                tracks, errors = load_library(path)
                self._library_messages.put((tracks, errors))
            except Exception as exc:
                self._library_messages.put(([], [f'{path}: {exc}']))
        threading.Thread(target=work, daemon=True).start()

    def open_library(self):
        if self.library_window is not None and self.library_window.winfo_exists():
            self.library_window.lift()
            return
        win = self.library_window = tk.Toplevel(self.root)
        win.title('DJ 라이브러리 · 원본 읽기 전용')
        win.geometry('1150x650')
        controls = tk.Frame(win)
        controls.pack(fill=tk.X, padx=8, pady=8)
        tk.Button(controls, text='NML / XML / DAT 가져오기', command=self._import_library).pack(side=tk.LEFT)
        tk.Button(controls, text='USBANLZ 폴더', command=lambda: self._import_library(True)).pack(side=tk.LEFT, padx=8)
        tk.Button(controls, text='저장된 구간 불러오기', command=self._load_anchors).pack(side=tk.LEFT)
        tk.Button(controls, text='연결 정보 저장 (로컬 경로 포함)', command=self._save_anchors).pack(side=tk.LEFT)
        tk.Button(controls, text='읽기 오류 보기', command=lambda: messagebox.showinfo(
            '읽기 오류', '\n'.join(self.library_errors) or '오류 없음', parent=win)).pack(side=tk.LEFT)
        self.library_search = tk.StringVar()
        tk.Label(controls, text='검색:').pack(side=tk.LEFT, padx=6)
        tk.Entry(controls, textvariable=self.library_search, width=35).pack(side=tk.LEFT)
        self.library_search.trace_add('write', self._refresh_library)
        columns = ('library', 'title', 'artist', 'bpm', 'key', 'grid', 'path')
        holder = tk.Frame(win)
        holder.pack(fill=tk.BOTH, expand=True, padx=8)
        tree = self.library_tree = ttk.Treeview(holder, columns=columns, show='headings', selectmode='browse')
        for col, width in zip(columns, (120, 230, 140, 75, 65, 60, 300)):
            tree.heading(col, text=col)
            tree.column(col, width=width)
        scroll = ttk.Scrollbar(holder, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(fill=tk.BOTH, expand=True)
        tk.Label(win, text='선택한 원곡을 믹스 구간과 연결합니다. 저장된 루프/큐는 실제 사용 기록이 아닙니다. '
                 '원곡 Key는 실제 재생 Key를 보장하지 않습니다.', wraplength=1100).pack(pady=5)
        buttons = tk.Frame(win)
        buttons.pack(fill=tk.X, padx=8)
        tk.Button(buttons, text='선택한 곡 → 믹스 구간 연결', command=self._add_anchor).pack(side=tk.LEFT)
        tk.Button(buttons, text='선택한 연결 삭제', command=self._remove_anchor).pack(side=tk.LEFT, padx=10)
        tk.Label(win, text='시간은 초 / mm:ss / hh:mm:ss. 일정한 속도로 재생된 연속 구간만 연결하세요. '
                 '속도 변경·루프·Hot Cue 점프 전후는 구간을 나누세요.', wraplength=1100).pack(pady=5)
        self.anchor_list = tk.Listbox(win, height=6)
        self.anchor_list.pack(fill=tk.X, padx=8, pady=8)
        self._refresh_library()

    def _remove_anchor(self):
        selection = self.anchor_list.curselection()
        if selection:
            del self.library_anchors[selection[0]]
            self._refresh_library()
            self._library_summary()

    def _load_anchors(self):
        path = filedialog.askopenfilename(title='저장된 Library_Anchors.json', filetypes=[('JSON', '*.json')])
        if not path:
            return
        try:
            with open(path, encoding='utf-8') as f:
                anchors = json.load(f)
            if not isinstance(anchors, list):
                raise ValueError('Expected a list of reference segments')
            for a in anchors:
                validate_anchor(a)
                if not isinstance(a.get('mix_path'), str) or not isinstance(a.get('track'), dict):
                    raise ValueError('Missing mix path or source track')
                for field in ('title', 'source', 'origin'):
                    if not isinstance(a['track'].get(field), str):
                        raise ValueError(f'Missing track {field}')
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            messagebox.showerror('구간 불러오기 실패', str(exc))
            return
        self.library_anchors.extend(anchors)
        self._refresh_library()
        self._library_summary()

    def _save_anchors(self):
        if not self.library_anchors:
            messagebox.showinfo('연결 정보 저장', '저장할 연결 구간이 없습니다.', parent=self.library_window)
            return
        path = filedialog.asksaveasfilename(
            title='로컬 파일 경로를 포함한 연결 정보 저장', parent=self.library_window,
            initialfile='Library_Anchors.json', defaultextension='.json', filetypes=[('JSON', '*.json')])
        if path:
            try:
                with open(path, 'w', encoding='utf-8') as file:
                    json.dump(self.library_anchors, file, ensure_ascii=False, indent=2)
            except OSError as exc:
                messagebox.showerror('연결 정보 저장 실패', str(exc), parent=self.library_window)

    def _add_anchor(self):
        selected = self.library_tree.selection()
        if not selected:
            messagebox.showinfo('곡 선택', '목록에서 원곡을 선택하세요.')
            return
        track = self.library_tracks[int(selected[0])]
        mix_path = filedialog.askopenfilename(title='이 원곡이 들어 있는 믹스 녹음',
                         filetypes=[('Audio', '*.mp3 *.wav *.m4a *.flac'), ('All', '*.*')])
        if not mix_path:
            return
        win = tk.Toplevel(self.library_window)
        win.title('믹스 ↔ 원곡 시간 연결')
        tk.Label(win, text=f"{track['title']}\n원곡 BPM: {track['bpm']} · {track['source']}",
                 wraplength=540).grid(row=0, columnspan=2, padx=12, pady=10)
        variables = []
        for row, (label, value) in enumerate((('믹스 시작', '0:00'), ('믹스 종료', ''),
                    ('시작에 대응하는 원곡 위치', '0:00'), ('재생 속도 비율 (실제 BPM / 원곡 BPM)', '1.0')), 1):
            tk.Label(win, text=label).grid(row=row, column=0, padx=10, pady=5)
            var = tk.StringVar(value=value)
            variables.append(var)
            tk.Entry(win, textvariable=var, width=20).grid(row=row, column=1, padx=10)
        def save():
            try:
                a = validate_anchor({'mix_start': seconds(variables[0].get()),
                     'mix_end': seconds(variables[1].get()), 'source_start': seconds(variables[2].get()),
                     'speed': number(variables[3].get()), 'track': copy.deepcopy(track),
                     'mix_path': os.path.abspath(mix_path)})
            except ValueError as exc:
                messagebox.showerror('연결 정보', str(exc), parent=win)
                return
            self.library_anchors.append(a)
            self._refresh_library()
            self._library_summary()
            win.destroy()
        tk.Button(win, text='구간 연결', command=save).grid(row=5, columnspan=2, pady=12)
